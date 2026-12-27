"""Blender depsgraph -> ScenePack. Needs bpy objects but never imports bpy, so it is testable.

Targets Blender 4.1+ (mesh.corner_normals).
"""
import math
import numpy as np
from ..scene_compiler.scene_pack import (Mesh, Instances, Camera, ScenePack, MAT_COLS, M_BASE, M_METAL,
    M_ROUGH, M_EMIT, M_F0, M_TEX, LIGHT_COLS, LIGHT_POINT, LIGHT_SUN, LIGHT_AREA, LIGHT_SPOT)

GEOMETRY_TYPES = {"MESH", "CURVE", "SURFACE", "FONT", "META"}
UNSUPPORTED = ("Transmission Weight", "Subsurface Weight", "Coat Weight", "Sheen Weight", "Anisotropic")


def _mat4(m):
    return np.array([[m[r][c] for c in range(4)] for r in range(4)], np.float64)


class _Materials:
    def __init__(self, warnings):
        self.rows, self.index, self.textures, self.tex_index = [], {}, [], {}
        self.warnings = warnings
        self.default = self._add(None)

    def get(self, mat):
        if mat is None:
            return self.default
        mat = getattr(mat, "original", mat)
        if mat.name_full not in self.index:
            self.index[mat.name_full] = self._add(mat)
        return self.index[mat.name_full]

    def _add(self, mat):
        row = np.zeros(MAT_COLS, np.float32)
        row[M_BASE], row[M_ROUGH], row[M_F0], row[M_TEX] = 0.8, 0.5, 0.04, -1
        if mat is not None:
            self._parse(mat, row)
        self.rows.append(row)
        return len(self.rows) - 1

    def _warn(self, mat, msg):
        self.warnings.append(f"material '{mat.name_full}': {msg}")

    def _parse(self, mat, row):
        if not mat.use_nodes or mat.node_tree is None:
            row[M_BASE], row[M_ROUGH] = mat.diffuse_color[:3], mat.roughness
            row[M_METAL] = mat.metallic
            return
        out = next((n for n in mat.node_tree.nodes
                    if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        links = out.inputs["Surface"].links if out else ()
        node = links[0].from_node if links else None
        if node is None or node.type not in ("BSDF_PRINCIPLED", "EMISSION"):
            self._warn(mat, f"unsupported surface node {getattr(node, 'type', None)}; using default")
            return

        def val(name):
            s = node.inputs.get(name)
            if s is None:
                return None
            if s.is_linked:
                self._warn(mat, f"linked input '{name}' ignored (constant used)")
            return s.default_value

        if node.type == "EMISSION":
            row[M_BASE], row[M_F0] = 0, 0
            row[M_EMIT] = np.array(val("Color")[:3]) * val("Strength")
            return
        base = node.inputs["Base Color"]
        if base.is_linked and base.links[0].from_node.type == "TEX_IMAGE" and base.links[0].from_node.image:
            row[M_TEX] = self._texture(base.links[0].from_node.image)
        else:
            row[M_BASE] = val("Base Color")[:3]
        row[M_METAL], row[M_ROUGH] = val("Metallic"), val("Roughness")
        ior, level = val("IOR"), val("Specular IOR Level")
        if ior is not None:
            row[M_F0] = ((ior - 1) / (ior + 1)) ** 2 * 2 * (0.5 if level is None else level)
        if val("Emission Color") is not None:
            row[M_EMIT] = np.array(val("Emission Color")[:3]) * val("Emission Strength")
        for name in UNSUPPORTED:
            s = node.inputs.get(name)
            if s is not None and (s.is_linked or s.default_value > 0):
                self._warn(mat, f"'{name}' is not supported")
        alpha = node.inputs.get("Alpha")
        if alpha is not None and (alpha.is_linked or alpha.default_value < 1):
            self._warn(mat, "alpha is not supported")
        normal = node.inputs.get("Normal")
        if normal is not None and normal.is_linked:
            self._warn(mat, "normal/bump maps are not supported")

    def _texture(self, image):
        if image.name_full not in self.tex_index:
            w, h = image.size
            px = np.empty(w * h * 4, np.float32)
            image.pixels.foreach_get(px)
            space = image.colorspace_settings.name
            if image.is_float:
                space = "Linear"                      # float buffers are already scene-linear
            elif space not in ("sRGB", "Non-Color"):
                self.warnings.append(f"image '{image.name_full}': color space {space} treated as sRGB")
                space = "sRGB"
            self.tex_index[image.name_full] = len(self.textures)
            self.textures.append((px.reshape(h, w, 4), space))
        return self.tex_index[image.name_full]


def _mesh_arrays(me, name, slot_materials, materials):
    me.calc_loop_triangles()
    nt, nv = len(me.loop_triangles), len(me.vertices)
    if nt == 0:
        return None
    def get(coll, attr, dtype, size):
        a = np.empty(size, dtype)
        coll.foreach_get(attr, a)
        return a
    verts = get(me.vertices, "co", np.float32, nv * 3).reshape(-1, 3)
    tris = get(me.loop_triangles, "vertices", np.int32, nt * 3).reshape(-1, 3)
    loops = get(me.loop_triangles, "loops", np.int32, nt * 3).reshape(-1, 3)
    slot = get(me.loop_triangles, "material_index", np.int32, nt)
    normals = get(me.corner_normals, "vector", np.float32, len(me.corner_normals) * 3).reshape(-1, 3)[loops]
    if me.uv_layers.active:
        data = me.uv_layers.active.uv
        uvs = get(data, "vector", np.float32, len(data) * 2).reshape(-1, 2)[loops]
    else:
        uvs = np.zeros((nt, 3, 2), np.float32)
    lut = np.array([materials.get(m) for m in slot_materials] or [materials.default], np.int32)
    return Mesh(name, verts, tris, normals.astype(np.float32), uvs.astype(np.float32),
                lut[np.clip(slot, 0, len(lut) - 1)])


def extract_geometry(depsgraph, materials):
    meshes, cache, mesh_ids, matrices, obj_ids = [], {}, [], [], []
    for inst in depsgraph.object_instances:
        if not inst.show_self:
            continue
        obj = inst.object                       # already evaluated
        if obj.type not in GEOMETRY_TYPES:
            continue
        slots = [s.material for s in obj.material_slots]
        # Same evaluated datablock + same materials -> one shared BLAS
        data = obj.data
        key = (data.as_pointer(), tuple(getattr(m, "name_full", None) for m in slots))
        if key not in cache:
            me = obj.to_mesh()
            try:
                arrays = _mesh_arrays(me, obj.name_full, slots, materials) if me else None
            finally:
                obj.to_mesh_clear()
            cache[key] = None if arrays is None else len(meshes)
            if arrays is not None:
                meshes.append(arrays)
        if cache[key] is None:
            continue
        m = _mat4(inst.matrix_world)            # copy now: the iterator reuses storage
        if abs(np.linalg.det(m[:3, :3])) < 1e-12:
            continue
        mesh_ids.append(cache[key]); matrices.append(m); obj_ids.append(obj.pass_index)
    return meshes, Instances.create(mesh_ids, matrices or np.zeros((0, 4, 4)), obj_ids)


def extract_camera(scene, depsgraph, width, height):
    obj = scene.camera.evaluated_get(depsgraph)
    cam = obj.data
    if cam.type != "PERSP":
        raise ValueError("only perspective cameras are supported")
    ax = width * scene.render.pixel_aspect_x
    ay = height * scene.render.pixel_aspect_y
    horizontal = cam.sensor_fit == "HORIZONTAL" or (cam.sensor_fit == "AUTO" and ax >= ay)
    sensor = cam.sensor_height if cam.sensor_fit == "VERTICAL" else cam.sensor_width
    tan_fit = 0.5 * sensor / cam.lens
    tx = tan_fit if horizontal else tan_fit * ax / ay
    ty = tan_fit * ay / ax if horizontal else tan_fit
    m = _mat4(obj.matrix_world)
    m[:3, :3] /= np.linalg.norm(m[:3, :3], axis=0)
    radius, focus = 0.0, 1.0
    if cam.dof.use_dof:
        radius = cam.lens / 1000 / (2 * cam.dof.aperture_fstop) / scene.unit_settings.scale_length
        focus = cam.dof.focus_distance
        if cam.dof.focus_object:
            target = _mat4(cam.dof.focus_object.evaluated_get(depsgraph).matrix_world)[:3, 3]
            focus = abs(float(np.dot(target - m[:3, 3], -m[:3, 2])))
    return Camera(m.astype(np.float32), tx, ty, cam.shift_x * 2 * tan_fit, cam.shift_y * 2 * tan_fit,
                  radius, max(focus, 1e-4))


def extract_lights(depsgraph, warnings):
    rows = []
    for inst in depsgraph.object_instances:
        obj = inst.object
        if obj.type != "LIGHT" or not inst.show_self:
            continue
        L, m = obj.data, _mat4(inst.matrix_world)
        row = np.zeros(LIGHT_COLS, np.float32)
        row[1:4] = m[:3, 3]
        row[4:7] = -m[:3, 2] / np.linalg.norm(m[:3, 2])
        row[7:10] = np.array(L.color[:3]) * L.energy
        if L.type == "POINT":
            row[0] = LIGHT_POINT
        elif L.type == "SUN":
            row[0] = LIGHT_SUN
        elif L.type == "SPOT":
            row[0] = LIGHT_SPOT
            row[13] = math.cos(L.spot_size / 2)                                   # outer
            row[17] = math.cos(L.spot_size / 2 * (1 - L.spot_blend))              # inner
        elif L.type == "AREA":
            row[0] = LIGHT_AREA
            sy = L.size_y if L.shape in ("RECTANGLE", "ELLIPSE") else L.size
            row[10:13] = m[:3, 0] * L.size
            row[14:17] = m[:3, 1] * sy
            row[17] = float(L.shape in ("DISK", "ELLIPSE"))
        if L.type in ("POINT", "SPOT") and L.shadow_soft_size > 0:
            warnings.append(f"light '{obj.name_full}': soft radius ignored (hard shadows)")
        rows.append(row)
    return np.array(rows, np.float32).reshape(-1, LIGHT_COLS)


def extract_world(world, warnings):
    if world is None:
        return np.zeros(3, np.float32)
    if world.use_nodes and world.node_tree:
        bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
        if bg:
            if bg.inputs["Color"].is_linked or bg.inputs["Strength"].is_linked:
                warnings.append("world: linked inputs (e.g. HDRI) are not supported")
            return np.array(bg.inputs["Color"].default_value[:3], np.float32) * bg.inputs["Strength"].default_value
        warnings.append("world: no Background node; black")
        return np.zeros(3, np.float32)
    return np.array(world.color[:3], np.float32)


def extract_scene(scene, depsgraph, width=None, height=None):
    width = width or scene.render.resolution_x * scene.render.resolution_percentage // 100
    height = height or scene.render.resolution_y * scene.render.resolution_percentage // 100
    warnings = []
    materials = _Materials(warnings)
    meshes, instances = extract_geometry(depsgraph, materials)
    pack = ScenePack(meshes, instances, np.array(materials.rows, np.float32),
                     extract_camera(scene, depsgraph, width, height),
                     extract_lights(depsgraph, warnings), extract_world(scene.world, warnings),
                     materials.textures, sorted(set(warnings)))
    pack.validate()
    return pack
