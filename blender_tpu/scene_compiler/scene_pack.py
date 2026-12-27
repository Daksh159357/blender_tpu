"""ScenePack: the only contract between Blender and the renderer (NumPy, no bpy, no jax).

Three groups, hashed separately so animation frames re-upload only what changed:
  static  : meshes, instance->mesh mapping, materials, textures
  dynamic : transforms, camera, lights/world
"""
from __future__ import annotations
import dataclasses, hashlib, json
import numpy as np

# material row layout
M_BASE, M_METAL, M_ROUGH, M_EMIT, M_F0, M_TEX = slice(0, 3), 3, 4, slice(5, 8), 8, 9
MAT_COLS = 10
# light row layout: type, position, direction, color*power, u (w/ cos_outer), v (w/ cos_inner)
LIGHT_POINT, LIGHT_SUN, LIGHT_AREA, LIGHT_SPOT = 0, 1, 2, 3
LIGHT_COLS = 18


@dataclasses.dataclass
class Mesh:
    name: str
    vertices: np.ndarray      # [V,3] f32, object space
    triangles: np.ndarray     # [T,3] i32
    normals: np.ndarray       # [T,3,3] f32, per-corner
    uvs: np.ndarray           # [T,3,2] f32
    material_ids: np.ndarray  # [T] i32, global material index


@dataclasses.dataclass
class Instances:
    mesh_id: np.ndarray               # [I] i32
    matrix_world: np.ndarray          # [I,4,4] f32
    inv_transpose_normal: np.ndarray  # [I,3,3] f32
    object_index: np.ndarray          # [I] i32

    @staticmethod
    def create(mesh_id, matrices, object_index=None):
        m = np.asarray(matrices, np.float64).reshape(-1, 4, 4)
        nm = np.linalg.inv(m[:, :3, :3]).transpose(0, 2, 1)
        idx = np.arange(len(m)) if object_index is None else object_index
        return Instances(np.asarray(mesh_id, np.int32), m.astype(np.float32),
                         nm.astype(np.float32), np.asarray(idx, np.int32))


@dataclasses.dataclass
class Camera:
    matrix_world: np.ndarray   # [4,4], looks down -Z, +Y up, no scale
    tan_half_x: float
    tan_half_y: float
    shift_x: float = 0.0       # image-plane offset at unit distance
    shift_y: float = 0.0
    lens_radius: float = 0.0
    focus_distance: float = 1.0

    def packed(self) -> np.ndarray:
        m = np.asarray(self.matrix_world, np.float32)
        return np.concatenate([m[:3, :3].ravel(), m[:3, 3], np.array(
            [self.tan_half_x, self.tan_half_y, self.shift_x, self.shift_y,
             self.lens_radius, self.focus_distance], np.float32)]).astype(np.float32)


@dataclasses.dataclass
class ScenePack:
    meshes: list
    instances: Instances
    materials: np.ndarray                       # [M,MAT_COLS] f32
    camera: Camera
    lights: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0, LIGHT_COLS), np.float32))
    world: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(3, np.float32))
    textures: list = dataclasses.field(default_factory=list)  # (rgba[H,W,4], colorspace)
    warnings: list = dataclasses.field(default_factory=list)

    def validate(self):
        assert self.meshes and len(self.instances.mesh_id), "scene has no geometry"
        for m in self.meshes:
            t = len(m.triangles)
            assert t and m.triangles.min() >= 0 and m.triangles.max() < len(m.vertices), m.name
            assert len(m.normals) == len(m.uvs) == len(m.material_ids) == t, m.name
            assert m.material_ids.min() >= 0 and m.material_ids.max() < len(self.materials), m.name
            assert np.isfinite(m.vertices).all(), m.name

    def hashes(self) -> dict:
        def h(*items):
            d = hashlib.blake2b(digest_size=16)
            for a in items:
                if isinstance(a, str):
                    d.update(a.encode())
                else:
                    a = np.ascontiguousarray(a)
                    d.update(f"{a.dtype.str}{a.shape}".encode())
                    d.update(a.tobytes())
            return d.hexdigest()
        geo = [x for m in self.meshes for x in (m.vertices, m.triangles, m.normals, m.uvs, m.material_ids)]
        tex = [x for t in self.textures for x in t]
        i = self.instances
        return {
            "static": h(*geo, i.mesh_id, i.object_index, self.materials, *tex),
            "transforms": h(i.matrix_world),
            "camera": h(self.camera.packed()),
            "lights": h(self.lights, self.world),
        }

    def save(self, path):
        out, meta = {}, {"meshes": [m.name for m in self.meshes],
                         "colorspaces": [c for _, c in self.textures], "warnings": self.warnings}
        for k, m in enumerate(self.meshes):
            for f in ("vertices", "triangles", "normals", "uvs", "material_ids"):
                out[f"mesh{k}_{f}"] = getattr(m, f)
        for f, v in dataclasses.asdict(self.instances).items():
            out[f"inst_{f}"] = v
        for k, v in dataclasses.asdict(self.camera).items():
            out[f"cam_{k}"] = np.asarray(v)
        for k, (img, _) in enumerate(self.textures):
            out[f"tex{k}"] = img
        np.savez_compressed(path, materials=self.materials, lights=self.lights,
                            world=self.world, meta=json.dumps(meta), **out)

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        meshes = [Mesh(n, *[z[f"mesh{k}_{f}"] for f in ("vertices", "triangles", "normals", "uvs", "material_ids")])
                  for k, n in enumerate(meta["meshes"])]
        inst = Instances(*[z[f"inst_{f.name}"] for f in dataclasses.fields(Instances)])
        cam = Camera(**{f.name: (z[f"cam_{f.name}"] if f.name == "matrix_world" else float(z[f"cam_{f.name}"]))
                        for f in dataclasses.fields(Camera)})
        tex = [(z[f"tex{k}"], c) for k, c in enumerate(meta["colorspaces"])]
        return ScenePack(meshes, inst, z["materials"], cam, z["lights"], z["world"], tex, meta["warnings"])
