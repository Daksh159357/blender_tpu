"""ScenePack -> flat NumPy arrays. Two levels: one BLAS per unique mesh, one TLAS over instances."""
import numpy as np
from ..scene_compiler.texture_packing import pack_atlas
from ..scene_compiler.scene_pack import LIGHT_COLS
from .bvh_builder import build_bvh

LEAF_SIZE = 4


def compile_static(scene):
    scene.validate()
    verts, tris, norms, uvs, mats, roots, blas = [], [], [], [], [], [], []
    v0 = t0 = n0 = 0
    for m in scene.meshes:
        p = m.vertices[m.triangles]
        nodes, order = build_bvh(p.min(1), p.max(1), LEAF_SIZE)
        nodes["first"] = np.where(nodes["count"] > 0, nodes["first"] + t0, 0).astype(np.int32)
        nodes["skip"] = np.where(nodes["skip"] >= 0, nodes["skip"] + n0, -1).astype(np.int32)
        roots.append(n0); blas.append(nodes)
        verts.append(m.vertices); tris.append(m.triangles[order] + v0)
        norms.append(m.normals[order]); uvs.append(m.uvs[order]); mats.append(m.material_ids[order])
        v0 += len(m.vertices); t0 += len(m.triangles); n0 += len(nodes["skip"])
    atlas, table = pack_atlas(scene.textures)
    out = dict(vertices=np.concatenate(verts).astype(np.float32),
               triangles=np.concatenate(tris).astype(np.int32),
               normals=np.concatenate(norms).astype(np.float32),
               uvs=np.concatenate(uvs).astype(np.float32),
               material_ids=np.concatenate(mats).astype(np.int32),
               materials=scene.materials.astype(np.float32), atlas=atlas, tex_table=table,
               mesh_root=np.array(roots, np.int32), mesh_id=scene.instances.mesh_id,
               object_index=scene.instances.object_index)
    for k in blas[0]:
        out["blas_" + k] = np.concatenate([b[k] for b in blas])
    return out


def compile_transforms(scene, static):
    inst = scene.instances
    M = inst.matrix_world.astype(np.float64)
    lo, hi = [], []
    for i, mid in enumerate(inst.mesh_id):
        r = static["mesh_root"][mid]
        a, b = static["blas_bmin"][r], static["blas_bmax"][r]
        corners = np.array([[x, y, z] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])])
        w = corners @ M[i, :3, :3].T + M[i, :3, 3]
        lo.append(w.min(0)); hi.append(w.max(0))
    nodes, order = build_bvh(np.array(lo), np.array(hi), leaf_size=1)
    # leaf 'first' holds the instance id itself; node count is 2I-1, so no recompiles
    nodes["first"] = np.where(nodes["count"] > 0, order[np.minimum(nodes["first"], len(order) - 1)], 0).astype(np.int32)
    out = {"tlas_" + k: v for k, v in nodes.items()}
    out["matrix"] = inst.matrix_world
    out["inv_matrix"] = np.linalg.inv(M).astype(np.float32)
    out["normal_matrix"] = inst.inv_transpose_normal
    return out


def compile_lights(scene):
    n = len(scene.lights)
    lights = scene.lights if n else np.zeros((1, LIGHT_COLS), np.float32)
    return dict(lights=lights.astype(np.float32), n_lights=np.array(n, np.int32),
                world=scene.world.astype(np.float32))


def traversal_bound(scene, static):
    """Worst-case node visits for one ray."""
    ends = np.append(static["mesh_root"], len(static["blas_skip"]))
    sizes = np.diff(ends)
    return int(2 * len(scene.instances.mesh_id) - 1 + sizes[scene.instances.mesh_id].sum())
