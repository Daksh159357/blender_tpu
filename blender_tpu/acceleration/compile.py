"""ScenePack -> flat NumPy arrays. Two levels: one BLAS per unique mesh, one TLAS over instances."""
import numpy as np
from ..scene_compiler.texture_packing import pack_atlas
from ..scene_compiler.scene_pack import LIGHT_COLS
from .bvh_builder import build_bvh
from .wide_bvh import collapse_to_wide, depth

LEAF_SIZE = 4


def _pack_nodes(prefix, n):
    """One row per node, so a traversal step needs only three gathers."""
    return {prefix + "_box": np.concatenate([n["bmin"], n["bmax"]], 1),
            prefix + "_leaf": np.stack([n["first"], n["count"]], 1),
            prefix + "_links": n["links"]}


def compile_static(scene, width=2):
    scene.validate()
    tris, norms, uvs, mats, roots, blas, wide, sizes, depths = [], [], [], [], [], [], [], [], []
    t0 = n0 = w0 = 0
    for m in scene.meshes:
        p = m.vertices[m.triangles]
        nodes, order = build_bvh(p.min(1), p.max(1), LEAF_SIZE)
        if width > 2:
            w = collapse_to_wide(nodes, width)        # before the offsets below are applied
            depths.append(depth(w))
            sizes.append(len(w["ref"]) + int((w["count"] > 0).sum()))   # max stack pops
            w["ref"] = np.where(w["count"] == 0, w["ref"] + w0,
                                np.where(w["count"] > 0, w["ref"] + t0, 0)).astype(np.int32)
            wide.append(w)
        nodes["first"] = np.where(nodes["count"] > 0, nodes["first"] + t0, 0).astype(np.int32)
        nodes["links"] = np.where(nodes["links"] >= 0, nodes["links"] + n0, -1).astype(np.int32)
        roots.append(w0 if width > 2 else n0); blas.append(nodes)
        w0 += len(wide[-1]["ref"]) if width > 2 else 0
        c = p[order]                              # [T,3,3] -> v0, edge1, edge2 in leaf order
        tris.append(np.concatenate([c[:, 0], c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]], 1))
        norms.append(m.normals[order]); uvs.append(m.uvs[order]); mats.append(m.material_ids[order])
        t0 += len(m.triangles); n0 += len(nodes["skip"])
    atlas, table = pack_atlas(scene.textures)
    out = dict(tri9=np.concatenate(tris).astype(np.float32),
               normals=np.concatenate(norms).astype(np.float32),
               uvs=np.concatenate(uvs).astype(np.float32),
               material_ids=np.concatenate(mats).astype(np.int32),
               materials=scene.materials.astype(np.float32), atlas=atlas, tex_table=table,
               mesh_root=np.array(roots, np.int32), mesh_id=scene.instances.mesh_id,
               mesh_bounds=np.array([np.concatenate([b["bmin"][0], b["bmax"][0]]) for b in blas], np.float32),
               object_index=scene.instances.object_index)
    if width > 2:
        out.update({"blas_w" + k: np.concatenate([w[k] for w in wide]) for k in wide[0]})
        out["mesh_pops"] = np.array(sizes, np.int32)
        out["mesh_depth"] = np.array(depths, np.int32)
    else:
        out.update(_pack_nodes("blas", {k: np.concatenate([b[k] for b in blas]) for k in blas[0]}))
    return out


def compile_transforms(scene, static):
    inst = scene.instances
    M = inst.matrix_world.astype(np.float64)
    lo, hi = [], []
    for i, mid in enumerate(inst.mesh_id):
        a, b = static["mesh_bounds"][mid, :3], static["mesh_bounds"][mid, 3:]
        corners = np.array([[x, y, z] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])])
        w = corners @ M[i, :3, :3].T + M[i, :3, 3]
        lo.append(w.min(0)); hi.append(w.max(0))
    nodes, order = build_bvh(np.array(lo), np.array(hi), leaf_size=1)
    slot = nodes["first"].copy()
    # leaf 'first' holds the instance id itself; node count is 2I-1, so no recompiles
    nodes["first"] = np.where(nodes["count"] > 0, order[np.minimum(nodes["first"], len(order) - 1)], 0).astype(np.int32)
    if "blas_wbox" in static:
        width = static["blas_wbox"].shape[1]
        w = collapse_to_wide(dict(nodes, first=slot), width)
        leaf = w["count"] > 0
        w["ref"] = np.where(leaf, order[np.minimum(w["ref"], len(order) - 1)], w["ref"]).astype(np.int32)
        pad = max(len(inst.mesh_id) - 1, 1) - len(w["ref"])      # fixed shape: refits never recompile
        out = {"tlas_w" + k: np.concatenate([v, np.full((pad,) + v.shape[1:], -1 if k == "count" else 0, v.dtype)])
               for k, v in w.items()}
        levels = depth(w) + int(static["mesh_depth"].max())
        stack = -(-(levels * (width - 1) + 2) // 16) * 16
        out["stack_shape"] = np.zeros(stack, np.int8)            # its SHAPE sizes the traversal stack
    else:
        out = _pack_nodes("tlas", nodes)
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
    if "blas_wbox" in static:
        n = len(scene.instances.mesh_id)
        return int(max(n - 1, 1) + n + static["mesh_pops"][scene.instances.mesh_id].sum())
    ends = np.append(static["mesh_root"], len(static["blas_leaf"]))
    sizes = np.diff(ends)
    return int(2 * len(scene.instances.mesh_id) - 1 + sizes[scene.instances.mesh_id].sum())
