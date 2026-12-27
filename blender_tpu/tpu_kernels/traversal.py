"""Stackless two-level traversal for ONE ray (vmap it). State is a handful of scalars.

Object-space directions are not renormalised, so t is the same in world and object space.
"""
import jax, jax.numpy as jnp
from ..acceleration.compile import LEAF_SIZE
from .intersection import safe_inverse, slab, moller_trumbore


def trace(scene, o, d, tmax, active, max_steps, any_hit=False):
    """Stackless binary or stack-based wide traversal, chosen by what was compiled."""
    fn = _trace_wide if "blas_wbox" in scene else _trace_binary
    return fn(scene, o, d, tmax, active, max_steps, any_hit)


def _trace_binary(scene, o, d, tmax, active, max_steps, any_hit):
    """-> dict(t, tri, inst, u, v, overflow). tri == -1 means miss."""
    def cond(s):
        return (s["node"] >= 0) & (s["steps"] < max_steps)

    def body(s):
        node, inst = s["node"], s["inst"]
        low = inst >= 0                                   # inside a BLAS?
        i = jnp.maximum(inst, 0)
        inv = scene["inv_matrix"][i]
        ro = jnp.where(low, inv[:3, :3] @ o + inv[:3, 3], o)
        rd = jnp.where(low, inv[:3, :3] @ d, d)
        pick = lambda k: jnp.where(low, scene["blas_" + k][node], scene["tlas_" + k][node])
        box, (first, count) = pick("box"), pick("leaf")
        octant = jnp.sum((rd < 0) * jnp.array([1, 2, 4]))
        on_hit, on_miss = jnp.where(low, scene["blas_links"][node, octant],
                                    scene["tlas_links"][node, octant])
        hit = slab(ro, safe_inverse(rd), box[:3], box[3:], s["t"])
        leaf = hit & (count > 0)

        # leaf triangles: fixed LEAF_SIZE, masked
        k = jnp.arange(LEAF_SIZE)
        ids = jnp.minimum(first + k, scene["tri9"].shape[0] - 1)
        tri = scene["tri9"][ids]
        t, u, v = moller_trumbore(ro, rd, tri[:, 0:3], tri[:, 3:6], tri[:, 6:9])
        t = jnp.where(leaf & low & (k < count), t, jnp.inf)
        b = jnp.argmin(t)
        better = t[b] < s["t"]

        enter = leaf & ~low
        nxt = jnp.where(hit & (count == 0), on_hit, on_miss)
        nxt = jnp.where(enter, scene["mesh_root"][scene["mesh_id"][first]], nxt)
        ret = jnp.where(enter, on_miss, s["ret"])
        new_inst = jnp.where(enter, first, inst)
        leave = low & (nxt < 0)                           # BLAS finished -> resume TLAS
        nxt = jnp.where(leave, ret, nxt)
        new_inst = jnp.where(leave, -1, new_inst)
        if any_hit:
            nxt = jnp.where(better, -1, nxt)
        return dict(node=nxt, inst=new_inst, ret=ret, steps=s["steps"] + 1,
                    t=jnp.where(better, t[b], s["t"]),
                    tri=jnp.where(better, ids[b], s["tri"]),
                    hinst=jnp.where(better, inst, s["hinst"]),
                    u=jnp.where(better, u[b], s["u"]), v=jnp.where(better, v[b], s["v"]))

    neg = jnp.int32(-1)
    init = dict(node=jnp.where(active, 0, -1).astype(jnp.int32), inst=neg, ret=neg,
                steps=jnp.int32(0), t=jnp.float32(tmax), tri=neg, hinst=neg,
                u=jnp.float32(0), v=jnp.float32(0))
    s = jax.lax.while_loop(cond, body, init)
    return dict(t=s["t"], tri=s["tri"], inst=s["hinst"], u=s["u"], v=s["v"],
                overflow=s["node"] >= 0, steps=s["steps"])


def _trace_wide(scene, o, d, tmax, active, max_steps, any_hit):
    """Each step pops one entry: W box tests in one vector op, or one leaf, or one instance."""
    size = scene["stack_shape"].shape[0]
    width = scene["blas_wbox"].shape[1]

    def cond(s):
        return (s["sp"] > 0) & (s["steps"] < max_steps)

    def body(s):
        top = s["sp"] - 1
        ref, count, inst = s["ints"][top]
        live = s["near"][top] <= s["t"]                  # culled by a closer hit since the push
        low = inst >= 0
        inv = scene["inv_matrix"][jnp.maximum(inst, 0)]
        ro = jnp.where(low, inv[:3, :3] @ o + inv[:3, 3], o)
        rd = jnp.where(low, inv[:3, :3] @ d, d)

        # inner node: test all children, push hits far-to-near (nearest ends on top)
        inner = live & (count == 0)
        pick = lambda k: jnp.where(low, scene["blas_w" + k][ref], scene["tlas_w" + k][ref])
        box, cref, ccount = pick("box"), pick("ref"), pick("count")
        inv_d = safe_inverse(rd)
        t0, t1 = (box[:, :3] - ro) * inv_d, (box[:, 3:] - ro) * inv_d
        near = jnp.maximum(jnp.minimum(t0, t1).max(-1), 0.0)
        far = jnp.minimum(jnp.maximum(t0, t1).min(-1) * 1.0000004, s["t"])
        hit = inner & (ccount >= 0) & (near <= far)
        order = jnp.argsort(jnp.where(hit, -near, jnp.inf))
        pushed = jnp.stack([cref, ccount, jnp.full(width, inst)], 1)[order]
        pushed_near = near[order]
        n_push = hit.sum()

        # instance entry: replace it with the mesh root
        enter = live & (count > 0) & ~low
        root = jnp.array([scene["mesh_root"][scene["mesh_id"][ref]], 0, ref])
        pushed = jnp.where(enter, pushed.at[0].set(root), pushed)
        pushed_near = jnp.where(enter, pushed_near.at[0].set(s["near"][top]), pushed_near)
        n_push = jnp.where(enter, 1, n_push)

        # triangle leaf
        k = jnp.arange(LEAF_SIZE)
        ids = jnp.minimum(ref + k, scene["tri9"].shape[0] - 1)
        tri = scene["tri9"][ids]
        t, u, v = moller_trumbore(ro, rd, tri[:, 0:3], tri[:, 3:6], tri[:, 6:9])
        t = jnp.where(live & low & (k < count), t, jnp.inf)
        b = jnp.argmin(t)
        better = t[b] < s["t"]

        sp = top + n_push
        if any_hit:
            sp = jnp.where(better, 0, sp)
        return dict(sp=sp, steps=s["steps"] + 1,
                    ints=jax.lax.dynamic_update_slice(s["ints"], pushed, (top, 0)),
                    near=jax.lax.dynamic_update_slice(s["near"], pushed_near, (top,)),
                    t=jnp.where(better, t[b], s["t"]), tri=jnp.where(better, ids[b], s["tri"]),
                    hinst=jnp.where(better, inst, s["hinst"]),
                    u=jnp.where(better, u[b], s["u"]), v=jnp.where(better, v[b], s["v"]))

    neg = jnp.int32(-1)
    ints = jnp.zeros((size, 3), jnp.int32).at[0].set(jnp.array([0, 0, -1]))   # TLAS root
    init = dict(sp=jnp.where(active, 1, 0).astype(jnp.int32), steps=jnp.int32(0), ints=ints,
                near=jnp.zeros(size, jnp.float32), t=jnp.float32(tmax), tri=neg, hinst=neg,
                u=jnp.float32(0), v=jnp.float32(0))
    s = jax.lax.while_loop(cond, body, init)
    return dict(t=s["t"], tri=s["tri"], inst=s["hinst"], u=s["u"], v=s["v"],
                overflow=s["sp"] > 0, steps=s["steps"])
