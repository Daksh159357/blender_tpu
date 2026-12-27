"""Stackless two-level traversal for ONE ray (vmap it). State is a handful of scalars.

Object-space directions are not renormalised, so t is the same in world and object space.
"""
import jax, jax.numpy as jnp
from ..acceleration.compile import LEAF_SIZE
from .intersection import safe_inverse, slab, moller_trumbore


def trace(scene, o, d, tmax, active, max_steps, any_hit=False):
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
