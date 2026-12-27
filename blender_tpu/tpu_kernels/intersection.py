"""FP32 ray/box and Moller-Trumbore. Branch-free; all shapes static."""
import jax.numpy as jnp


def safe_inverse(d):
    tiny = jnp.where(jnp.signbit(d), -1e-20, 1e-20)
    return 1.0 / jnp.where(jnp.abs(d) < 1e-20, tiny, d)


def slab(o, inv_d, bmin, bmax, tmax):
    t0, t1 = (bmin - o) * inv_d, (bmax - o) * inv_d
    near = jnp.maximum(jnp.max(jnp.minimum(t0, t1)), 0.0)
    far = jnp.minimum(jnp.min(jnp.maximum(t0, t1)) * 1.0000004, tmax)
    return near <= far


def moller_trumbore(o, d, p0, p1, p2):
    """One ray vs K triangles ([K,3] each) -> t (inf on miss), u, v."""
    e1, e2 = p1 - p0, p2 - p0
    pv = jnp.cross(d, e2)
    det = jnp.sum(e1 * pv, -1)
    ok = jnp.abs(det) > 1e-30
    inv = 1.0 / jnp.where(ok, det, 1.0)
    tv = o - p0
    u = jnp.sum(tv * pv, -1) * inv
    qv = jnp.cross(tv, e1)
    v = jnp.sum(d * qv, -1) * inv
    t = jnp.sum(e2 * qv, -1) * inv
    eps = 1e-6   # tolerance closes shared-edge cracks (MT is not watertight)
    hit = ok & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps) & (t > 0)
    return jnp.where(hit, t, jnp.inf), u, v
