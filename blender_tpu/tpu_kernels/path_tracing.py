"""Wavefront-style path tracer: all rays advance one bounce per lax.scan step.

NEE / MIS separation:
  * Analytic lights (point, sun, spot, area) are NOT in the BVH, so BSDF rays can never hit
    them. NEE is their only estimator -> no MIS weight, no double counting.
  * Emissive meshes and the world are found only by BSDF sampling.
  Adding emissive-triangle or environment NEE REQUIRES MIS weights between the two.
"""
import functools
import jax, jax.numpy as jnp
from . import accumulation as acc
from .camera import generate_ray
from .material import fetch, eval_bsdf, sample_bsdf
from .traversal import trace
from ..scene_compiler.scene_pack import LIGHT_POINT, LIGHT_SUN, LIGHT_AREA, LIGHT_SPOT

_EPS = jnp.finfo(jnp.float32).eps
_FAR = 1e30


def _offset(p, ng, direction, scale):
    """Error-bounded offset: grows with coordinate magnitude, no fixed 1e-4."""
    eps = 64 * _EPS * jnp.maximum(jnp.max(jnp.abs(p)), scale)
    return p + jnp.where(jnp.dot(ng, direction) >= 0, eps, -eps) * ng


def _surface(scene, h, o, d):
    tri, inst = jnp.maximum(h["tri"], 0), jnp.maximum(h["inst"], 0)
    M, N = scene["matrix"][inst], scene["normal_matrix"][inst]
    p0, e1, e2 = scene["tri9"][tri].reshape(3, 3)
    w = jnp.stack([1 - h["u"] - h["v"], h["u"], h["v"]])
    # rebuild position from barycentrics: far more accurate than o + t*d
    local = p0 + h["u"] * e1 + h["v"] * e2
    p = M[:3, :3] @ local + M[:3, 3]
    ng = N @ jnp.cross(e1, e2)
    ng = ng / jnp.maximum(jnp.linalg.norm(ng), 1e-30)
    ng = jnp.where(jnp.dot(ng, d) > 0, -ng, ng)
    ns = N @ (w @ scene["normals"][tri])
    ns = ns / jnp.maximum(jnp.linalg.norm(ns), 1e-30)
    ns = jnp.where(jnp.dot(ns, ng) < 0, -ns, ns)
    # magnitude of the terms that went into p, for the ray offset
    scale = jnp.max(jnp.abs(M[:3, :3]) @ (jnp.abs(p0) + jnp.abs(e1) + jnp.abs(e2)) + jnp.abs(M[:3, 3]))
    return p, ng, ns, w @ scene["uvs"][tri], scene["material_ids"][tri], scale


def _sample_light(scene, p, u):
    """-> (wi, distance, incident radiance / pdf)."""
    n = scene["n_lights"]
    L = scene["lights"][jnp.minimum((u[0] * n).astype(jnp.int32), jnp.maximum(n - 1, 0))]
    kind = L[0].astype(jnp.int32)
    pos, axis, power, U, V = L[1:4], L[4:7], L[7:10], L[10:13], L[14:17]
    a, b = u[1] - 0.5, u[2] - 0.5
    disk = L[17] > 0.5
    r, phi = 0.5 * jnp.sqrt(u[1]), 2 * jnp.pi * u[2]
    a, b = jnp.where(disk, r * jnp.cos(phi), a), jnp.where(disk, r * jnp.sin(phi), b)
    q = jnp.where(kind == LIGHT_AREA, pos + a * U + b * V, pos)
    to = q - p
    dist = jnp.maximum(jnp.linalg.norm(to), 1e-6)
    wi = to / dist
    cos_axis = jnp.dot(-wi, axis)
    point = power / (4 * jnp.pi * dist * dist)
    area = power * jnp.maximum(cos_axis, 0) / (jnp.pi * dist * dist)
    cone = jnp.clip((cos_axis - L[13]) / jnp.maximum(L[17] - L[13], 1e-4), 0, 1)
    spot = point * cone * cone * (3 - 2 * cone)
    Li = jnp.where(kind == LIGHT_AREA, area, jnp.where(kind == LIGHT_SPOT, spot, point))
    sun = kind == LIGHT_SUN
    wi = jnp.where(sun, -axis, wi)
    dist = jnp.where(sun, _FAR, dist)
    Li = jnp.where(sun, power, Li)
    return wi, dist, Li * n


def trace_path(scene, pixel, sample, seed, width, height, max_depth, rr_start, max_steps):
    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(seed), sample), pixel)
    key, sub = jax.random.split(key)
    o, d = generate_ray(scene["camera"], pixel % width, pixel // width, width, height,
                        jax.random.uniform(sub, (4,)))
    three = jnp.zeros(3, jnp.float32)

    def bounce(c, depth):
        o, d, thr, rad, alive, key, overflow, visits = c
        key, sub = jax.random.split(key)
        u = jax.random.uniform(sub, (8,))
        h = trace(scene, o, d, _FAR, alive, max_steps)
        found = alive & (h["tri"] >= 0)
        rad = rad + jnp.where(alive & (h["tri"] < 0), thr * scene["world"], 0.0)

        p, ng, ns, uv, mid, scale = _surface(scene, h, o, d)
        mat = fetch(scene, mid, uv)
        wo = -d
        rad = rad + jnp.where(found, thr * mat["emit"], 0.0)

        # next-event estimation
        wl, dist, Li = _sample_light(scene, p, u[0:3])
        f, _ = eval_bsdf(mat, ns, wo, wl)
        so = _offset(p, ng, wl, scale)
        want = found & (scene["n_lights"] > 0) & (jnp.dot(ng, wl) > 0) & (jnp.max(f * Li) > 0)
        sh = trace(scene, so, wl, jnp.minimum(dist * (1 - 1e-4), _FAR), want, max_steps, any_hit=True)
        rad = rad + jnp.where(want & (sh["tri"] < 0), thr * f * Li, 0.0)

        # continue the path
        wi, weight = sample_bsdf(mat, ns, wo, u[3:6])
        thr_new = thr * weight
        alive_new = found & (jnp.dot(ng, wi) > 0) & (jnp.max(thr_new) > 0)
        q = jnp.where(depth >= rr_start, jnp.clip(jnp.max(thr_new), 0.05, 0.95), 1.0)
        alive_new = alive_new & (u[6] < q)
        thr_new = thr_new / q
        aov = (jnp.where(found, mat["base"], 0.0), jnp.where(found, ns, 0.0),
               jnp.where(found, h["t"], 0.0), jnp.where(found, mat["rough"], 0.0))
        o = jnp.where(found, _offset(p, ng, wi, scale), o)
        d = jnp.where(found, wi, d)
        overflow = overflow | h["overflow"] | sh["overflow"]
        visits = visits + h["steps"] + sh["steps"]
        return (o, d, thr_new, rad, alive_new, key, overflow, visits), aov

    init = (o, d, jnp.ones(3, jnp.float32), three, jnp.bool_(True), key, jnp.bool_(False), jnp.int32(0))
    carry, aovs = jax.lax.scan(bounce, init, jnp.arange(max_depth))
    rad, overflow, visits = carry[3], carry[6], carry[7]
    finite = jnp.all(jnp.isfinite(rad))
    first = jax.tree.map(lambda a: a[0], aovs)
    return jnp.where(finite, rad, 0.0), first, overflow, ~finite, visits


@functools.partial(jax.jit, static_argnames=("width", "height", "spp", "max_depth", "rr_start", "max_steps"))
def render_batch(scene, pixels, first_sample, seed, width, height, spp, max_depth, rr_start, max_steps):
    """Summed samples for a chunk of pixel ids -> dict of [R,...] sums."""
    trace_all = jax.vmap(trace_path, in_axes=(None, 0, None, None, None, None, None, None, None))
    r = pixels.shape[0]

    def one(c, s):
        sums, overflow, bad, visits = c
        rad, aov, ov, nf, nv = trace_all(scene, pixels, first_sample + s, seed, width, height,
                                     max_depth, rr_start, max_steps)
        sums = tuple(acc.add(a, x) for a, x in zip(sums, (rad,) + aov))
        return (sums, overflow + ov.sum(), bad + nf.sum(), visits + nv.sum()), None

    shapes = [(r, 3), (r, 3), (r, 3), (r,), (r,)]
    init = (tuple(acc.init(s) for s in shapes), jnp.int32(0), jnp.int32(0), jnp.int32(0))
    (sums, overflow, bad, visits), _ = jax.lax.scan(one, init, jnp.arange(spp))
    names = ("rgb", "albedo", "normal", "depth", "roughness")
    out = {n: s[0] for n, s in zip(names, sums)}
    out.update(overflow=overflow, nonfinite=bad, node_visits=visits)
    return out
