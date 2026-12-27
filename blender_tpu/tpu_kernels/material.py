"""Lambert + GGX (Smith, Schlick) subset of Principled. Vectors are in world space."""
import jax.numpy as jnp
from ..scene_compiler.scene_pack import M_BASE, M_METAL, M_ROUGH, M_EMIT, M_F0, M_TEX


def sample_texture(scene, tex, uv):
    x0, y0, w, h = scene["tex_table"][tex]
    fx, fy = uv[0] * w - 0.5, uv[1] * h - 0.5
    ix, iy = jnp.floor(fx).astype(jnp.int32), jnp.floor(fy).astype(jnp.int32)
    ax, ay = fx - ix, fy - iy
    get = lambda a, b: scene["atlas"][y0 + jnp.mod(iy + b, h), x0 + jnp.mod(ix + a, w), :3]
    return ((get(0, 0) * (1 - ax) + get(1, 0) * ax) * (1 - ay)
            + (get(0, 1) * (1 - ax) + get(1, 1) * ax) * ay)


def fetch(scene, mat_id, uv):
    m = scene["materials"][mat_id]
    tex = m[M_TEX].astype(jnp.int32)
    base = jnp.where(tex >= 0, sample_texture(scene, jnp.maximum(tex, 0), uv), m[M_BASE])
    return dict(base=base, metal=m[M_METAL], rough=m[M_ROUGH], emit=m[M_EMIT], f0=m[M_F0])


def _basis(n):
    s = jnp.where(n[2] >= 0, 1.0, -1.0)
    a = -1.0 / (s + n[2])
    b = n[0] * n[1] * a
    return (jnp.stack([1 + s * n[0] * n[0] * a, s * b, -s * n[0]]),
            jnp.stack([b, s + n[1] * n[1] * a, -n[1]]))


def _spec_prob(mat):
    return jnp.where(mat["f0"] + mat["metal"] > 0, 0.25 + 0.75 * mat["metal"], 0.0)


def eval_bsdf(mat, n, wo, wi):
    """-> (f * cos, pdf of sample_bsdf)."""
    nl, nv = jnp.dot(n, wi), jnp.maximum(jnp.dot(n, wo), 1e-4)
    cl = jnp.maximum(nl, 1e-6)
    h = wo + wi
    h = h / jnp.maximum(jnp.linalg.norm(h), 1e-8)
    nh, vh = jnp.maximum(jnp.dot(n, h), 0), jnp.maximum(jnp.dot(wo, h), 1e-6)
    a2 = jnp.maximum(mat["rough"] ** 2, 1e-3) ** 2
    D = a2 / (jnp.pi * jnp.maximum(nh * nh * (a2 - 1) + 1, 1e-7) ** 2)
    g1 = lambda c: 2 * c / (c + jnp.sqrt(a2 + (1 - a2) * c * c))
    F0 = mat["f0"] * (1 - mat["metal"]) + mat["base"] * mat["metal"]
    has_spec = (mat["f0"] + mat["metal"]) > 0
    F = jnp.where(has_spec, F0 + (1 - F0) * (1 - vh) ** 5, 0.0)
    spec = F * D * g1(nv) * g1(cl) / (4 * nv * cl)
    diff = (1 - mat["metal"]) * mat["base"] * (1 - F) / jnp.pi
    ps = _spec_prob(mat)
    pdf = ps * D * nh / (4 * vh) + (1 - ps) * cl / jnp.pi
    ok = nl > 0
    return jnp.where(ok, (spec + diff) * cl, 0.0), jnp.where(ok, pdf, 0.0)


def sample_bsdf(mat, n, wo, u):
    """u: 3 uniforms -> (wi, throughput weight f*cos/pdf)."""
    t, b = _basis(n)
    phi = 2 * jnp.pi * u[1]
    a2 = jnp.maximum(mat["rough"] ** 2, 1e-3) ** 2
    spec = u[0] < _spec_prob(mat)
    ct = jnp.where(spec, jnp.sqrt((1 - u[2]) / (1 + (a2 - 1) * u[2])), jnp.sqrt(1 - u[2]))
    st = jnp.sqrt(jnp.maximum(1 - ct * ct, 0))
    v = st * jnp.cos(phi) * t + st * jnp.sin(phi) * b + ct * n   # half vector or cosine dir
    wi = jnp.where(spec, 2 * jnp.dot(wo, v) * v - wo, v)
    f, pdf = eval_bsdf(mat, n, wo, wi)
    return wi, jnp.where(pdf > 1e-8, f / jnp.maximum(pdf, 1e-8), 0.0)
