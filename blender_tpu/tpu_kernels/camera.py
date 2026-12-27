"""Pinhole / thin-lens camera. cam layout: see Camera.packed()."""
import jax.numpy as jnp


def generate_ray(cam, px, py, width, height, u):
    """px,py pixel coords (py=0 is top); u: 4 uniforms (jitter, lens)."""
    R, o = cam[:9].reshape(3, 3), cam[9:12]
    tx, ty, sx, sy, lens, focus = cam[12:18]
    x = ((px + u[0]) / width * 2 - 1) * tx + sx
    y = (1 - (py + u[1]) / height * 2) * ty + sy
    target = jnp.stack([x, y, -1.0]) * focus
    r, phi = jnp.sqrt(u[2]) * lens, 2 * jnp.pi * u[3]
    origin = jnp.stack([r * jnp.cos(phi), r * jnp.sin(phi), 0.0])
    d = R @ (target - origin)
    return o + R @ origin, d / jnp.linalg.norm(d)
