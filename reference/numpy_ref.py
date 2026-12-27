"""Slow, obvious float64 ray math. Independent of the JAX kernels on purpose."""
import numpy as np


def ray_triangle(o, d, p0, p1, p2):
    """Plane + edge tests (deliberately not Moller-Trumbore)."""
    n = np.cross(p1 - p0, p2 - p0)
    den = n @ d
    if abs(den) < 1e-15:
        return np.inf
    t = n @ (p0 - o) / den
    if t <= 0:
        return np.inf
    p = o + t * d
    for a, b in ((p0, p1), (p1, p2), (p2, p0)):
        if np.cross(b - a, p - a) @ n < -1e-12 * (n @ n):
            return np.inf
    return t


def ray_sphere(o, d, c, r):
    oc = o - c
    a, b, q = d @ d, oc @ d, oc @ oc - r * r
    disc = b * b - a * q
    if disc < 0:
        return np.inf
    for t in ((-b - np.sqrt(disc)) / a, (-b + np.sqrt(disc)) / a):
        if t > 0:
            return t
    return np.inf


def brute_force(scene, o, d):
    best = np.inf
    for i, mid in enumerate(scene.instances.mesh_id):
        M = scene.instances.matrix_world[i].astype(np.float64)
        m = scene.meshes[mid]
        v = m.vertices.astype(np.float64) @ M[:3, :3].T + M[:3, 3]
        for tri in m.triangles:
            best = min(best, ray_triangle(o, d, *v[tri]))
    return best
