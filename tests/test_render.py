import dataclasses
import jax, jax.numpy as jnp, numpy as np, pytest
from blender_tpu.demo import sphere, quad, translate, camera, demo_scene
from blender_tpu.scene_compiler.scene_pack import Mesh, Instances, ScenePack, LIGHT_COLS
from blender_tpu.acceleration.bvh_builder import build_bvh
from blender_tpu.acceleration.wide_bvh import collapse_to_wide
from blender_tpu.runtime.memory_manager import SceneMemoryManager
from blender_tpu.runtime.render_queue import RenderSettings, render
from blender_tpu.tpu_kernels.traversal import trace
from reference.numpy_ref import ray_sphere, ray_triangle, brute_force


def _mat(albedo=0.5, f0=0.0, rough=1.0):
    return np.float32([[albedo] * 3 + [0, rough, 0, 0, 0, f0, -1]])


def _tri():
    v = np.float32([[-1, 0, -1], [1, 0, -1], [0, 0, 1]])
    t = np.int32([[0, 1, 2]])
    return Mesh("tri", v, t, np.tile(np.float32([0, -1, 0]), (1, 3, 1)),
                np.zeros((1, 3, 2), np.float32), np.int32([0]))


@pytest.mark.parametrize("width", [2, 4, 8])
def test_triangle_and_sphere_against_reference(width):
    scene = ScenePack([_tri(), sphere(32, 64)], Instances.create(
        [0, 1], [translate(-2, 0, 0), translate(1.5, 0.5, 0)]), _mat(), camera())
    man = SceneMemoryManager(width=width); man.update(scene)
    rng = np.random.default_rng(1)
    n = 64
    o = np.tile([0.0, -6, 0], (n, 1)) + rng.normal(0, .2, (n, 3))
    target = np.where(np.arange(n)[:, None] % 2, [1.5, .5, 0], [-2.0, 0, 0]) + rng.uniform(-.8, .8, (n, 3))
    d = target - o
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    fn = jax.jit(jax.vmap(lambda o, d: trace(man.resident[0], o, d, 1e30, True, man.max_steps)))
    out = fn(jnp.float32(o), jnp.float32(d))
    assert not np.any(out["overflow"])
    hits = 0
    tri_world = _tri().vertices + [-2, 0, 0]
    for k in range(n):
        ref = brute_force(scene, o[k], d[k])
        got = float(out["t"][k]) if int(out["tri"][k]) >= 0 else np.inf
        assert np.isfinite(ref) == np.isfinite(got), k
        if np.isfinite(ref):
            hits += 1
            assert abs(ref - got) < 2e-5
            analytic = min(ray_triangle(o[k], d[k], *tri_world), ray_sphere(o[k], d[k], np.array([1.5, .5, 0]), 1))
            if np.isfinite(analytic):
                assert abs(analytic - got) < 0.03     # tessellation error
    assert hits > 20


def test_furnace_convex_lambert_equals_albedo():
    """Also catches self-intersection: acne would darken the sphere. Run far from the origin too."""
    for off, radius in ((0, 1.0), (1000, 1.0)):
        cam = camera(tan=0.05)
        m = cam.matrix_world.copy(); m[:3, 3] += off
        scene = ScenePack([sphere(radius=radius)], Instances.create([0], [translate(off, off, off + 1)]),
                          _mat(0.5), dataclasses.replace(cam, matrix_world=m),
                          world=np.float32([1, 1, 1]))
        man = SceneMemoryManager(); man.update(scene)
        img = render(man, RenderSettings(width=8, height=8, spp=32, max_depth=4, rr_start=1))
        assert img["stats"]["overflow"] == img["stats"]["nonfinite"] == 0
        assert abs(img["rgb"].mean() - 0.5) < 0.01, img["rgb"].mean()


def test_point_light_matches_analytic():
    light = np.zeros((1, LIGHT_COLS), np.float32)
    light[0, :10] = [0, 0, 0, 2, 0, 0, -1, 100, 100, 100]
    cam = camera(tan=0.001)
    m = np.eye(4, dtype=np.float32); m[2, 3] = 5       # looking straight down
    scene = ScenePack([quad()], Instances.create([0], [np.eye(4)]), _mat(0.5),
                      dataclasses.replace(cam, matrix_world=m), light)
    man = SceneMemoryManager(); man.update(scene)
    img = render(man, RenderSettings(width=4, height=4, spp=4, max_depth=2))
    expected = 0.5 / np.pi * 100 / (4 * np.pi * 4)
    np.testing.assert_allclose(img["rgb"], expected, rtol=1e-3)


def test_dirty_updates_and_roundtrip(tmp_path):
    scene = demo_scene()
    man = SceneMemoryManager()
    assert set(man.update(scene)) == {"static", "transforms", "camera", "lights"}
    assert man.update(scene) == []
    scene.instances.matrix_world[1, 2, 3] += 0.5
    before = man.resident[0]["tri9"]
    assert man.update(scene) == ["transforms"]
    assert man.resident[0]["tri9"] is before
    scene.materials[0, 0] = 0.1            # static-only edit must keep camera and lights resident
    man.update(scene)
    assert {"camera", "lights", "tlas_wbox", "tri9"} <= set(man.resident[0])
    scene.save(tmp_path / "s.npz")
    assert ScenePack.load(tmp_path / "s.npz").hashes() == scene.hashes()


def test_wide_bvh_keeps_every_primitive():
    lo = np.random.default_rng(0).random((57, 3))
    nodes, order = build_bvh(lo, lo + .1)
    w = collapse_to_wide(nodes)
    assert w["count"][w["count"] > 0].sum() == 57 == len(set(order.tolist()))


def test_wide_refit_keeps_shapes():
    """Moving instances must not change array shapes (no recompile)."""
    scene = demo_scene()
    man = SceneMemoryManager(width=8); man.update(scene)
    shapes = {k: v.shape for k, v in man.resident[0].items()}
    scene.instances.matrix_world[1, 0, 3] += 3
    assert man.update(scene) == ["transforms"]
    assert shapes == {k: v.shape for k, v in man.resident[0].items()}


def test_octant_links_visit_every_node_once():
    lo = np.random.default_rng(3).random((200, 3))
    nodes, _ = build_bvh(lo, lo + .05)
    for octant in range(8):
        i, seen = 0, []
        while i >= 0:
            seen.append(i)
            i = int(nodes["links"][i, octant, 0])
        assert sorted(seen) == list(range(len(nodes["skip"])))
