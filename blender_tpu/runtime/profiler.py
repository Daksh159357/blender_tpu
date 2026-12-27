"""Benchmark harness. Every timer stops only after block_until_ready()."""
import statistics, time, contextlib
import jax
from .device import detect
from .memory_manager import SceneMemoryManager
from .render_queue import RenderSettings, dispatch, download


@contextlib.contextmanager
def timer(out, key):
    t = time.perf_counter()
    yield
    out[key] = time.perf_counter() - t


def benchmark(extract_fn, settings: RenderSettings, n_warm=5, manager=None, width=4):
    """extract_fn() -> ScenePack. Returns timings in seconds plus metadata."""
    res = {}
    with timer(res, "t_extract"):
        scene = extract_fn()
    manager = manager or SceneMemoryManager(width=width)
    with timer(res, "t_upload"):       # includes host BVH build + device_put
        manager.update(scene)
        manager.block_until_ready()

    def run():
        jobs = dispatch(manager, settings)
        jax.block_until_ready([j[2] for j in jobs])
        return jobs

    # first call = XLA compile + one full render
    with timer(res, "t_compile"):
        run()
    warm, down = [], []
    for _ in range(n_warm):
        t = {}
        with timer(t, "r"):
            jobs = run()
        with timer(t, "d"):              # fresh arrays each loop, so no host cache hit
            image = download(jobs, settings)
        warm.append(t["r"]); down.append(t["d"])
    res["t_render_warm"] = statistics.median(warm)
    res["t_download"] = statistics.median(down)
    res["samples_per_sec"] = settings.width * settings.height * settings.spp / res["t_render_warm"]
    res["resident_bytes"] = manager.resident_bytes()
    res.update(image["stats"])
    res["devices"] = detect()[1]
    return res, image
