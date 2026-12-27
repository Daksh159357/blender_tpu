"""Tile pixels into fixed-size chunks and spread them over local devices (scene is replicated)."""
import dataclasses
import jax, numpy as np
from ..tpu_kernels.path_tracing import render_batch


@dataclasses.dataclass(frozen=True)
class RenderSettings:
    width: int = 128
    height: int = 128
    spp: int = 16
    spp_per_call: int = 4
    chunk: int = 4096
    max_depth: int = 6
    rr_start: int = 3
    seed: int = 0
    max_steps: int = 0   # 0 = worst-case bound (exact); lower it to cap latency


def dispatch(manager, st: RenderSettings):
    """Asynchronously submit all work; returns handles (device arrays)."""
    n = st.width * st.height
    chunk = min(st.chunk, n)
    steps = st.max_steps or manager.max_steps
    jobs = []
    for j, start in enumerate(range(0, n, chunk)):
        dev = j % len(manager.devices)
        ids = np.minimum(np.arange(start, start + chunk), n - 1).astype(np.int32)   # pad: one shape
        pix = jax.device_put(ids, manager.devices[dev])
        for first in range(0, st.spp, st.spp_per_call):
            k = min(st.spp_per_call, st.spp - first)
            out = render_batch(manager.resident[dev], pix, first, st.seed, width=st.width,
                               height=st.height, spp=k, max_depth=st.max_depth,
                               rr_start=st.rr_start, max_steps=steps)
            jobs.append((start, min(chunk, n - start), out))
    return jobs


def download(jobs, st: RenderSettings):
    """Averages into HxW(xC) float32 images, row 0 = top."""
    n = st.width * st.height
    shapes = dict(rgb=(n, 3), albedo=(n, 3), normal=(n, 3), depth=(n,), roughness=(n,))
    img = {k: np.zeros(s, np.float32) for k, s in shapes.items()}
    stats = dict(overflow=0, nonfinite=0)
    for start, valid, out in jobs:
        for k in img:
            img[k][start:start + valid] += np.asarray(out[k])[:valid]
        for k in stats:
            stats[k] += int(out[k])
    res = {k: (v / st.spp).reshape(st.height, st.width, *v.shape[1:]) for k, v in img.items()}
    res["stats"] = stats   # overflow > 0 means traversal was truncated (biased image)
    return res


def render(manager, st: RenderSettings):
    return download(dispatch(manager, st), st)
