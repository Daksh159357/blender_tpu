"""Keeps the compiled scene resident on every local device; re-uploads only dirty groups."""
import jax, numpy as np
from .device import detect
from ..acceleration.compile import compile_static, compile_transforms, compile_lights, traversal_bound


class SceneMemoryManager:
    def __init__(self, devices=None, budget_fraction=0.7, width=4):
        self.width = width          # BVH branching: 2 (stackless) or e.g. 4, 8, 16, 64
        self.devices = list(devices or detect()[0])
        self.budget_fraction = budget_fraction
        self.resident = [{} for _ in self.devices]
        self.hashes, self._static_host = {}, None
        self.max_steps = 0
        self.last_upload_bytes = 0

    def _check_budget(self, nbytes):
        for d in self.devices:
            s = (d.memory_stats() or {}) if hasattr(d, "memory_stats") else {}
            if "bytes_limit" in s:
                free = s["bytes_limit"] * self.budget_fraction - s.get("bytes_in_use", 0)
                if nbytes > free:
                    raise MemoryError(f"scene needs {nbytes} B, device {d.id} has {int(free)} B in budget")

    def update(self, scene):
        """Returns the list of groups uploaded."""
        h = scene.hashes()
        dirty = [k for k in h if h[k] != self.hashes.get(k)]
        if "static" in dirty:          # everything is replaced, so everything must be re-sent
            dirty = list(h)
        host = {}
        if "static" in dirty:
            self._static_host = compile_static(scene, self.width)
            host.update(self._static_host)
        if "static" in dirty or "transforms" in dirty:
            host.update(compile_transforms(scene, self._static_host))
            self.max_steps = traversal_bound(scene, self._static_host)
        if "lights" in dirty:
            host.update(compile_lights(scene))
        if "camera" in dirty:
            host["camera"] = scene.camera.packed()
        self.last_upload_bytes = sum(np.asarray(v).nbytes for v in host.values())
        if "static" in dirty:          # replaces the old buffers, so drop them first
            for r in self.resident:
                r.clear()
            self.hashes = {}           # a failed upload must not look resident
        self._check_budget(self.last_upload_bytes)
        for r, d in zip(self.resident, self.devices):
            r.update({k: jax.device_put(v, d) for k, v in host.items()})
        self.hashes = h
        return dirty

    def block_until_ready(self):
        jax.block_until_ready(self.resident)

    def resident_bytes(self):
        return sum(v.nbytes for v in self.resident[0].values())
