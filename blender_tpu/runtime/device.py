"""Runtime detection only; nothing about chip count or HBM size is assumed."""
import jax


def enable_compile_cache(path):
    """Reuse XLA binaries between sessions (put path on persistent storage)."""
    jax.config.update("jax_compilation_cache_dir", str(path))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)


def detect():
    devs = jax.local_devices()
    info = []
    for d in devs:
        try:
            stats = d.memory_stats() or {}
        except Exception:
            stats = {}
        info.append(dict(id=d.id, platform=d.platform, kind=d.device_kind,
                         bytes_limit=stats.get("bytes_limit"), bytes_in_use=stats.get("bytes_in_use")))
    return devs, info
