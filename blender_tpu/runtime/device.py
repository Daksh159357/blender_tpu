"""Runtime detection only; nothing about chip count or HBM size is assumed."""
import jax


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
