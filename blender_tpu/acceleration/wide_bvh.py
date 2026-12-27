"""Collapse a binary BVH into W-wide SoA nodes (used when SceneMemoryManager(width > 2)).

Per child slot: count == 0 inner (ref = node), count > 0 leaf (ref = first), count == -1 empty.
"""
import numpy as np


def collapse_to_wide(nodes, width=8):
    ref, count, box = [], [], []

    def kids(i):
        return [i + 1, int(nodes["skip"][i + 1])]

    def area(i):
        d = nodes["bmax"][i] - nodes["bmin"][i]
        return d[0] * d[1] + d[1] * d[2] + d[2] * d[0]

    def rec(i):
        out = len(ref)
        ref.append([0] * width); count.append([-1] * width)
        box.append(np.zeros((width, 6), np.float32))
        slots = [i] if nodes["count"][i] else kids(i)
        while len(slots) < width:
            inner = [s for s in slots if not nodes["count"][s]]
            if not inner:
                break
            s = max(inner, key=area)
            slots.remove(s); slots.extend(kids(s))
        for k, s in enumerate(slots):
            box[out][k] = np.concatenate([nodes["bmin"][s], nodes["bmax"][s]])
            if nodes["count"][s]:
                ref[out][k], count[out][k] = int(nodes["first"][s]), int(nodes["count"][s])
            else:
                ref[out][k], count[out][k] = rec(s), 0
        return out

    rec(0)
    return dict(ref=np.array(ref, np.int32), count=np.array(count, np.int32), box=np.array(box))


def depth(wide, root=0):
    """Number of node levels below and including root."""
    return 1 + max((depth(wide, int(r)) for r, c in zip(wide["ref"][root], wide["count"][root]) if c == 0),
                   default=0)
