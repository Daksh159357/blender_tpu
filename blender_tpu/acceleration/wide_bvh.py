"""Collapse a binary BVH into 4-wide SoA nodes.

PROTOTYPE for v0.2: traversal.py does NOT use this yet. Fixed child count means one masked
[4,3] slab test per step, which maps well to a Pallas kernel.
child >= 0: wide node index; child < 0 with count>0: leaf; count == 0 and child < 0: empty.
"""
import numpy as np


def collapse_to_wide(nodes, width=4):
    child, count, bmin, bmax = [], [], [], []

    def kids(i):
        return [i + 1, int(nodes["skip"][i + 1])]

    def area(i):
        d = nodes["bmax"][i] - nodes["bmin"][i]
        return d[0] * d[1] + d[1] * d[2] + d[2] * d[0]

    def rec(i):
        out = len(child)
        child.append([-1] * width); count.append([0] * width)
        bmin.append(np.full((width, 3), np.inf, np.float32))
        bmax.append(np.full((width, 3), -np.inf, np.float32))
        slots = [i] if nodes["count"][i] else kids(i)
        while len(slots) < width:
            inner = [s for s in slots if not nodes["count"][s]]
            if not inner:
                break
            s = max(inner, key=area)
            slots.remove(s); slots.extend(kids(s))
        for k, s in enumerate(slots):
            bmin[out][k], bmax[out][k] = nodes["bmin"][s], nodes["bmax"][s]
            if nodes["count"][s]:
                child[out][k], count[out][k] = -int(nodes["first"][s]) - 1, int(nodes["count"][s])
            else:
                child[out][k] = rec(s)
        return out

    rec(0)
    return dict(child=np.array(child, np.int32), count=np.array(count, np.int32),
                bmin=np.array(bmin), bmax=np.array(bmax))
