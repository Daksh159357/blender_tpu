"""Binned-free sweep-SAH binary BVH in depth-first order with skip links (stackless traversal).

Node i: internal -> left child is i+1. On miss or after a leaf -> skip[i] (-1 = done).
"""
import numpy as np


def _area(lo, hi):
    d = np.maximum(hi - lo, 0)
    return d[..., 0] * d[..., 1] + d[..., 1] * d[..., 2] + d[..., 2] * d[..., 0]


def build_bvh(lo, hi, leaf_size=4):
    """lo/hi: [N,3] primitive bounds -> (nodes dict, primitive order)."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    cent = 0.5 * (lo + hi)
    bmin, bmax, skip, first, count, order = [], [], [], [], [], []

    def split(ids):
        best = None
        for ax in range(3):
            s = ids[np.argsort(cent[ids, ax], kind="stable")]
            la = _area(np.minimum.accumulate(lo[s]), np.maximum.accumulate(hi[s]))
            ra = _area(np.minimum.accumulate(lo[s][::-1]), np.maximum.accumulate(hi[s][::-1]))[::-1]
            n = np.arange(1, len(s))
            cost = la[:-1] * n + ra[1:] * (len(s) - n)
            k = int(np.argmin(cost))
            if best is None or cost[k] < best[0]:
                best = (cost[k], s[:k + 1], s[k + 1:])
        _, a, b = best
        if min(len(a), len(b)) < max(1, len(ids) // 16):   # bound depth on degenerate input
            m = len(ids) // 2
            s = ids[np.argsort(cent[ids, np.argmax(np.ptp(cent[ids], axis=0))], kind="stable")]
            a, b = s[:m], s[m:]
        return a, b

    def rec(ids):
        i = len(skip)
        l, h = lo[ids].min(0), hi[ids].max(0)
        pad = 1e-6 * np.maximum(np.abs(l), np.abs(h)) + 1e-12   # conservative f32 rounding
        bmin.append(l - pad); bmax.append(h + pad)
        skip.append(-1); first.append(0); count.append(0)
        if len(ids) <= leaf_size:
            first[i], count[i] = len(order), len(ids)
            order.extend(ids.tolist())
        else:
            for part in split(ids):
                rec(part)
        skip[i] = len(skip)

    rec(np.arange(len(lo)))
    skip = np.array(skip, np.int32)
    skip[skip == len(skip)] = -1
    nodes = dict(bmin=np.array(bmin, np.float32), bmax=np.array(bmax, np.float32), skip=skip,
                 first=np.array(first, np.int32), count=np.array(count, np.int32))
    nodes["links"] = octant_links(nodes)
    return nodes, np.array(order, np.int32)


def octant_links(nodes):
    """[N,8,2] (next on box hit, next on miss/leaf) per ray-sign octant, near child first.

    Octant bit a is set when the ray direction is negative on axis a.
    """
    n = len(nodes["skip"])
    out = np.full((n, 8, 2), -1, np.int32)
    centre = nodes["bmin"] + nodes["bmax"]
    for octant in range(8):
        stack = [(0, -1)]
        while stack:
            i, after = stack.pop()
            if nodes["count"][i]:
                out[i, octant] = after, after
                continue
            a = i + 1
            b = int(nodes["skip"][a])
            axis = int(np.argmax(np.abs(centre[a] - centre[b])))
            if (centre[a, axis] > centre[b, axis]) != bool(octant >> axis & 1):
                a, b = b, a
            out[i, octant] = a, after
            stack += [(a, b), (b, after)]
    return out
