"""Shelf-pack textures into one linear-light RGBA32F atlas. Rows are bottom-up (Blender UV origin)."""
import numpy as np


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def pack_atlas(textures, max_width=4096):
    """textures: [(rgba[H,W,4], 'sRGB'|'Non-Color'|'Linear')] -> (atlas, table[K,4]=x,y,w,h)."""
    if not textures:
        return np.ones((1, 1, 4), np.float32), np.array([[0, 0, 1, 1]], np.int32)
    width = max(max_width, max(t.shape[1] for t, _ in textures))
    table = np.zeros((len(textures), 4), np.int32)
    x = y = shelf = used = 0
    for i in sorted(range(len(textures)), key=lambda i: -textures[i][0].shape[0]):
        h, w = textures[i][0].shape[:2]
        if x + w > width:
            x, y, shelf = 0, y + shelf, 0
        table[i] = x, y, w, h
        x, shelf, used = x + w, max(shelf, h), max(used, x + w)
    atlas = np.zeros((y + shelf, used, 4), np.float32)
    for (img, space), (x, y, w, h) in zip(textures, table):
        data = np.array(img, np.float32)
        if space == "sRGB":
            data[..., :3] = srgb_to_linear(data[..., :3])
        elif space not in ("Non-Color", "Linear"):
            raise ValueError(f"unsupported color space {space!r}")
        atlas[y:y + h, x:x + w] = data   # no gutters needed: sampling wraps inside the tile
    return atlas, table
