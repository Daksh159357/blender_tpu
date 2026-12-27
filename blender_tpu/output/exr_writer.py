"""Dependency-free uncompressed FP32 scanline OpenEXR writer."""
import struct
import numpy as np


def write_exr(path, image):
    """image [H,W,3|4] float, row 0 = top."""
    img = np.asarray(image, np.float32)
    h, w, c = img.shape
    names = "RGBA"[:c]
    order = sorted(range(c), key=lambda i: names[i])       # EXR wants alphabetical channels
    def attr(n, t, data):
        return n.encode() + b"\0" + t.encode() + b"\0" + struct.pack("<i", len(data)) + data
    chlist = b"".join(names[i].encode() + b"\0" + struct.pack("<iiii", 2, 0, 1, 1) for i in order) + b"\0"
    box = struct.pack("<iiii", 0, 0, w - 1, h - 1)
    header = (struct.pack("<ii", 20000630, 2) + attr("channels", "chlist", chlist)
              + attr("compression", "compression", b"\0") + attr("dataWindow", "box2i", box)
              + attr("displayWindow", "box2i", box) + attr("lineOrder", "lineOrder", b"\0")
              + attr("pixelAspectRatio", "float", struct.pack("<f", 1))
              + attr("screenWindowCenter", "v2f", struct.pack("<ff", 0, 0))
              + attr("screenWindowWidth", "float", struct.pack("<f", 1)) + b"\0")
    size = w * c * 4
    base = len(header) + 8 * h
    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack(f"<{h}Q", *[base + y * (8 + size) for y in range(h)]))
        for y in range(h):
            f.write(struct.pack("<ii", y, size))
            f.write(img[y][:, order].T.astype("<f4").tobytes())
