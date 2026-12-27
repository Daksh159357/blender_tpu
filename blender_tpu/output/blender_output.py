"""Load a rendered array into bpy.data.images (only importable inside Blender)."""
import numpy as np


def to_blender_image(image, name="blender_tpu_result"):
    import bpy
    h, w, c = image.shape
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :c] = image
    img = bpy.data.images.get(name)
    if img and (tuple(img.size) != (w, h) or not img.is_float):
        bpy.data.images.remove(img)
        img = None
    img = img or bpy.data.images.new(name, w, h, alpha=True, float_buffer=True)
    img.pixels.foreach_set(np.ascontiguousarray(rgba[::-1]).ravel())   # Blender is bottom-up
    img.update()
    img.pack()
    return img
