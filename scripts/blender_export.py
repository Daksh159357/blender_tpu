"""blender -b file.blend --python scripts/blender_export.py -- out.npz"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import bpy
from blender_tpu.blender_frontend.extract_scene import extract_scene

out = sys.argv[sys.argv.index("--") + 1]
pack = extract_scene(bpy.context.scene, bpy.context.evaluated_depsgraph_get())
pack.save(out)
print("\n".join(pack.warnings))
