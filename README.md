# blender_tpu v0.1

Physically based path tracer in Python + JAX for Blender scenes. Standalone pipeline; Cycles is untouched.

**Status:** tested on CPU JAX only. Not yet run on a TPU, and the Blender exporter has only been run
against a fake depsgraph, not real Blender.

## Use

```bash
pip install -e ".[test]"        # on a TPU VM: pip install -e ".[tpu,test]"
pytest
python -m blender_tpu.cli demo out.exr --width 96 --height 96 --spp 16

blender -b file.blend --python scripts/blender_export.py -- scene.npz   # Blender 4.1+
python -m blender_tpu.cli scene.npz out.exr
```
To view a result in Blender: `output.blender_output.to_blender_image(array)`.
Blender's bundled Python only needs NumPy for export.

## How it works
`extract_scene` -> `ScenePack` (instanced, hashed) -> one BLAS per mesh + TLAS -> `SceneMemoryManager`
(resident per device; only dirty groups re-uploaded) -> jitted `lax.scan` bounce loop -> EXR.

Multiple local devices each hold a full copy of the scene and take different pixel chunks.
Check `overflow` and `nonfinite` in the report: both should be 0.
`t_compile` is the first call, so it includes one full render.

## v0.1 limits
- Materials: Lambert + GGX from Principled (base color + base texture, metallic, roughness, IOR,
  emission) and Emission. No transmission, SSS, coat, sheen, alpha, normal maps or HDRI. See `ScenePack.warnings`.
- Lights: point, sun, spot, area (NEE only; area lights are invisible to camera and reflections).
  Emissive meshes and world are BSDF-sampled only, so small emitters are noisy. No MIS yet.
- Motion blur, ortho cameras and motion vectors are not implemented.
- Geometry edits rebuild and re-upload the whole static group.
- `wide_bvh.py` is built and tested but not used by traversal. `neural/` is an interface stub.
- Images will not match Cycles exactly.

## Verification (`tests/`)
JAX BVH hits vs a NumPy brute-force reference (triangle + sphere), white furnace test (near and far
from the origin), analytic point-light value, dirty updates, save/load.

See `docs/PALLAS.md` for kernel migration points.
