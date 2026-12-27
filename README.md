# blender_tpu v0.1

Physically based path tracer in Python + JAX for Blender scenes. Standalone pipeline; Cycles is untouched.

**Status:** tested on CPU JAX only. Not yet run on a TPU, and the Blender exporter has only been run
against a fake depsgraph, not real Blender.

## Run on free Colab TPU
[Open the notebook in Colab](https://colab.research.google.com/github/Daksh159357/blender_tpu/blob/main/notebooks/colab_tpu.ipynb)
and select the v5e-1 TPU runtime. Free-tier availability and limits are set by Google and can change.

This renders final frames outside Blender. It does **not** make Blender's viewport or editing smoother.

The math is written out in [docs/MATH.md](docs/MATH.md).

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

## Speed changes since the first commit
Near-child-first traversal (8 octant link tables), packed node and triangle arrays (fewer gathers),
Z-order pixel chunks and a persistent XLA compile cache. Warm render on one CPU core (64x64, 8 spp,
about 32k triangles): 11.1 s before, 9.6 s after. **TPU speed has not been measured.**
The device-resident buffers are now pre-baked triangles (`tri9`) instead of indexed vertices.

## Wide BVH
`--bvh-width` (default 4). Warm render, one CPU core, 64x64, 4 spp, about 32k triangles:

| Width | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| Seconds | 4.7 | 3.0 | 3.2 | 4.1 |

The best width on TPU may differ. The Colab notebook measures it.

For scale: the separate [TPU-RTX](https://github.com/ZaychikLiu/tpu-rtx) project, with custom Pallas
kernels on TPU v5p, reports multi-bounce path tracing about 100x slower than an H100 on one Blender scene.

## v0.1 limits
- Materials: Lambert + GGX from Principled (base color + base texture, metallic, roughness, IOR,
  emission) and Emission. No transmission, SSS, coat, sheen, alpha, normal maps or HDRI. See `ScenePack.warnings`.
- Lights: point, sun, spot, area (NEE only; area lights are invisible to camera and reflections).
  Emissive meshes and world are BSDF-sampled only, so small emitters are noisy. No MIS yet.
- Motion blur, ortho cameras and motion vectors are not implemented.
- Geometry edits rebuild and re-upload the whole static group.
- `neural/` is an interface stub.
- Images will not match Cycles exactly.

## Verification (`tests/`)
JAX BVH hits vs a NumPy brute-force reference (triangle + sphere), white furnace test (near and far
from the origin), analytic point-light value, dirty updates, save/load.

See `docs/PALLAS.md` for kernel migration points.
