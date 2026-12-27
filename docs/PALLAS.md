# Pallas migration points

None of this is measured on TPU yet. Profile first (XProf / `jax.profiler`); these are predictions.

Order of expected pain:

1. **`traversal.trace` (first and worst).** Under vmap the `while_loop` runs until the slowest ray finishes,
   so finished rays still pay for every step. Each step does data-dependent gathers from HBM
   (node, then 4 triangles), which XLA cannot fuse or prefetch.
   - First try in XLA: compact/sort live rays between bounces, and sort by direction octant.
   - Pallas: a packet-traversal kernel with the top BVH levels held in VMEM, using the
     wide SoA nodes from `wide_bvh.py`. A custom kernel does not remove the random-access problem; packets and locality do.
2. **Leaf Moller-Trumbore.** Regular [rays x LEAF_SIZE] FP32 arithmetic. The easiest, self-contained first
   kernel once triangles are pre-gathered. Benefit is limited if gathers dominate.
3. **Shadow rays.** A second full traversal per bounce. A separate any-hit kernel with a smaller state
   (no u, v, tri) and a queue holding only rays that need it.
4. **Texture fetch.** 4 random atlas reads per ray. Consider a tiled (swizzled) atlas before a kernel.
5. **VMEM pressure.** Likely with large `chunk` values: the bounce carry plus AOVs scale with rays.
   Lower `RenderSettings.chunk` first; in kernels, block rays into tiles that fit VMEM.
   `jnp.cross`/`@` on 3-vectors also want SoA layout ([3, R]) inside kernels.

Expectation: incoherent BVH traversal is a poor match for TPUs. The hardware favours large dense
matrix work, and FP32 ray math does not use the BF16 matrix units. Compare against Cycles on a GPU
before investing heavily.
