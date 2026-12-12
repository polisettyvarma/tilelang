# Tuning and benchmarking on XPU

Measurements and the reasoning behind each default are in
`docs/compiler_internals/xpu_backend_design.md` (sections 9.2-9.4 and 13.4).
The numbers below are starting points on a BMG B60, not guarantees.

## Starting configurations

| Kernel | Tile (M x N x K) | Threads | Notes |
|---|---|---|---|
| GEMM, large fp16 / bf16 | 256 x 256 x 32 | 512 | Least sensitive to B's row pitch |
| GEMM, medium | 128 x 128 x 32 or x 64 | 256 | Pair with `T.use_swizzle(4)` from 4096 up; best at 2048 |
| GEMM, fp8 e5m2 (large) | 128 x 128 x 64 | 256 | With `T.use_swizzle(4)`; deeper BK is slower |
| GEMM, fp4 A x B^T | 256 x 128 x 32 | 256 | Conversion-bound |
| GEMM, int4 A x B^T | 128 x 128 x 128 | 256 | int4 DPAS, 64 K per instruction |
| Flash attention fwd, D = 128 | block_M 128, block_N 64 | 256 | 8 rows per sub-group (`FullRow`) |

Work-groups of 128 to 256 threads with 8 to 16 sub-groups are the usual
range; make sure the grid has enough work-groups to fill the Xe-cores
(`torch.xpu.get_device_properties().gpu_subslice_count`) at small sizes.

## Knobs worth autotuning

- **Tile sizes and threads** first; then the pass configurations below.
- `tl.xpu_grf_mode` (`"auto"`, `"128"`, `"256"`): 256 registers remove
  spills but halve occupancy. `"auto"` rebuilds with 256 when the 128 build
  spills. Neither is best for every attention tile.
- `tl.xpu_prefetch_distance`, `tl.xpu_prefetch_distance_a` / `_b`: how far
  ahead the GEMM prefetches its global operands. When N is not a multiple of
  128 (fp16 / bf16), B's row pitch slows the memory system; tuning `_b` (0
  to 3) or padding B's rows (`T.StridedTensor`) recovers most of it.
- `tl.xpu_dpas_software_pipeline`: overlap loads with the previous K step's
  DPAS; unset chooses by the loop's L1 footprint.
- `T.use_swizzle(panel)`: the automatic swizzle covers large non-fp8 B; for
  fp8, choose per tile.
- `tl.xpu_longest_work_groups_first`: on by default, launches the
  work-groups with the most loop iterations first (causal attention).

## Rules of thumb

- Keep GEMM operands in global memory (the default): block loads plus
  prefetch beat staging through SLM.
- Accumulator fragments dominate register use: 128 x 128 fp32 over 8
  sub-groups fills the 128-register file; more sub-groups or the 256 file
  make room.
- Row statistics in attention (`[block_M]` fragments) cost one register per
  row per array in every lane; 8 rows per sub-group is the usual sweet spot.
- e4m3 GEMMs are bound by the fp8 to fp16 conversion; e5m2 is not. Keep
  the accumulator at 32x32 per sub-group or less (e.g. 128x128 tiles on 256
  threads): those take a cheaper conversion (about 37 TFLOPS against 22 at
  64x32), and leave fp8 GEMMs unpipelined.
- For a dynamic-shape GEMM, the runtime block-load check keeps static-shape
  speed when shapes are block-load friendly; odd pitches fall back to
  per-element reads on the edges only.

## Benchmarking

- Time with `kernel.get_profiler().do_bench(backend="event")` or
  `backend="xpugraph"` (graph replay hides launch overhead); `"cupti"` and
  `"cudagraph"` are CUDA-only.
- BMG lowers its clock quickly when idle. Keep the GPU busy right before
  each timed kernel (warm up the same kernel, then time), take the median of
  several rounds, and run the baseline (torch, oneDNN, Triton) warmed in the
  same process and run.
- Benchmark bf16 alongside fp16: their DPAS paths differ in places.
- On a shared machine, check the GPU is idle before timing (no other
  process holding its render node), and pin the device with
  `ZE_AFFINITY_MASK`.
- When comparing patched generated source, disable the kernel cache or use a
  fresh cache directory, and add a canary change to prove the patched kernel
  is the one running.
