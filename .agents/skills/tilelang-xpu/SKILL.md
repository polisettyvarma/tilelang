---
name: tilelang-xpu
description: >
  Write, port, tune, test, and debug TileLang kernels for Intel XPU GPUs (Xe2
  BMG such as the Arc Pro B60; CRI as a second architecture). Covers the
  SYCL / SPIR-V toolchain and environment, how CUDA-style kernels map onto
  16- and 32-lane sub-groups, when T.gemm uses DPAS and 2D block I/O, data types
  (fp8, fp4, int4, tf32), synchronization, unsupported features, performance
  tuning and benchmarking, and how to make tests run on XPU without changing
  CUDA or ROCm gating.
---

# TileLang on Intel XPU

The XPU backend uses TileLang's common language (`tilelang.language as T`);
there is no separate dialect. Kernels lower to SYCL, compile to SPIR-V with
the oneAPI DPC++ compiler (`icpx`), and, when the architecture is known, to
a native binary (zebin) with `ocloc`. GEMMs run on the XMX units (DPAS) and
read tiles with 2D block loads. Kernels launch on PyTorch's XPU stream and
take `torch.xpu` tensors. Only the `bmg` (Xe2) and `cri` architectures are
in scope.

Read before changing behavior or making claims about it:

1. [`tilelang/xpu/README.md`](../../../tilelang/xpu/README.md): installation,
   targets, every user-visible difference from CUDA, pass configurations.
2. [`docs/compiler_internals/xpu_backend_design.md`](../../../docs/compiler_internals/xpu_backend_design.md):
   design, pass pipeline, codegen, runtime, and the measurements behind each
   default. Search it for the feature at hand instead of reading it whole.

Task-specific references:

- [Tuning and benchmarking](references/tuning.md): tile starting points,
  register file, prefetch and swizzle knobs, attention, fp8, how to time.
- [Testing](references/testing.md): where XPU tests live, gating patterns
  that leave CUDA / ROCm CI unchanged, source checks, no-GPU checks, exact
  references.

For build commands see [tilelang-build](../tilelang-build/SKILL.md); for
backend architecture questions see
[tilelang-backend](../tilelang-backend/SKILL.md).

---

## 1. Environment

- `docker/Dockerfile.xpu` gives a ready environment (GPU driver, oneAPI,
  matching PyTorch XPU, TileLang); its oneAPI and PyTorch versions must change
  together.
- Build with `USE_XPU=ON USE_CUDA=OFF` (see the README). `USE_XPU=ON` only
  adds `libtilelang_xpu_rt.so`, the SYCL / Level Zero runtime shim built
  with `icpx`; the XPU codegen, ops and passes are always compiled into
  `libtilelang`, so source-only XPU tests run in every build.
- **Never source oneAPI's `setvars.sh` in a process that imports torch.**
  It puts oneAPI's SYCL runtime ahead of the one PyTorch ships, and the XPU
  runtime must use PyTorch's. TileLang finds `icpx` (`$TILELANG_ICPX`,
  `PATH`, `$ONEAPI_ROOT`, `/opt/intel/oneapi`) and `ocloc`
  (`$TILELANG_OCLOC`, `PATH`, `/usr/bin`) itself. Standalone `icpx` probes
  belong in a separate shell.
- Do not call `tvm_ffi.use_torch_stream()` in XPU code; the XPU execution
  backend takes PyTorch's current queue itself.
- Targets: `"xpu"` (architecture, SLM size and largest work-group from the
  current `torch.xpu` device), or `{"kind": "xpu", "arch": "bmg"}`. Without
  an architecture, kernels stay SPIR-V and the driver JIT-compiles them.
  `target="auto"` picks XPU when torch reports an XPU and no CUDA / HIP.
- Kernel cache: `TILELANG_CACHE_DIR`. The key covers the native libraries
  and the `icpx` / `ocloc` versions, **not** Python lowering code or
  `src/tl_templates/xpu` headers. After editing either, use
  `TILELANG_DISABLE_CACHE=1` or a fresh `TILELANG_CACHE_DIR`, or results
  come from stale kernels.

## 2. Mental model: CUDA vs XPU

| Concept | CUDA | XPU (BMG) |
|---|---|---|
| Warp | 32 threads | Sub-group of **16** work-items in kernels with `T.gemm` (DPAS and block I/O need 16), **32** in other kernels whose thread count is a multiple of 32 (`tl.xpu_auto_sub_group_size`) |
| Block / grid | `threadIdx` / `blockIdx` x, y, z | Work-item / work-group; CUDA x, y, z map to SYCL dimensions 2, 1, 0 |
| Shared memory | per block | Shared local memory (SLM), 128 KB per work-group |
| Registers | per thread, counted per block | 128 GRF of 64 bytes per hardware thread (one sub-group), 256 in large-GRF mode at half the occupancy |
| Tensor cores | `mma.sync`, wgmma, tcgen05 | DPAS through `T.gemm` (fp16, bf16, int8, uint8, int4, tf32; fp8 / fp4 converted to fp16) |
| Async copies, TMA, mbarrier | yes | No: the GEMM prefetches its next tiles; `T.Pipelined` with no copies left runs unpipelined |
| `__syncthreads` / named barriers | yes | Work-group barrier; partial barriers become Xe2 named barriers |
| Cooperative launch | `cudaLaunchCooperativeKernel` | `use_root_sync` launch for `T.sync_grid` |
| Graphs | CUDA graphs | `torch.xpu.graph` (SYCL graphs) |
| Profiling | cupti, cudagraph, event | `do_bench(backend="event" / "xpugraph" / "wall")` |

## 3. Porting a CUDA-style kernel

Most kernels compile unchanged. Check, in order:

1. **Threads.** A multiple of 16. Kernels without `T.gemm` and with a
   multiple of 32 threads get 32-lane sub-groups, so CUDA warp code (`T.shfl_*`
   widths, `T.warp_reduce_*`, `tid % 32` lane math, warp masks) runs as
   written. In a GEMM kernel (16 lanes) such code needs 16-lane logic; a
   shuffle wider than the sub-group that can read another sub-group's lanes
   raises a `ValueError`, but hand-written `tid // 32` warp math silently
   splits each "warp" over two sub-groups.
2. **GEMM eligibility.** `T.gemm` uses DPAS only when every condition
   holds: DPAS dtypes, a fragment accumulator of the matching type, M / N / K
   multiples of the DPAS tile, at least one DPAS tile per sub-group (more
   sub-groups than tiles replicate tiles), sub-group size 16. Otherwise it
   runs on FMA and **logs a warning with the reason** once per shape. Read
   that warning before tuning anything else.
3. **CUDA-only features** (README, "Not supported"): TMA, tcgen05 / TMEM
   MMA, wgmma (`T.wgmma_gemm` runs as `T.gemm`), `gemm_sp`, mbarriers
   (`T.alloc_barrier`; use `T.sync_threads`), `T.CUDASourceCodeKernel`,
   `cupti` / `cudagraph` profiling, nvcc-only `compile_flags` (dropped with
   a warning). `T.alloc_tmem` becomes a fragment; `T.pdl_*` emit nothing.
   CUDA helper source (`T.import_source`) and CUDA intrinsics called by name
   compile through `tl_templates/xpu/cuda_compat.h` (`__device__`,
   `__shfl_*_sync` at 32 lanes, `__byte_perm`, `__umul64hi`, `__fdividef`,
   ...); inline PTX `asm` does not and must be rewritten.
4. **Host side.** Inputs must be `torch.xpu` tensors (examples use
   `tilelang.utils.device.get_current_device()`). `tilelang.cuda.driver`
   queries call the CUDA runtime: use
   `tilelang.utils.device.get_max_dynamic_shared_memory()` and
   `torch.xpu.get_device_properties()`.
5. **Alignment.** A misaligned view used with vector accesses (`x[1:]`) is
   rejected at launch with a `ValueError`; pass a contiguous copy. A grid
   dimension of 0 raises too: skip empty inputs.

## 4. GEMMs

- DPAS dtypes: fp16 / bf16 (fp32 accumulator), int8 / uint8 (int32), int4
  (`T.int4`, int32, 64 K per instruction), `T.tfloat32` (fp32 tensors, top 19
  bits). Plain `T.float32` and float64 run on FMA.
- fp8 (`float8_e4m3fn`, `float8_e5m2`) and fp4 (`float4_e2m1fn`) with an
  fp32 accumulator run on fp16 DPAS after an exact per-tile conversion
  (BMG has no fp8 DPAS). e5m2 runs near fp16 speed; e4m3 and fp4 are bound
  by the conversion (e4m3 is cheapest with at most 32x32 accumulator per
  sub-group). A and B share the fp8 type, as on CUDA (mixed A/B
  dtypes are rejected on every target except tcgen05's f8f6f4).
- `T.gemm_blockscaled` (mx formats, DeepGEMM-style 128-K scales, nvfp4)
  follows CUDA's scale contract; BMG has no scaled DPAS, so products are
  scaled per scale block.
- By default (`tl.xpu_gemm_global_operands`) a global-to-shared `T.copy`
  that only feeds a `T.gemm` is removed: the GEMM reads global tiles with
  2D block loads and prefetches. Symbolic shapes keep block loads with a
  runtime check and a per-element fallback.
- Block loads need a contiguous last dimension and a row pitch that is a
  multiple of 16 bytes (rows of at least 64 bytes). `T.StridedTensor` with a
  padded leading dimension keeps them for awkward N.
- A GEMM without `T.use_swizzle` whose B is over 16 MB gets a 4-wide row
  swizzle automatically (not fp8); `tl.xpu_default_swizzle=False` turns it
  off.

## 5. Data types

- **int4 / uint4 and fp4:** tensors and shared buffers are packed two per
  byte (even element in the low nibble); pass uint8 / int8 tensors with
  half the columns. Registers hold one value per byte. A single-element
  store is atomic on its nibble, so two threads may write the halves of one
  byte; vector stores need a base that is a multiple of the lane count, and
  other cases fall back to per-element stores.
- **fp8 / fp4 / e8m0:** CUDA's conversions (round to nearest even,
  saturate; e8m0 rounds up to a power of two), done in software. Casts from
  float64 and 32- / 64-bit integers round once (through a round-to-odd
  float). `round="rs"` stochastic rounding from float32 to fp16, bf16, e4m3,
  e5m2 and e2m1 follows `cvt.rs.satfinite`.
- **Math, NaN, RNG:** fp32 `/` and `T.sqrt` are correctly rounded unless
  `tl.enable_fast_math` is set (as on CUDA; icpx `-fno-reciprocal-math` keeps
  `x / C` a division and `-fno-associative-math` keeps the source's order of
  operations; `T.rsqrt` is then `1 / sqrt(x)` so every kernel rounds it alike
  (`TL_XPU_EXACT_RSQRT`, common.h), and the ocloc option
  `-cl-fp32-correctly-rounded-divide-sqrt` is carried by SPIR-V modules for the
  driver's build); half / bf16 math computes in float32 and rounds once;
  `T.max` / `T.min` ignore NaN as `fmax` does (`nan_propagate=True` on
  reductions); `T.ieee_*` give correctly rounded results in software;
  `T.rng_*` reproduce curand's Philox4x32-10 sequences.
- `T.isnan` / `T.isinf` / `T.isfinite` reject bf16 and fp8 on every target;
  widen to float32 first.

## 6. Synchronization

- `T.sync_threads()` is a work-group barrier. A partial barrier
  (`T.sync_threads(barrier_id, thread_count)`) becomes an Xe2 named
  barrier, reserved at kernel entry. The thread count must be a constant;
  an id computed at run time (`tid // group + 1`) takes one barrier per
  value its bounds allow (31 at most). `T.named_barrier_arrive` is not
  supported.
- `T.sync_grid()` needs every work-group resident (`use_root_sync`
  launch). Too large a grid raises an error naming the device's limit
  instead of hanging. Such kernels cannot be captured in an XPU graph
  (Level Zero rejects root-sync launches in graphs); the launch raises.
- `T.alloc_global` workspaces cannot be captured in an XPU graph either:
  pass a torch-allocated buffer.

## 7. Debugging

- `kernel.get_kernel_source()` gives the SYCL source; the helpers it calls
  are in `src/tl_templates/xpu/` (`common.h`, `dpas.h`, `block_io.h`,
  `fp8.h`, `reduce.h`, `atomic.h`, `random.h`, ...).
- FMA-fallback warnings explain lost DPAS; spills trigger an automatic
  256-GRF rebuild (`tl.xpu_grf_mode="auto"`), visible as slower compiles.
- `T.print` output appears when the queue synchronizes
  (`torch.xpu.current_stream().synchronize()`). `T.device_assert` prints the
  failing work-item's ids and the SYCL runtime aborts the process.
- A wrong result that changes with a cache wipe is a stale kernel (section
  1), not a compiler bug.
- For a suspected compiler or driver defect, keep the smallest failing
  kernel, its SYCL source, and the target dict. Compiler-side (IGC)
  workarounds already in place are documented in the design doc; search it
  before adding another.

## 8. Code map

| Area | Location |
|---|---|
| Target, backend manifest, pipeline | `tilelang/xpu/target.py`, `backend.py`, `pipeline.py`, `src/xpu/target.cc` |
| Tile-op lowering (GEMM, copy, reduce, atomics, scan) | `src/xpu/op/`, `tilelang/xpu/op/gemm/`, `tilelang/xpu/intrinsics/dpas_macro_generator.py` |
| XPU passes | `src/xpu/transform/` (global operands, direct reads/outputs, alignment unswitch, ...) |
| SYCL codegen | `src/xpu/codegen/codegen_xpu.cc`, `intrin_rule_xpu.cc`, `rt_mod_xpu.cc` |
| Runtime and launch | `src/xpu/runtime/`, `tilelang/xpu/execution_backend.py`, `tilelang/contrib/ocloc.py` |
| Device headers | `src/tl_templates/xpu/` |
| Tests | `testing/python/xpu/test_tilelang_xpu.py`, plus XPU variants in the shared suite |

Keep CUDA and ROCm behavior unchanged when touching shared code: XPU
branches go behind target checks (`TargetIsXPU`, `is_xpu`), and shared tests
gain XPU coverage without losing their CUDA gates (see
[Testing](references/testing.md)).
