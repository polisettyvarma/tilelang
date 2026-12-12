# TileLang Intel XPU Backend (Experimental)

This guide shows how to install TileLang and run kernels on **Intel Xe2 (BMG)
GPUs** such as the Arc Pro B60. The XPU backend reuses TileLang's shared
frontend and lowers kernels to SYCL, compiled to SPIR-V with the oneAPI DPC++
compiler and, when the architecture is known, to a native GPU binary with
ocloc. GEMMs run on the XMX units (DPAS) and read tiles with 2D block loads.
Kernels launch on PyTorch's XPU stream and take `torch.xpu` tensors.

The backend is experimental. Its design, status and measurements are in the
[XPU backend design](../../docs/compiler_internals/xpu_backend_design.md).

Coding agents can use the
[XPU programming skill](../../.agents/skills/tilelang-xpu/SKILL.md) when
writing, porting, tuning or testing XPU kernels.

## Installation

### Prerequisites

- Linux with an Intel Xe2 (BMG) GPU and the Intel GPU driver, including the
  Level Zero loader and its development headers (`libze-dev` or
  `level-zero-devel`).
- The Intel oneAPI Base Toolkit, for the DPC++ compiler `icpx`. oneAPI 2026.1
  is the version tested.
- `ocloc`, the Intel offline GPU compiler. The one installed with the GPU
  driver (`/usr/bin/ocloc`) is preferred because it matches the driver that
  loads the binaries. Without ocloc, kernels are loaded as SPIR-V and
  compiled by the driver, and the register-file selection described below is
  not available.
- An XPU build of PyTorch. Check that `torch.xpu.is_available()` returns
  `True`:

  ```bash
  python -m pip install torch --index-url https://download.pytorch.org/whl/xpu
  python -c "import torch; print(torch.xpu.is_available(), torch.xpu.get_device_name())"
  ```

- The Python and native build prerequisites described in the
  [installation guide](../../docs/get_started/Installation.md).

Do not source oneAPI's `setvars.sh` in the environment that runs PyTorch. It
puts oneAPI's SYCL runtime on the library path ahead of the one PyTorch
ships, and TileLang's XPU runtime must use PyTorch's. TileLang finds `icpx`
on its own (see [Toolchain discovery](#toolchain-discovery)).

### Docker

`docker/Dockerfile.xpu` builds an image with the GPU driver, oneAPI, a
matching PyTorch XPU build and TileLang:

```bash
docker build -f docker/Dockerfile.xpu -t tilelang_xpu:latest .
docker run -it --device /dev/dri --shm-size=4G tilelang_xpu:latest
```

See [Intel XPU container build](../../docs/get_started/Installation.md#intel-xpu-container-build-bmg)
for the versions it pins.

### Build from Source

From the repository root:

```bash
git submodule update --init --recursive
USE_XPU=ON USE_CUDA=OFF python -m pip install -v .
```

`USE_XPU=ON` builds `libtilelang_xpu_rt.so`, the small library that makes the
SYCL and Level Zero calls, with `icpx`. CMake looks for `icpx` on `PATH`,
under `$ONEAPI_ROOT` and under `/opt/intel/oneapi`. Pass `USE_XPU=<oneAPI
root>` or `-DTILELANG_ICPX=<path to icpx>` (through `CMAKE_ARGS`) to choose
another installation. `USE_CUDA=OFF` means no CUDA toolkit is needed.

For an editable development install:

```bash
python -m pip install -r requirements-dev.txt
USE_XPU=ON USE_CUDA=OFF python -m pip install -e . -v --no-build-isolation
```

To run the XPU tests, install `requirements-test-xpu.txt` and run:

```bash
python -m pip install -r requirements-test-xpu.txt
python -m pytest testing/python/xpu
```

## Quick Start

```python
import torch
import tilelang
import tilelang.language as T


@tilelang.jit(target="xpu")
def matmul(M, N, K, block_M=128, block_N=128, block_K=32, dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def main(A: T.Tensor((M, K), dtype), B: T.Tensor((K, N), dtype), C: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=256) as (bx, by):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
            T.clear(C_local)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
                T.copy(A[by * block_M, k * block_K], A_shared)
                T.copy(B[k * block_K, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_local)
            T.copy(C_local, C[by * block_M, bx * block_N])

    return main


kernel = matmul(4096, 4096, 4096)
a = torch.randn(4096, 4096, device="xpu", dtype=torch.float16)
b = torch.randn(4096, 4096, device="xpu", dtype=torch.float16)
c = torch.empty(4096, 4096, device="xpu", dtype=torch.float16)
kernel(a, b, c)
torch.testing.assert_close(c, a @ b, rtol=1e-2, atol=1e-2)

print(kernel.get_kernel_source())  # the generated SYCL
print(kernel.get_profiler().do_bench(backend="event"), "ms")
```

`target="auto"` also selects XPU when `torch.xpu` reports a device and no
CUDA, HIP or other device is present.

### Targets

The target kind is `xpu`. Its `arch` attribute is the ocloc device name:
`bmg` for Xe2 (BMG) and `cri` for Crescent Island. A bare `xpu` target takes
the architecture, the shared local memory size and the largest work-group
from the current `torch.xpu` device. Other attributes are given in the dict
form. Without an architecture (no device and no `arch`), kernels are compiled
to SPIR-V only.

```python
tilelang.compile(func, target="xpu")  # detect from torch.xpu
tilelang.compile(func, target={"kind": "xpu", "arch": "bmg"})  # explicit
```

### Toolchain discovery

| Tool | Order searched |
| --- | --- |
| `icpx` | `$TILELANG_ICPX`, `PATH`, `$ONEAPI_ROOT/compiler/latest/bin`, `/opt/intel/oneapi/compiler/latest/bin` |
| `ocloc` | `$TILELANG_OCLOC`, `PATH`, `/usr/bin` |

Compiled kernels are cached under `TILELANG_CACHE_DIR` (default
`~/.tilelang/cache`). The cache key includes the `icpx` and `ocloc`
versions, so a toolchain upgrade rebuilds the kernels. Compiling a kernel
takes about a second, most of it in `icpx`.

## Writing XPU Kernels

Most TileLang programs written for CUDA compile unchanged. The differences:

- **Sub-groups are 16 or 32 work-items.** A warp in TileLang terms is a
  sub-group on XPU. Kernels with a `T.gemm` (or another DPAS or 2D block I/O
  operation) use 16-lane sub-groups, which those require. Other kernels whose
  thread count is a multiple of 32 use 32 lanes, so CUDA-written warp code
  (`T.shfl_*` over 32 lanes, `T.warp_reduce_*`, `tid % 32` lane arithmetic)
  runs as written; on BMG memory-bound kernels also run up to 8% faster at 32,
  and `T.cumsum` about 2x. `tl.xpu_auto_sub_group_size=False` keeps such a
  kernel at 16, and the target `{"kind": "xpu", "arch": "bmg",
  "thread_warp_size": 32}` gives every kernel 32 (`T.gemm` then falls back to
  FMA). Warp-level code in a GEMM kernel that assumes 32 lanes needs
  adjusting. Choose `threads` as a multiple of 16.
- **GEMMs.** `T.gemm` uses DPAS for fp16, bf16, int8, uint8, int4 and
  `T.tfloat32` inputs. Other dtypes use FMA, including plain `T.float32`.
  int4 (`T.int4`, int32 accumulator) uses BMG's int4 DPAS, 64 K per
  instruction, twice int8's rate: A·Bᵀ with 128x128x128 tiles runs at 235,
  321 and 365 TOPS at 2048^3, 4096^3 and 8192^3 on a B60 (peak 393).
  Other layouts (int4 B, Aᵀ) read their operand element by element, at
  about 45-60 TOPS; int4 register operands use FMA.
  A GEMM whose dtypes DPAS takes but which cannot use it (a shared-memory
  accumulator, an accumulator of another type, M/N/K not multiples of the
  DPAS tile, a sub-group size of 32, ...) runs on FMA and logs a warning
  saying why, once per GEMM shape and reason. tfloat32
  operands are fp32 tensors: DPAS keeps their top 19 bits, truncating, as
  CUDA's tf32 MMA does with unrounded inputs (about 4x the FMA speed of
  fp32, 45 of 49 TFLOPS peak on BMG). fp8 (`float8_e4m3fn`, `float8_e5m2`)
  GEMMs with an fp32 accumulator run on fp16 DPAS: BMG has no fp8 DPAS, so
  each tile is converted to fp16 after loading, exactly. e5m2 runs at fp16
  speed; e4m3's conversion costs ALU time: about 37 TFLOPS against
  e5m2's 82 with accumulators of at most 32x32 per sub-group (128x128 tiles
  on 256 threads), which take a cheaper conversion, and 22 with larger ones. Both A
  and B take the same fp8 type, as on CUDA. fp4 (`float4_e2m1fn`, packed
  two per byte) GEMMs with an fp32 accumulator are converted the same way,
  exactly: A·Bᵀ runs at 36-45 TFLOPS at 4096^3 (256x128x32 tiles with 256
  threads fastest), bound by the conversion; with a row-major B, whose
  nibbles are gathered from shared memory one by one, at 15-21.
  `T.gemm_blockscaled` takes fp8 or fp4 A and B with an fp32 fragment C,
  with CUDA's row-major scale contract: SFA (rows of A) and SFB (columns of
  C) by scale columns, in shared or global memory, each region starting at
  the scale that holds `k_start`; `uint32` packs four e8m0 exponents (lowest
  byte first), `uint8` and `float8_e8m0fnu` hold one, `float32`, `float16`
  and `bfloat16` the scale itself. Granularities must be multiples of 32
  (mx formats' 32, DeepGEMM's 128) and `k_start` a multiple of their common
  block. BMG has no scaled DPAS: the DPAS run on the fp8 / fp4 path and
  their products are scaled into C per scale block, so it runs at about
  half the dense GEMM's speed (4096^3, 128x128 tiles, 256 threads, scales
  read from global memory: e5m2 47-49 TFLOPS with 32 K per scale and 40
  with 128, e4m3 14, fp4 22-24). Larger tiles run out of registers
  (256x128: 7-16). nvfp4 (fp4 A and B, an e4m3 scale per 16 K:
  `sf_*_granularity_k=16`, `k_start` a multiple of 16) takes `uint32`
  words of four ue4m3 bytes or `uint8` bytes, as CUDA does (bit 7 ignored,
  0x7F NaN), or `float8_e4m3fn`, in row-major order or in CUTLASS's
  `sf_layout="blockscaled_chunk_kmajor"` (`uint32`, 128x128 GEMM tiles with
  128x4-word scale tiles, as `examples/gemm_sm120` runs on XPU). Its scales
  multiply the converted fp16 operands before the DPAS, which is exact:
  19 TFLOPS at 4096^3 with 128x128x64 tiles, 21 with 256x128x32 (dense
  fp4: 36 and 45). The per-tensor fp32 scale stays outside the GEMM, as on
  CUDA. A GEMM without `T.use_swizzle`
  whose B is over 16 MB runs as with `T.use_swizzle(4)`, so that
  work-groups running together share B's tiles in L2: 4-15% faster for
  fp16, bf16 and int8, and up to 80% with 128x128 tiles. fp8 GEMMs keep the
  row-major order, since the swizzle helps some fp8 tiles and slows others;
  for large e5m2 GEMMs, 128x128x64 tiles with 256 threads and
  `T.use_swizzle(4)` are fastest (80-85 TFLOPS on a B60, up to 5% over
  the best tile without a swizzle).
  B's row pitch matters too: with N not a multiple of 128 (fp16/bf16), a
  128x128 tile runs at about a third of its speed (M = K = 8064, N = 8000:
  30 TFLOPS against 84 at N = 8064), since the memory system serves B's rows
  more slowly at such pitches and small tiles read B many times. 256x256
  tiles with 512 threads read B half as often and stay at 80-85 TFLOPS
  (oneDNN's speed) on most such shapes. Two remedies for the rest:
  autotune `tl.xpu_prefetch_distance_b` (4096 x 6144 x 6000 with 256x256
  tiles: 46 TFLOPS at the default 1, 81 at 3; 128x128 tiles at N = 8000:
  30 at 1, 51 at 0), or allocate B with padded rows, as a column slice of
  a wider tensor (`torch.empty(K, N + 64)[:, :N]`), declared as
  `T.StridedTensor((K, N), (ldb, 1), dtype)` with `ldb` a constant or
  `T.dynamic("ldb")`: N = 6144 with rows of 6208 elements runs at 85
  (fp16 and bf16). Block loads take any row stride that is a multiple of
  16 bytes, with a contiguous last dimension.
  `tl.xpu_default_swizzle=False` turns the default off. By
  default, a `T.copy` from global to shared memory that only
  feeds a `T.gemm` is removed and the GEMM reads the global tile with 2D
  block loads and prefetches (`tl.xpu_gemm_global_operands`). Tensors of
  symbolic shape (`T.dynamic`) are read the same way: the kernel checks
  their sizes as it starts and uses per-element loads where block loads
  cannot address them (a row under 64 bytes, a pitch not a multiple of
  16 bytes). A
  `T.Pipelined` loop whose copies were all removed runs unpipelined: XPU has
  no asynchronous copies, and the GEMM prefetches its next tiles instead.
- **Shared memory** is the work-group's shared local memory (SLM), 128 KB on
  BMG. `T.alloc_shared` buffers of symbolic size are sized at launch. A
  kernel that needs more fails to compile with a `ValueError` giving the
  total, the overshoot and its shared buffers largest first, with pipeline
  stages in their shapes.
- **Device queries.** The `tilelang.cuda.driver` helpers call the CUDA
  runtime and do not work on XPU. Use
  `tilelang.utils.device.get_max_dynamic_shared_memory()` for the
  shared-memory limit, and `torch.xpu.get_device_properties()` for the rest:
  `name`, `max_compute_units` (EUs), `gpu_subslice_count` (Xe-cores, the
  closest match to SMs), `local_mem_size` and `last_level_cache_size` (L2).
  Two CUDA queries have no XPU counterpart. Registers per block: registers
  belong to each hardware thread (one sub-group), not to the work-group, at
  128 64-byte GRF registers per thread (256 in large-GRF mode, which halves
  the threads per EU), so the register budget limits occupancy rather than
  the work-group size. Persisting L2 cache size: Level Zero and SYCL have no
  way to reserve L2 for a range of memory.
- **Tensor alignment.** A kernel that reads or writes a tensor with vector
  accesses needs its data aligned to the vector width (16 bytes for 8 fp16
  values). A misaligned tensor, such as the view `x[1:]`, is rejected at
  launch with a `ValueError`; pass `x[1:].clone()` instead. CUDA faults in
  the same case.
- **int4 and uint4.** Tensors hold two values per byte, the even element in
  the low nibble, as on CUDA: pass an int8 or uint8 tensor with half the
  columns. Shared buffers are packed the same way. Registers, local arrays
  and `T.alloc_var` hold one value per byte, so int4 arithmetic is 8-bit
  arithmetic; a cast to int4 or uint4 wraps the value to 4 bits. A store of
  one element is atomic on its nibble, so threads may store the two halves
  of a byte at once.
- **fp8 and fp4.** `float8_e4m3fn`, `float8_e5m2`, `float8_e8m0fnu` and
  `float4_e2m1fn` tensors, buffers and casts work, with CUDA's conversions:
  casts to e4m3, e5m2 and e2m1 round to nearest even and saturate at the
  largest finite value (inf included), casts to e8m0 round up to a power of
  two. BMG converts in software; arithmetic goes through float. fp4 is
  packed two per byte like int4: pass a uint8 tensor. `float8_e4m3` behaves
  as `float8_e4m3fn`, as on CUDA. Casts from float64 and 32- / 64-bit
  integers to bfloat16, fp8, fp4 and e8m0 round once, as CUDA's direct
  conversions do. The value goes through a float rounded to odd, not to
  nearest.
- **Stochastic rounding.** `T.cast(x, dtype, round="rs", rbits=r)` from
  float32 to float16, bfloat16, float8_e4m3fn, float8_e5m2 or float4_e2m1fn
  follows the rule of CUDA's `cvt.rs.satfinite`. The random bits are added
  to the mantissa bits the cast drops: 13 for float16 and 16 for bfloat16.
  For fp8 and fp4, 16 bits are added to the 16 highest dropped bits. A carry
  rounds away from zero, and overflow saturates. NaN becomes NaN, except for
  e2m1, where it becomes +6. As on CUDA, lane pairs of a vectorized float16
  / bfloat16 cast take the low and high halves of a shared `rbits` word.
  fp8 and fp4 lanes use the word as one four-lane `cvt.rs` would: lanes 0
  and 1 of each group of four take the e / f bits, and lanes 2 and 3 the
  a / b bits. A scalar cast takes the e / f bits. As on CUDA, `sat=False`
  is rejected. There is no Blackwell GPU here, so bit-exactness against
  CUDA hardware is unverified. It follows the PTX ISA's rbits layout.
- **IEEE arithmetic.** `T.ieee_add`, `T.ieee_fmaf`, `T.ieee_fdiv` and the
  other `T.ieee_*` operations give the correctly rounded result in the
  requested mode, as on CUDA: `rn`, `rz`, `ru` and `rd` for float32 and
  float64, `rn` for float16 and bfloat16, and no float64 `ieee_frsqrt`.
  Subnormal results are kept, although BMG's float32 arithmetic flushes
  them; the rounding is done in software. `T.fma` and `T.fmul` round to
  nearest, and `T.fast_rcp` takes float32 only.
- **float32 division and square root.** `/` and `T.sqrt` on float32 are
  correctly rounded, as on CUDA, including a division by a constant (not
  turned into a multiply by its reciprocal). Floating-point arithmetic is
  not reassociated either, so a kernel rounds as its source is written, as
  nvcc compiles it. `T.rsqrt` is `1 / sqrt(x)` from those two correctly
  rounded operations (within 1.5 ulp), so every kernel computes it the same
  way: IGC's own rsqrt rounded differently depending on the surrounding
  code. That costs nothing in memory-bound kernels but makes a chain of
  dependent rsqrts about 8x slower. With `tl.enable_fast_math` they use the
  hardware's approximations, as `--use_fast_math` does on CUDA: within about
  an ulp, and up to about 15% faster where a kernel divides every element
  (act_quant style; flash attention changes by under 2%).
- **Math on half and bfloat16.** Math functions compute in float32 and round
  once. A float32 or constant second operand (`T.atan2(x, 1.5)`) is used at
  float32 precision, as on CUDA. `T.copysign` and `T.clamp_symmetric` work
  on the bits, keeping NaN payloads and subnormals, and `T.nextafter` steps
  one half or bfloat16 encoding.
- **Random numbers.** `T.rng_init`, `T.rng_rand` and `T.rng_rand_float`
  run curand's Philox4x32-10 generator (the default), so a kernel draws the
  same sequence as on CUDA: integers and uniform floats bit for bit,
  normals to a few ulps. The MRG32k3a and XORWOW generators are not
  available.
- **NaN in max and min.** As on CUDA, `T.max`, `T.min` and the max / min
  reductions ignore NaN, as `fmax` does. A reduction over only NaNs gives
  its identity (-inf for max, +inf for min). `T.reduce_max`, `T.reduce_min`
  and `T.reduce_absmax` take `nan_propagate=True` to make any NaN the result.
  It requires float16 or bfloat16 output.
- **`T.isnan`, `T.isinf` and `T.isfinite`** classify float16, float32 and
  float64 values, subnormals included. They reject bfloat16 and the fp8
  types on every target, CUDA too: TVM's builders accept only IEEE float
  types, and fail as the kernel is written. Widen first,
  `T.isnan(T.cast(x, T.float32))`; the cast is exact and keeps NaN and inf.
- **Warp builtins.** `T.get_lane_idx`, `T.get_warp_idx`,
  `T.get_warp_group_idx`, `T.shuffle_elect`, `T.match_any_sync` and
  `T.match_all_sync` count in sub-groups: the default warp size is the
  sub-group size (16 or 32, see above), as it is 64 on HIP.
  Warp masks have one bit per sub-group lane. `T.named_barrier_arrive` is not
  supported; use `T.sync_threads(barrier_id, thread_count)` on both sides.
  Its thread count must be a constant. The id may be computed at run time,
  such as `tid // group + 1` for one barrier per thread group: the kernel
  reserves a named barrier for each value the id can take (a work-group has
  31) and picks one at the barrier.
  `T.shfl_sync`, `T.shfl_xor`, `T.shfl_down` and `T.shfl_up` take a `width`
  of 32 by default. A shuffle with a width above the sub-group size that can
  read another sub-group's lanes (any `shfl_sync`, `shfl_down` or `shfl_up`
  with a nonzero delta, a `shfl_xor` mask of 16 or more) raises a
  `ValueError` (only possible at 16 lanes, so in GEMM kernels or with
  `tl.xpu_auto_sub_group_size=False`): pass `width=16`.
- **Empty launches.** A kernel launched with a grid dimension of 0, for
  example from an empty input, raises a `ValueError`, as on CUDA. Skip the
  call for empty inputs.
- **`T.device_assert`** and `assert` in a kernel print the message and the
  failing work-item's ids, and the SYCL runtime then aborts the process.
  CUDA raises the error at the next synchronization instead.
- **`T.print`** uses the SYCL device printf. The output appears when the
  queue is synchronized, for example by
  `torch.xpu.current_stream().synchronize()`.
- **Tensor memory.** `T.alloc_tmem` buffers become fragments: a kernel that
  accumulates `T.gemm` into tensor memory and moves it with `T.copy` runs as
  if written with `T.alloc_fragment`.
- **Host-mapped buffers.** A parameter marked with
  `T.annotate_host_mapped_buffers` takes a pinned CPU tensor
  (`torch.empty(..., pin_memory=True)`), which the kernel reads and writes in
  place over PCIe, as on CUDA. On XPU that memory is USM host memory of
  PyTorch's context, which every GPU addresses as the host does, so the
  pointer is passed unchanged. Pageable CPU memory and device tensors raise
  a `ValueError`. The kernel runs on PyTorch's current XPU device and queue,
  also when all its tensors are host-mapped, and XPU graphs capture it.
- **Programmatic dependent launch.** `T.pdl_trigger` and `T.pdl_sync` emit
  nothing: kernels on an XPU queue run one after another, so the wait always
  holds.
- **Hand-written `cp.async`.** `T.ptx_cp_async` copies in place (BMG has no
  asynchronous global-to-SLM copy), zero-filling the destination when its
  predicate is false; `T.ptx_commit_group` and `T.ptx_wait_group` emit
  nothing. As on CUDA, threads that read another thread's copies still need a
  barrier.
- **Grid synchronization.** `T.sync_grid()` is a barrier over the SYCL root
  group, the whole grid, with device-scope memory ordering. The kernel is
  launched with `use_root_sync`, the counterpart of CUDA's cooperative
  launch: all its work-groups must be resident at once, and a larger grid
  raises an error naming the device's limit (on a B60, 160 work-groups of
  128 or 256 threads) rather than hanging. Such a kernel cannot be captured
  in an XPU graph (`torch.xpu.graph`). Level Zero graphs do not support
  root-sync launches, so capturing one raises an error at the launch.
- **CUDA device code.** Helper source brought in with `T.import_source`,
  and CUDA intrinsics called by name with `T.call_extern`, may use CUDA's
  spellings: `__device__`, `__forceinline__`, `warpSize`, C math (`fmaxf`,
  ...), `min` / `max`, the integer intrinsics (`__umulhi`, `__umul64hi`,
  `__mulhi`, `__popc`, `__clz`, `__brev`, `__byte_perm`, ...), the bit casts
  (`__float_as_int`, ...), the fast math intrinsics (`__fdividef`, `__expf`,
  `__logf`, `__sinf`, ..., the hardware approximations) and the warp
  functions (`__shfl_sync`, `__shfl_xor_sync`, `__shfl_down_sync`,
  `__shfl_up_sync`, `__any_sync`, `__all_sync`, `__syncwarp`; the mask is
  ignored). The warp functions need a 32-lane sub-group, which kernels
  without GEMMs get by default, and fail to compile at 16 lanes. Inline PTX
  (`asm`) cannot be compiled for XPU: write it in C++ or TileLang.
- **Not supported:** Hopper and Blackwell features (TMA, TCGEN05,
  `gemm_sp`; `T.wgmma_gemm` runs as a `T.gemm`), mbarriers
  (`T.alloc_barrier`, `T.alloc_cluster_barrier`; use `T.sync_threads`),
  `T.CUDASourceCodeKernel` (its CUDA source cannot be
  compiled for XPU), and the `cupti` and `cudagraph` profiler backends. Use
  `backend="event"` or `backend="wall"` with `do_bench`. nvcc-only compile
  flags passed in `compile_flags` are dropped with a warning.

### Pass configurations

Set these through `pass_configs` in `tilelang.jit` or `tilelang.compile`.
Their docstrings in `tilelang/transform/pass_config.py` give the details and
the measurements behind the defaults.

| Key | Default | Effect |
| --- | --- | --- |
| `tl.xpu_gemm_global_operands` | `True` | GEMMs read global tiles directly instead of through shared memory, where that is exact. |
| `tl.xpu_prefetch_distance` | `1` | K tiles ahead that a GEMM prefetches its global operands; `0` turns prefetching off. |
| `tl.xpu_prefetch_distance_a`, `tl.xpu_prefetch_distance_b` | unset | The same for A or B alone, overriding `tl.xpu_prefetch_distance` for that operand; worth autotuning for B when N is not a multiple of 128. |
| `tl.xpu_dpas_software_pipeline` | unset | Overlap each GEMM's loads with the previous K step's DPAS. Unset chooses by the loop's L1 footprint, and leaves fp8 GEMMs unpipelined. |
| `tl.xpu_grf_mode` | `"auto"` | Registers per hardware thread: `"auto"`, `"128"` or `"256"`. `"auto"` rebuilds with 256 when a build spills and the work-group has at most 512 work-items. |
| `tl.xpu_longest_work_groups_first` | `True` | Launch the work-groups with the most loop iterations first, as in causal attention. |
| `xpu.kernels_output_dir` | unset | Keep each kernel's generated SYCL source and SPIR-V in this directory, for debuggers and inspection. |

`tl.xpu_grf_mode` and the tile sizes are worth autotuning: neither register
file size is best for every attention tile.

### Debug builds

`-g` and `-O0` in `compile_flags` (or `tl.device_compile_flags`) are passed to
icpx and, as `-g` and `-cl-opt-disable`, to IGC, which otherwise drops the
debug information when it builds the SPIR-V. Without these flags the build is
unchanged. With `tl.emit_line_directives` the line table points at the Python
source, and `xpu.kernels_output_dir` keeps the SYCL source the rest of it
refers to:

```python
kernel = tilelang.compile(
    func,
    target="xpu",
    compile_flags=["-g", "-O0"],
    pass_configs={"tl.emit_line_directives": True, "xpu.kernels_output_dir": "generated"},
)
```

The flags and pass configurations are part of the kernel cache key, so a debug
build never reuses an optimized kernel. Running under `gdb-oneapi` also needs
GPU debugging enabled in the driver (`prelim_enable_eudebug` for `xe`) and
`ZET_ENABLE_PROGRAM_DEBUGGING=1`; `-O0` kernels are much slower.

## Examples

The kernels of these examples compile unchanged for XPU and are tested in
fp16 and bf16:

- `examples/gemm/example_gemm.py`
- `examples/flash_attention`: `example_mha_fwd_bhsd`, `example_mha_fwd_bshd`,
  `example_gqa_fwd_bshd`, `example_mha_fwd_varlen`, `example_gqa_fwd_varlen`,
  `example_mha_bwd_bhsd`, `example_mha_bwd_bshd` and `example_gqa_bwd`.

Their drivers allocate CUDA tensors, so to run them on XPU, create the inputs
with `device="xpu"`. The design document has the measured performance of
each against PyTorch.
