# Testing on XPU

## Where tests live

- `testing/python/xpu/test_tilelang_xpu.py`: XPU-only tests. Source checks
  lower with `target.build.tilelang_xpu_without_compile` (no device needed);
  runtime tests are gated with `@tilelang.testing.requires_xpu`.
- Shared tests (`testing/python/**`) carry XPU coverage through the gates
  below. Many check CUDA source text; for those, XPU gets its own spelling or
  its own parametrization, never a weaker CUDA check.
- Examples (`examples/**/test_*.py`) run on the current device through
  `tilelang.utils.device.get_current_device()`.

## Gating without changing CUDA or ROCm CI

CUDA and ROCm must keep exactly the gates they had. Patterns:

| Need | Gate |
|---|---|
| Runs on CUDA or XPU, no arch requirement | `@tilelang.testing.requires_any(tilelang.testing.requires_cuda, tilelang.testing.requires_xpu)` |
| CUDA needs compute capability X.Y, XPU always | `@tilelang.testing.requires_cuda_compute_version_or_xpu(X, Y)`; pass `mode="eq"` (or the original mode) to keep an `_eq` / `_lt` gate |
| XPU only | `@tilelang.testing.requires_xpu` |
| A parametrization for a source-only XPU build | `pytest.param(..., id="xpu")` with `target.build.tilelang_xpu_without_compile` (always built) |

- Watch for **stacked** gates: a `requires_cuda` plus a
  `requires_cuda_compute_version_*` under `requires_any` still skips XPU.
- TVM's `requires_cuda` / `requires_rocm` depend on a generic "gpu" feature
  that only counts CUDA / ROCm, so plain CUDA gates skip on XPU with "Run-time
  support for gpu not present".
- Pinned targets and devices: `DEV = "cuda" if IS_CUDA else "xpu"` (from
  `tilelang.utils.device import IS_CUDA`) for `target=` and `device=`;
  helpers called by the switched test need the same change.
- Synchronize with `tilelang.utils.device.device_synchronize()` (prefers
  CUDA when present), not `torch.cuda.synchronize()`.
- Before switching a test, run a scratch copy with the CUDA gates removed and
  `cuda` replaced by `xpu`, and switch only what passes and tests something
  meaningful on XPU. Tests that compile for a pinned CUDA arch, call
  CUDA-only passes, or assert CUDA source text stay CUDA-only.

## Source checks

- XPU spells things differently: vectorized fp8 / fp4 casts build a vector
  from per-lane conversions, int4 packing uses `tl::int4_load` /
  `tl::int4_store_vec`, shuffles are sub-group operations, DPAS calls are
  `tl::dpas_*`. Detect XPU source by `"__tl_item"` or
  `"tl_templates/xpu"` and match the XPU form with a regex.
- A source check should fail on the code path it guards against: confirm it
  by compiling the unwanted variant (for example with
  `pass_configs={"tirx.disable_vectorize": True}`) and seeing the check fail.

## Hardware-free checks

New passes and gates need tests with and without a GPU. To see what a
machine without an XPU sees, hide the GPU from SYCL and Level Zero:

```bash
ONEAPI_DEVICE_SELECTOR=opencl:cpu ZE_AFFINITY_MASK=99 python -m pytest <files>
```

Compare against `main`: runtime tests must skip, source-only tests must
still pass, and the set of failures must not grow.

## References and tolerances

- Compare integer and bit-exact results exactly (`torch.equal`, `rtol=0,
  atol=0`).
- torch is not always a valid reference: its float64 to bf16 / fp8 casts
  round twice, and on XPU its float to int8 cast saturates where the CPU
  wraps. Use exact arithmetic (`fractions.Fraction`, NumPy integer bit
  manipulation) or a CPU computation with explicit wrapping.
- For a fix, show the test fails on the old code before it passes on the
  new.

## Sweeps

- Run `testing/python` and the examples with a fresh `TILELANG_CACHE_DIR`
  per sweep (the cache key misses Python lowering and header edits).
- Spread workers across GPUs (one device per worker via
  `ZE_AFFINITY_MASK`); run multi-device tests separately on all GPUs.
- Exclude Ascend / NPU, Metal, and LLVM CPU tests from XPU sweeps; they test
  other backends.
- A pytest-xdist worker crash on a failing test parametrized with a TVM
  expression is a general xdist issue with long tracebacks, not an XPU
  failure; rerun that test serially or with `--tb=short`.
