"""Intel XPU backend manifest."""

from __future__ import annotations

import warnings

from tilelang.backend.device_codegen import DeviceCodegen
from tilelang.backend.host_codegen import STANDARD_HOST_CODEGENS
from tilelang.backend.module import BackendModule, register_backend
from tilelang.backend.pass_pipeline import PassPipeline
from tilelang.contrib import icpx, ocloc
from tilelang.env import TILELANG_TEMPLATE_PATH
from tilelang.transform import PassConfigKey

from . import codegen, execution_backend, pipeline
from .target import XPU_KIND, target_get_arch


# nvcc spellings that icpx rejects. A kernel written for CUDA may carry them, so
# they are dropped here, as on HIP, instead of failing the XPU build.
_NVCC_ONLY_FLAGS = frozenset({"--use_fast_math", "-use_fast_math", "--extra-device-vectorization", "-extra-device-vectorization"})


def xpu_compile_flags(flags) -> list[str]:
    """Turn compile_flags / tl.device_compile_flags into icpx arguments.

    Each entry is split like a shell. Flags that only nvcc understands are
    dropped with a warning.
    """
    tokens = icpx.normalize_options(flags)
    dropped = [token for token in tokens if token in _NVCC_ONLY_FLAGS]
    if dropped:
        warnings.warn(f"icpx does not accept the nvcc flag(s) {dropped}; ignored on XPU", stacklevel=2)
    return [token for token in tokens if token not in _NVCC_ONLY_FLAGS]


# fp32 division and square root are correctly rounded unless fast math is on,
# as on CUDA. icpx keeps the exact operations in the SPIR-V, and IGC's native
# build only honors them with the OpenCL option; without it `/` is off by an
# ulp for about a third of inputs. icpx's default fast model also rewrites a
# division by a constant into a multiply by its reciprocal (`x / 448.0f` was
# off by an ulp for half of inputs), which -fno-reciprocal-math keeps out.
# It also reassociates floating-point arithmetic, which nvcc never does:
# `(x + 1e8f) - 1e8f` became `x`, and two variants of one kernel could round
# a sum differently. -fno-associative-math keeps the source order; it cost
# nothing measurable on GEMMs or memory-bound kernels.
# TL_XPU_EXACT_RSQRT makes T.rsqrt 1 / sqrt(x) from those exact operations
# (common.h): IGC builds rsqrt from sqrt and an approximate reciprocal, and
# fuses them into its rsqrt instruction only when both land in one basic
# block, so the same rsqrt rounded differently in two kernels.
# Changing these sets changes the binary, so bump the stamp below with them.
_EXACT_DIV_SQRT_ICPX_FLAGS = (
    "-foffload-fp32-prec-div",
    "-foffload-fp32-prec-sqrt",
    "-fno-reciprocal-math",
    "-fno-associative-math",
    "-DTL_XPU_EXACT_RSQRT=1",
)
_EXACT_DIV_SQRT_OCLOC_FLAGS = ("-cl-fp32-correctly-rounded-divide-sqrt",)
_FP32_DIV_SQRT_POLICY = "exact-unless-fast-math-v4"


def tilelang_callback_xpu_compile(code, target, pass_config=None, max_threads_per_block=-1):
    """Compile generated SYCL source into a device binary.

    With a known `arch`, the SPIR-V from icpx is built into a native zebin by
    ocloc, which also picks the register file size (see
    tilelang/contrib/ocloc.py). Without one, the SPIR-V is returned and the
    driver JIT-compiles it for whichever GPU loads it.

    fp32 `/` and sqrt are correctly rounded unless `tl.enable_fast_math` is set.
    """

    cfg = pass_config or {}
    exact = not cfg.get(PassConfigKey.TL_ENABLE_FAST_MATH, False)
    icpx_options = xpu_compile_flags(cfg.get(PassConfigKey.TL_DEVICE_COMPILE_FLAGS))
    if exact:
        icpx_options = [*_EXACT_DIV_SQRT_ICPX_FLAGS, *icpx_options]
    output_dir = cfg.get(PassConfigKey.XPU_KERNELS_OUTPUT_DIR) or None
    spirv = icpx.compile_sycl_to_spirv(
        code, include_dirs=[TILELANG_TEMPLATE_PATH], options=icpx_options, output_dir=str(output_dir) if output_dir else None
    )
    arch = target_get_arch(target)
    if not arch:
        return spirv
    grf_mode = str(cfg.get(PassConfigKey.TL_XPU_GRF_MODE, "auto"))
    return ocloc.build_native(spirv, arch, int(max_threads_per_block), options=_igc_options(cfg, exact), grf_mode=grf_mode)


def _igc_options(cfg, exact: bool) -> list[str]:
    """IGC options for the native (ocloc) or driver build of the SPIR-V.

    Exact fp32 division unless fast math, plus the debug options matching
    `-g` / `-O0` in the device compile flags (icpx.igc_debug_options).
    """

    options = list(_EXACT_DIV_SQRT_OCLOC_FLAGS) if exact else []
    options += icpx.igc_debug_options(xpu_compile_flags(cfg.get(PassConfigKey.TL_DEVICE_COMPILE_FLAGS)))
    return options


def tilelang_callback_xpu_spirv_build_options(pass_config=None) -> str:
    """Options the driver builds a SPIR-V module with when it loads it.

    The SPIR-V path (no `arch`) is compiled at load time, so the options that
    ocloc gets for a native build travel with the module instead.
    """

    cfg = pass_config or {}
    exact = not cfg.get(PassConfigKey.TL_ENABLE_FAST_MATH, False)
    return " ".join(_igc_options(cfg, exact))


def _toolchain_stamp() -> dict[str, str]:
    return {**icpx.toolchain_stamp(), **ocloc.toolchain_stamp(), "xpu_fp32_div_sqrt": _FP32_DIV_SQRT_POLICY}


BACKEND = register_backend(
    BackendModule(
        name="xpu",
        target_kinds=(XPU_KIND,),
        pipelines={XPU_KIND: PassPipeline(XPU_KIND, pipeline.XPUPassPipelineBody)},
        device_codegens={
            XPU_KIND: DeviceCodegen(
                XPU_KIND,
                build=codegen.build_xpu,
                build_without_compile=codegen.build_xpu_without_compile,
            )
        },
        execution_backends=tuple(execution_backend.EXECUTION_BACKENDS),
        host_codegens=STANDARD_HOST_CODEGENS,
        callbacks={
            "tilelang_callback_xpu_compile": tilelang_callback_xpu_compile,
            "tilelang_callback_xpu_spirv_build_options": tilelang_callback_xpu_spirv_build_options,
        },
        toolchain_stamp=_toolchain_stamp,
    )
)
