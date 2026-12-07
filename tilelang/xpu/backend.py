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


def tilelang_callback_xpu_compile(code, target, pass_config=None, max_threads_per_block=-1):
    """Compile generated SYCL source into a device binary.

    With a known `arch`, the SPIR-V from icpx is built into a native zebin by
    ocloc, which also picks the register file size (see
    tilelang/contrib/ocloc.py). Without one, the SPIR-V is returned and the
    driver JIT-compiles it for whichever GPU loads it.
    """

    cfg = pass_config or {}
    spirv = icpx.compile_sycl_to_spirv(
        code,
        include_dirs=[TILELANG_TEMPLATE_PATH],
        options=xpu_compile_flags(cfg.get(PassConfigKey.TL_DEVICE_COMPILE_FLAGS)),
    )
    arch = target_get_arch(target)
    if not arch:
        return spirv
    grf_mode = str(cfg.get(PassConfigKey.TL_XPU_GRF_MODE, "auto"))
    return ocloc.build_native(spirv, arch, int(max_threads_per_block), grf_mode=grf_mode)


def _toolchain_stamp() -> dict[str, str]:
    return {**icpx.toolchain_stamp(), **ocloc.toolchain_stamp()}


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
        callbacks={"tilelang_callback_xpu_compile": tilelang_callback_xpu_compile},
        toolchain_stamp=_toolchain_stamp,
    )
)
