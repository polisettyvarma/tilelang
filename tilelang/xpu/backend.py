"""Intel XPU backend manifest."""

from __future__ import annotations

from tilelang.backend.device_codegen import DeviceCodegen
from tilelang.backend.host_codegen import STANDARD_HOST_CODEGENS
from tilelang.backend.module import BackendModule, register_backend
from tilelang.backend.pass_pipeline import PassPipeline
from tilelang.contrib import icpx
from tilelang.env import TILELANG_TEMPLATE_PATH
from tilelang.transform import PassConfigKey

from . import codegen, execution_backend, pipeline
from .target import XPU_KIND


def tilelang_callback_xpu_compile(code, target, pass_config=None):
    """Compile generated SYCL source into a SPIR-V module."""

    cfg = pass_config or {}
    return icpx.compile_sycl_to_spirv(
        code,
        include_dirs=[TILELANG_TEMPLATE_PATH],
        options=icpx.normalize_options(cfg.get(PassConfigKey.TL_DEVICE_COMPILE_FLAGS)),
    )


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
        toolchain_stamp=icpx.toolchain_stamp,
    )
)
