from __future__ import annotations

from tilelang.backend.device_codegen import global_func_device_codegen

build_xpu = global_func_device_codegen("target.build.tilelang_xpu")
build_xpu_without_compile = global_func_device_codegen("target.build.tilelang_xpu_without_compile")
