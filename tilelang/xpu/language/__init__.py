"""Intel XPU language dialect: common TileLang plus the XPU kernel launch."""

from __future__ import annotations

from tilelang.language.common import *  # noqa: F401,F403
from tilelang.language.common import __all__ as _COMMON_ALL

from .kernel import *  # noqa: F401,F403
from .kernel import __all__ as _KERNEL_ALL
from .reduce_op import *  # noqa: F401,F403
from .reduce_op import __all__ as _REDUCE_ALL
from .random import *  # noqa: F401,F403
from .random import __all__ as _RANDOM_ALL

# Fast math, IEEE arithmetic with a rounding mode, T.fma / T.fmul and
# T.clamp_symmetric, shared with the CUDA dialect; tl_templates/xpu/common.h
# implements them.
from tilelang.language.math_intrinsics import (  # noqa: F401
    __cos,
    __exp,
    __exp10,
    __log,
    __log2,
    __log10,
    __sin,
    __tan,
    fast_rcp,
    ieee_add,
    ieee_fdiv,
    ieee_fmaf,
    ieee_frcp,
    ieee_frsqrt,
    ieee_fsqrt,
    ieee_mul,
    ieee_sub,
)
from tilelang.cuda.language.math import clamp_symmetric, fma, fmul  # noqa: F401

# Programmatic dependent launch: no-ops on XPU, whose queue runs kernels one
# after another (see the XPU codegen).
from tilelang.cuda.language.pdl import pdl_sync, pdl_trigger  # noqa: F401

_MATH_ALL = (
    "__cos",
    "__exp",
    "__exp10",
    "__log",
    "__log2",
    "__log10",
    "__sin",
    "__tan",
    "clamp_symmetric",
    "fast_rcp",
    "fma",
    "fmul",
    "ieee_add",
    "ieee_fdiv",
    "ieee_fmaf",
    "ieee_frcp",
    "ieee_frsqrt",
    "ieee_fsqrt",
    "ieee_mul",
    "ieee_sub",
    "pdl_sync",
    "pdl_trigger",
)

# Tensor memory: LegalizeCUDAScopes turns these buffers into fragments.
from tilelang.language.allocate import alloc_tmem  # noqa: F401

# XPU owns its debug surface: device_assert lowers to the SYCL device assert.
from ..debug import device_assert  # noqa: F401

# Warp (sub-group) information, bit searches, warp match and raw-bit loads
# and stores, shared with the CUDA dialect (tl_templates/xpu/common.h).
from tilelang.language.builtin import (  # noqa: F401
    __ffs,
    __fns,
    __ldg,
    get_lane_idx,
    get_warp_group_idx,
    get_warp_idx,
    get_warp_idx_sync,
    ldg128,
    ldg256,
    ldg32,
    ldg64,
    lds128,
    lds32,
    lds64,
    match_all_sync,
    match_any_sync,
    shuffle_elect,
    stg128,
    stg256,
    stg32,
    stg64,
    sts128,
    sts32,
    sts64,
)

_BUILTIN_ALL = (
    "__ffs",
    "__fns",
    "__ldg",
    "get_lane_idx",
    "get_warp_group_idx",
    "get_warp_idx",
    "get_warp_idx_sync",
    "ldg128",
    "ldg256",
    "ldg32",
    "ldg64",
    "lds128",
    "lds32",
    "lds64",
    "match_all_sync",
    "match_any_sync",
    "shuffle_elect",
    "stg128",
    "stg256",
    "stg32",
    "stg64",
    "sts128",
    "sts32",
    "sts64",
)

__tilelang_dialect__ = "xpu"
__all__ = tuple(
    dict.fromkeys((*_COMMON_ALL, *_KERNEL_ALL, *_REDUCE_ALL, *_RANDOM_ALL, *_BUILTIN_ALL, *_MATH_ALL, "alloc_tmem", "device_assert"))
)

del _COMMON_ALL, _KERNEL_ALL, _REDUCE_ALL, _RANDOM_ALL, _BUILTIN_ALL, _MATH_ALL
