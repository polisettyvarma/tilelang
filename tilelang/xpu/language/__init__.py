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
__all__ = tuple(dict.fromkeys((*_COMMON_ALL, *_KERNEL_ALL, *_REDUCE_ALL, *_RANDOM_ALL, *_BUILTIN_ALL, "alloc_tmem", "device_assert")))

del _COMMON_ALL, _KERNEL_ALL, _REDUCE_ALL, _RANDOM_ALL, _BUILTIN_ALL
