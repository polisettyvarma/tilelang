"""Intel XPU language dialect: common TileLang plus the XPU kernel launch."""

from __future__ import annotations

from tilelang.language.common import *  # noqa: F401,F403
from tilelang.language.common import __all__ as _COMMON_ALL

from .kernel import *  # noqa: F401,F403
from .kernel import __all__ as _KERNEL_ALL
from .reduce_op import *  # noqa: F401,F403
from .reduce_op import __all__ as _REDUCE_ALL

# XPU owns its debug surface: device_assert lowers to the SYCL device assert.
from ..debug import device_assert  # noqa: F401

__tilelang_dialect__ = "xpu"
__all__ = tuple(dict.fromkeys((*_COMMON_ALL, *_KERNEL_ALL, *_REDUCE_ALL, "device_assert")))

del _COMMON_ALL, _KERNEL_ALL, _REDUCE_ALL
