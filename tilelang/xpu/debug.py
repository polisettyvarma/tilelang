"""XPU dialect device assert.

The asserts lower through the same tl.device_assert builtins as CUDA, to the
SYCL device assert of tl_templates/xpu/debug.h. Unlike the CUDA dialect's,
they are emitted on every host: generating XPU source needs no GPU.
"""

from __future__ import annotations

import warnings

from tvm import tirx

import tilelang.language as T
from tilelang.cuda.debug import get_stack_str
from tilelang.language.eager.builder import macro

__all__ = ["device_assert"]


@macro
def device_assert(condition: tirx.PrimExpr, msg: str = "", no_stack_info=False):
    """
    Device-side assert for XPU targets. A failing work-item prints the message
    and its ids, and the SYCL runtime then aborts the process.
    """
    if no_stack_info:
        if msg == "":
            T.call_intrin("void", tirx.op.Op.get("tl.device_assert"), condition)
        else:
            warnings.warn("Non-empty msg may slightly slow down the kernel", stacklevel=2)
            T.call_intrin("void", tirx.op.Op.get("tl.device_assert_with_msg"), condition, msg)
    else:
        T.call_intrin("void", tirx.op.Op.get("tl.device_assert_with_msg"), condition, get_stack_str(msg, stacklevel=2))
