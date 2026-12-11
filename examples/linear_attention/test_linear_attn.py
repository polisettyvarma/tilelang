import re

import pytest
import tilelang.testing

import example_linear_attn_fwd
import example_linear_attn_bwd


def _version(module):
    try:
        mod = __import__(module)
    except ImportError:
        return None
    return tuple(int(x) for x in re.findall(r"\d+", mod.__version__.split("+")[0])[:3])


# flash-linear-attention, the reference for these examples, used Triton block
# pointers until 0.6.1; Triton releases after 3.8 removed them.
_triton = _version("triton")
_fla = _version("fla")
skip_old_fla_on_new_triton = pytest.mark.skipif(
    _triton is not None and _triton[:2] > (3, 8) and _fla is not None and _fla < (0, 6, 1),
    reason="flash-linear-attention before 0.6.1 uses Triton block pointers, removed after Triton 3.8",
)


@skip_old_fla_on_new_triton
@tilelang.testing.requires_any(tilelang.testing.requires_cuda, tilelang.testing.requires_xpu)
def test_example_linear_attn_fwd():
    example_linear_attn_fwd.main()


@skip_old_fla_on_new_triton
@tilelang.testing.requires_any(tilelang.testing.requires_cuda, tilelang.testing.requires_xpu)
def test_example_linear_attn_bwd():
    example_linear_attn_bwd.main()


if __name__ == "__main__":
    tilelang.testing.main()
