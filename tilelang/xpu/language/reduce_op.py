"""XPU dialect of the max / min reductions: the common ops plus ``nan_propagate``.

The signatures match the CUDA dialect's, so kernels written for CUDA with
``nan_propagate=`` compile unchanged for XPU.
"""

from __future__ import annotations

from tvm import tirx

from tilelang.language.reduce_op import (
    reduce_absmax as _common_reduce_absmax,
    reduce_max as _common_reduce_max,
    reduce_min as _common_reduce_min,
)

__all__ = ["reduce_absmax", "reduce_max", "reduce_min"]


def _with_nan_propagate(annotations: dict | None, nan_propagate: bool) -> dict | None:
    if not nan_propagate:
        return annotations
    ann = dict(annotations) if annotations is not None else {}
    ann.setdefault("nan_propagate", True)
    return ann


def reduce_max(
    buffer: tirx.Buffer,
    out: tirx.Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    nan_propagate: bool = False,
    annotations: dict | None = None,
) -> None:
    """Perform reduce max, with NaN propagation as an option.

    Same semantics as the common :func:`tilelang.language.reduce_op.reduce_max`.
    By default NaNs are ignored, as with ``fmax`` and on CUDA; a row of only
    NaNs gives the identity, -inf.
    ``nan_propagate=True`` makes any NaN the result (``tl::max_nan``). It
    requires float16 or bfloat16 output; other dtypes raise a compilation
    error, as on CUDA.
    """
    _common_reduce_max(buffer, out, dim, clear, batch=batch, annotations=_with_nan_propagate(annotations, nan_propagate))


def reduce_min(
    buffer: tirx.Buffer,
    out: tirx.Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    nan_propagate: bool = False,
    annotations: dict | None = None,
) -> None:
    """Perform reduce min, with NaN propagation as an option. See :func:`reduce_max`."""
    _common_reduce_min(buffer, out, dim, clear, batch=batch, annotations=_with_nan_propagate(annotations, nan_propagate))


def reduce_absmax(
    buffer: tirx.Buffer,
    out: tirx.Buffer,
    dim: int = -1,
    clear: bool = True,
    batch: int = 1,
    nan_propagate: bool = False,
    annotations: dict | None = None,
) -> None:
    """Perform reduce absolute max, with NaN propagation as an option. See :func:`reduce_max`."""
    _common_reduce_absmax(buffer, out, dim, clear, batch=batch, annotations=_with_nan_propagate(annotations, nan_propagate))
