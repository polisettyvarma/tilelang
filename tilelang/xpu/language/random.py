"""Random numbers on XPU: curand's Philox4x32-10 (tl_templates/xpu/random.h).

The calls are the CUDA dialect's; XPU implements its default generator
only, so a kernel draws the same sequence as on CUDA.
"""

from __future__ import annotations

from tvm import tirx

from tilelang.cuda.language.random import rng_init as _cuda_rng_init
from tilelang.cuda.language.random import rng_rand, rng_rand_float

__all__ = ["rng_init", "rng_rand", "rng_rand_float"]

PHILOX = "curandStatePhilox4_32_10_t"


def rng_init(seed, seq=None, off=0, generator=PHILOX) -> tirx.PrimExpr:
    """Initialize the generator, like ``curand_init(seed, seq, off, &state)``.

    ``seq`` defaults to the work-item's global index. Only the Philox4x32-10
    generator (the default) is available on XPU.
    """
    if generator != PHILOX:
        raise ValueError(
            f"The XPU backend implements T.rng_init's Philox4x32-10 generator ({PHILOX!r}, the default) only, got {generator!r}."
        )
    return _cuda_rng_init(seed, seq, off, generator)
