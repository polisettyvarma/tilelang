import tilelang.testing
import torch
from tilelang.utils.device import get_current_device

import example_topk


@tilelang.testing.requires_any(tilelang.testing.requires_cuda, tilelang.testing.requires_xpu)
def test_topk_tilelang():
    example_topk.main(argv=[])


@tilelang.testing.requires_any(tilelang.testing.requires_rocm, tilelang.testing.requires_xpu)
def test_topk_tilelang_rocm():
    """Validate every generic Top-K thread candidate on ROCm and Intel XPU."""
    torch.manual_seed(0)
    logits = torch.rand((64, 64), device=get_current_device(), dtype=torch.float32)
    for threads in (128, 256, 512):
        example_topk.validate_topk(logits, topk=4, blk_m=64, threads=threads)


if __name__ == "__main__":
    tilelang.testing.main()
