import tilelang.testing

from example_deepgemm_fp8_2xAcc import main


@tilelang.testing.requires_cuda_compute_version_or_xpu(9, 0, mode="eq")
def test_deepgemm_fp8_2xAcc():
    main()


if __name__ == "__main__":
    tilelang.testing.main()
