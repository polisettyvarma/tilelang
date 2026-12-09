import tilelang
import tilelang.testing
import tilelang.language as T


@tilelang.testing.requires_any(tilelang.testing.requires_cuda, tilelang.testing.requires_xpu)
def test_issue_1601():
    @tilelang.jit
    def qwq():
        @T.prim_func
        def main(
            A: T.Tensor((8,), T.float8_e4m3fn),
        ):
            with T.Kernel(1, threads=32):
                for i in T.vectorized(8):
                    A[i] = 0

        return main

    kernel = qwq()
    source = kernel.get_kernel_source()
    if "TL_XPU_KERNEL" in source:
        # XPU (SYCL) source prints the constant in decimal.
        assert "fp8_e4_t broadcast_var = fp8_e4_t(0.00000000000000000e+00f);" in source
    else:
        assert "fp8_e4_t broadcast_var = fp8_e4_t(0x0p+0f/*0.000000e+00*/);" in source


if __name__ == "__main__":
    tilelang.testing.main()
