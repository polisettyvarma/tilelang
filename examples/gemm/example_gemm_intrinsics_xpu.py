"""GEMM written with the Intel XPU DPAS intrinsics directly (the XPU counterpart
of example_gemm_intrinsics.py, which uses CUDA's mma/ldmatrix emitter).

This is a demonstration of the emitter, not the fast path: T.gemm lowers to
the same DPAS calls and adds global-memory operands, prefetching and
work-group swizzling (B60, 4096^3 fp16: about 50 TFLOPS here, close to torch
with T.gemm).

DpasIntrinEmitter (tilelang/xpu/intrinsics/dpas_macro_generator.py) emits the
loads and DPAS calls that T.gemm lowers to on XPU. One DPAS computes an 8x16
C tile on a 16-lane sub-group: lane l holds column l of the tile, c[m] =
C[m][l] for m in 0..7. Sub-groups are numbered warp_m fastest, and each owns a
warp_row_tiles x warp_col_tiles block of C made of 8x16 tiles.
"""

import tilelang
import tilelang.language as T
from tilelang.xpu.intrinsics import DpasIntrinEmitter


def make_dpas_emitter(in_dtype, accum_dtype, block_row_warps, block_col_warps, warp_row_tiles, warp_col_tiles, chunk):
    """A DPAS emitter for C = A @ B^T whose shared operands use its block-read
    layouts (make_slm_layout), so each tile is one SLM block read."""
    emitter = DpasIntrinEmitter(
        a_dtype=in_dtype,
        b_dtype=in_dtype,
        accum_dtype=accum_dtype,
        a_transposed=False,
        b_transposed=True,
        block_row_warps=block_row_warps,
        block_col_warps=block_col_warps,
        warp_row_tiles=warp_row_tiles,
        warp_col_tiles=warp_col_tiles,
        chunk=chunk,
    )
    emitter.slm_block_a = emitter.slm_block_b = True
    return emitter


@tilelang.jit(target="xpu")
def tl_matmul(
    A,
    B,
    in_dtype,
    out_dtype,
    accum_dtype,
):
    assert in_dtype in [T.float16, T.bfloat16, T.int8], "DPAS takes float16, bfloat16 or int8 inputs here"

    # Four by four sub-groups, each with a 32x32 block of C (16 DPAS tiles,
    # 4 KB of fp32 accumulators per sub-group; 64x64 would fill its whole
    # register file and spill).
    block_row_warps = 4
    block_col_warps = 4
    warp_row_tiles = 32
    warp_col_tiles = 32
    chunk = 32 if in_dtype != T.int8 else 64
    stage = 2

    block_M = block_row_warps * warp_row_tiles
    block_N = block_col_warps * warp_col_tiles
    block_K = chunk

    M, N, K = T.const("M, N, K")
    A: T.Tensor((M, K), in_dtype)
    B: T.Tensor((N, K), in_dtype)
    C = T.empty((M, N), out_dtype)

    sub_group_size = DpasIntrinEmitter.SUB_GROUP_SIZE
    threads = sub_group_size * block_row_warps * block_col_warps

    dpas_emitter = make_dpas_emitter(in_dtype, accum_dtype, block_row_warps, block_col_warps, warp_row_tiles, warp_col_tiles, chunk)
    m_dim, n_dim = dpas_emitter.M_DIM, dpas_emitter.N_DIM
    warp_rows, warp_cols = dpas_emitter.warp_rows, dpas_emitter.warp_cols
    k_steps = block_K // dpas_emitter.micro_size_k

    with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
        A_shared = T.alloc_shared((block_M, block_K), in_dtype)
        B_shared = T.alloc_shared((block_N, block_K), in_dtype)
        # Per-K-step operand arrays (int8 is staged packed) and the accumulator,
        # 8 values per lane for each of the sub-group's DPAS tiles.
        A_local = T.alloc_local((warp_rows * dpas_emitter.stage_size_a,), dpas_emitter.stage_a_dtype)
        B_local = T.alloc_local((warp_cols * dpas_emitter.stage_size_b,), dpas_emitter.stage_b_dtype)
        C_local = T.alloc_local((warp_rows * warp_cols * m_dim,), accum_dtype)

        # Shared layouts in whole DPAS tiles, so each tile is one SLM block
        # read instead of per-element reads.
        T.annotate_layout(
            {
                A_shared: dpas_emitter.make_slm_layout(A_shared, "A"),
                B_shared: dpas_emitter.make_slm_layout(B_shared, "B"),
            }
        )

        T.clear(C_local)

        for ko in T.Pipelined(K // block_K, num_stages=stage):
            T.copy(A[by * block_M, ko * block_K], A_shared)
            T.copy(B[bx * block_N, ko * block_K], B_shared)

            for ki in T.serial(k_steps):
                dpas_emitter.ldmatrix_a(A_local, A_shared, ki)
                dpas_emitter.ldmatrix_b(B_local, B_shared, ki)
                dpas_emitter.dpas(A_local, B_local, C_local, ki)

        # Store each lane's column of every 8x16 tile.
        lane, warp_m, warp_n = dpas_emitter.extract_thread_binding(dpas_emitter.get_thread_binding())
        for i, j, m in T.grid(warp_rows, warp_cols, m_dim):
            row = by * block_M + warp_m * warp_row_tiles + i * m_dim + m
            col = bx * block_N + warp_n * warp_col_tiles + j * n_dim + lane
            if row < M and col < N:
                C[row, col] = C_local[(i * warp_cols + j) * m_dim + m]

    return C


def ref_program(A, B):
    return A @ B.T


def main(M=4096, N=4096, K=4096):
    in_dtype, out_dtype, accum_dtype = T.float16, T.float16, T.float32
    kernel = tl_matmul.compile(M=M, N=N, K=K, in_dtype=in_dtype, out_dtype=out_dtype, accum_dtype=accum_dtype)
    src_code = kernel.get_kernel_source()
    # src_code is the generated SYCL source
    assert "tl::dpas_m8n16k16" in src_code

    profiler = kernel.get_profiler()
    profiler.assert_allclose(ref_program, atol=1e-2, rtol=1e-2)

    latency = profiler.do_bench(profiler.func, warmup=25)
    print(f"latency: {latency:.3f} ms, {2 * M * N * K / latency * 1e-9:.1f} TFLOPS")


if __name__ == "__main__":
    main(M=4096, N=4096, K=4096)
