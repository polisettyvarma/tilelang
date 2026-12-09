"""Variable-length GQA attention backward without atomics.

The varlen counterpart of example_gqa_bwd_split_dq.py, on the packed
(total_tokens, heads, dim) layout of example_gqa_bwd_tma_reduce_varlen.py,
whose forward, preprocess and reference it reuses:

- the dK/dV kernel gives each work-group one KV block of one KV head of one
  sequence and loops over the query blocks of all `groups` query heads that
  share it, so dK and dV are summed in registers and written once;
- the dQ kernel gives each work-group a block of query rows of one query head
  of one sequence, recomputes P and dS, keeps dS in registers for the dS @ K
  GEMM and writes dQ once in the input dtype.

Tiles may extend past the end of a sequence. Scores there are masked to zero,
and only rows inside the sequence are stored, since the rows after it belong
to the next sequence.
"""

import argparse

import torch
import torch.nn.functional as F
import tilelang
import tilelang.language as T
from tilelang.utils.device import get_current_device

from bert_padding import pad_input, unpad_input
from example_gqa_bwd_tma_reduce_varlen import flashattn_fwd, flashattn_bwd_preprocess, generate_random_padding_mask, ref_program


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def flashattn_bwd_dkdv(
    batch, total_q, total_kv, N_CTX, heads, max_seq_len, dim_qk, dim_v, is_causal, block_M, block_N, threads=256, num_stages=2, groups=1
):
    sm_scale = (1.0 / dim_qk) ** 0.5
    scale = (1.0 / dim_qk) ** 0.5 * 1.44269504  # log2(e)
    head_kv = heads // groups
    q_shape = [total_q, heads, dim_qk]
    k_shape = [total_kv, head_kv, dim_qk]
    v_shape = [total_kv, head_kv, dim_v]
    do_shape = [total_q, heads, dim_v]
    dtype = T.float16
    accum_dtype = T.float32

    @T.prim_func
    def flash_bwd_dkdv(
        Q: T.Tensor(q_shape, dtype),  # type: ignore
        K: T.Tensor(k_shape, dtype),  # type: ignore
        V: T.Tensor(v_shape, dtype),  # type: ignore
        dO: T.Tensor(do_shape, dtype),  # type: ignore
        lse: T.Tensor([batch, heads, N_CTX], accum_dtype),  # type: ignore
        Delta: T.Tensor([batch, heads, N_CTX], accum_dtype),  # type: ignore
        cu_seqlens_q: T.Tensor([batch + 1], T.int32),  # type: ignore
        cu_seqlens_k: T.Tensor([batch + 1], T.int32),  # type: ignore
        dK: T.Tensor(k_shape, dtype),  # type: ignore
        dV: T.Tensor(v_shape, dtype),  # type: ignore
    ):
        with T.Kernel(head_kv, T.ceildiv(max_seq_len, block_M), batch, threads=threads) as (bx, by, bz):
            K_shared = T.alloc_shared([block_M, dim_qk], dtype)
            V_shared = T.alloc_shared([block_M, dim_v], dtype)
            q = T.alloc_shared([block_N, dim_qk], dtype)
            do = T.alloc_shared([block_N, dim_v], dtype)
            lse_shared = T.alloc_shared([block_N], accum_dtype)
            delta = T.alloc_shared([block_N], accum_dtype)
            qkT = T.alloc_fragment([block_M, block_N], accum_dtype)
            dsT = T.alloc_fragment([block_M, block_N], accum_dtype)
            qkT_cast = T.alloc_fragment([block_M, block_N], dtype)
            dsT_cast = T.alloc_fragment([block_M, block_N], dtype)
            dv = T.alloc_fragment([block_M, dim_v], accum_dtype)
            dk = T.alloc_fragment([block_M, dim_qk], accum_dtype)

            q_start_idx = cu_seqlens_q[bz]
            k_start_idx = cu_seqlens_k[bz]
            q_current_seqlen = cu_seqlens_q[bz + 1] - q_start_idx
            k_current_seqlen = cu_seqlens_k[bz + 1] - k_start_idx

            T.copy(K[k_start_idx + by * block_M : k_start_idx + (by + 1) * block_M, bx, :], K_shared)
            T.copy(V[k_start_idx + by * block_M : k_start_idx + (by + 1) * block_M, bx, :], V_shared)
            T.clear(dv)
            T.clear(dk)
            loop_st = T.min(T.floordiv(by * block_M, block_N), T.floordiv(q_current_seqlen, block_N)) if is_causal else 0
            num_blocks = T.ceildiv(q_current_seqlen, block_N) - loop_st
            # The query heads of this KV head in turn. A single loop over groups * num_blocks would need a
            # runtime division by num_blocks for the tile offsets, which keeps the Q and dO tile loads
            # from becoming block loads on XPU (5x slower there).
            for g in T.serial(groups):
                head = bx * groups + g
                for kk in T.Pipelined(num_blocks, num_stages=num_stages):
                    k = loop_st + kk
                    T.copy(Q[q_start_idx + k * block_N : q_start_idx + (k + 1) * block_N, head, :], q)
                    T.clear(qkT)
                    T.gemm(K_shared, q, qkT, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    T.copy(dO[q_start_idx + k * block_N : q_start_idx + (k + 1) * block_N, head, :], do)
                    T.clear(dsT)
                    T.gemm(V_shared, do, dsT, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    T.copy(lse[bz, head, k * block_N : (k + 1) * block_N], lse_shared)
                    for i, j in T.Parallel(block_M, block_N):
                        qkT[i, j] = T.exp2(qkT[i, j] * scale - lse_shared[j])
                    if is_causal:
                        for i, j in T.Parallel(block_M, block_N):
                            qkT[i, j] = T.if_then_else(
                                (by * block_M + i <= k * block_N + j)
                                and (by * block_M + i < k_current_seqlen and k * block_N + j < q_current_seqlen),
                                qkT[i, j],
                                0,
                            )
                    else:
                        for i, j in T.Parallel(block_M, block_N):
                            qkT[i, j] = T.if_then_else(
                                by * block_M + i < k_current_seqlen and k * block_N + j < q_current_seqlen, qkT[i, j], 0
                            )
                    T.copy(qkT, qkT_cast)
                    T.gemm(qkT_cast, do, dv, policy=T.GemmWarpPolicy.FullRow)
                    T.copy(Delta[bz, head, k * block_N : (k + 1) * block_N], delta)
                    for i, j in T.Parallel(block_M, block_N):
                        dsT_cast[i, j] = qkT[i, j] * (dsT[i, j] - delta[j]) * sm_scale
                    T.gemm(dsT_cast, q, dk, policy=T.GemmWarpPolicy.FullRow)
            for i, d in T.Parallel(block_M, dim_v):
                if by * block_M + i < k_current_seqlen:
                    dV[k_start_idx + by * block_M + i, bx, d] = dv[i, d]
            for i, d in T.Parallel(block_M, dim_qk):
                if by * block_M + i < k_current_seqlen:
                    dK[k_start_idx + by * block_M + i, bx, d] = dk[i, d]

    return flash_bwd_dkdv


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def flashattn_bwd_dq(
    batch, total_q, total_kv, N_CTX, heads, max_seq_len, dim_qk, dim_v, is_causal, block_M, block_N, threads=256, num_stages=2, groups=1
):
    sm_scale = (1.0 / dim_qk) ** 0.5
    scale = (1.0 / dim_qk) ** 0.5 * 1.44269504  # log2(e)
    head_kv = heads // groups
    q_shape = [total_q, heads, dim_qk]
    k_shape = [total_kv, head_kv, dim_qk]
    v_shape = [total_kv, head_kv, dim_v]
    do_shape = [total_q, heads, dim_v]
    dtype = T.float16
    accum_dtype = T.float32

    @T.prim_func
    def flash_bwd_dq(
        Q: T.Tensor(q_shape, dtype),  # type: ignore
        K: T.Tensor(k_shape, dtype),  # type: ignore
        V: T.Tensor(v_shape, dtype),  # type: ignore
        dO: T.Tensor(do_shape, dtype),  # type: ignore
        lse: T.Tensor([batch, heads, N_CTX], accum_dtype),  # type: ignore
        Delta: T.Tensor([batch, heads, N_CTX], accum_dtype),  # type: ignore
        cu_seqlens_q: T.Tensor([batch + 1], T.int32),  # type: ignore
        cu_seqlens_k: T.Tensor([batch + 1], T.int32),  # type: ignore
        dQ: T.Tensor(q_shape, dtype),  # type: ignore
    ):
        with T.Kernel(T.ceildiv(max_seq_len, block_M), heads, batch, threads=threads) as (bx, by, bz):
            q = T.alloc_shared([block_M, dim_qk], dtype)
            do = T.alloc_shared([block_M, dim_v], dtype)
            K_shared = T.alloc_shared([block_N, dim_qk], dtype)
            V_shared = T.alloc_shared([block_N, dim_v], dtype)
            lse_shared = T.alloc_shared([block_M], accum_dtype)
            delta = T.alloc_shared([block_M], accum_dtype)
            qk = T.alloc_fragment([block_M, block_N], accum_dtype)
            dp = T.alloc_fragment([block_M, block_N], accum_dtype)
            ds = T.alloc_fragment([block_M, block_N], dtype)
            dq = T.alloc_fragment([block_M, dim_qk], accum_dtype)

            q_start_idx = cu_seqlens_q[bz]
            k_start_idx = cu_seqlens_k[bz]
            q_current_seqlen = cu_seqlens_q[bz + 1] - q_start_idx
            k_current_seqlen = cu_seqlens_k[bz + 1] - k_start_idx

            T.copy(Q[q_start_idx + bx * block_M : q_start_idx + (bx + 1) * block_M, by, :], q)
            T.copy(dO[q_start_idx + bx * block_M : q_start_idx + (bx + 1) * block_M, by, :], do)
            T.copy(lse[bz, by, bx * block_M : (bx + 1) * block_M], lse_shared)
            T.copy(Delta[bz, by, bx * block_M : (bx + 1) * block_M], delta)
            T.clear(dq)
            kv_len = T.min((bx + 1) * block_M, k_current_seqlen) if is_causal else k_current_seqlen
            for k in T.Pipelined(T.ceildiv(kv_len, block_N), num_stages=num_stages):
                T.copy(K[k_start_idx + k * block_N : k_start_idx + (k + 1) * block_N, by // groups, :], K_shared)
                T.clear(qk)
                T.gemm(q, K_shared, qk, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(V[k_start_idx + k * block_N : k_start_idx + (k + 1) * block_N, by // groups, :], V_shared)
                T.clear(dp)
                T.gemm(do, V_shared, dp, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(block_M, block_N):
                    qk[i, j] = T.exp2(qk[i, j] * scale - lse_shared[i])
                if is_causal:
                    for i, j in T.Parallel(block_M, block_N):
                        qk[i, j] = T.if_then_else(
                            (bx * block_M + i >= k * block_N + j)
                            and (bx * block_M + i < q_current_seqlen and k * block_N + j < k_current_seqlen),
                            qk[i, j],
                            0,
                        )
                else:
                    for i, j in T.Parallel(block_M, block_N):
                        qk[i, j] = T.if_then_else(bx * block_M + i < q_current_seqlen and k * block_N + j < k_current_seqlen, qk[i, j], 0)
                for i, j in T.Parallel(block_M, block_N):
                    ds[i, j] = qk[i, j] * (dp[i, j] - delta[i]) * sm_scale
                # dS stays in registers as the A operand.
                T.gemm(ds, K_shared, dq, policy=T.GemmWarpPolicy.FullRow)
            for i, d in T.Parallel(block_M, dim_qk):
                if bx * block_M + i < q_current_seqlen:
                    dQ[q_start_idx + bx * block_M + i, by, d] = dq[i, d]

    return flash_bwd_dq


class _attention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, seqlens_q, seqlens_k, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, groups=1):
        BATCH, N_CTX, H, D_HEAD_QK = q.shape
        D_HEAD_V = v.shape[-1]
        block_M = 128
        block_N = 64
        q_unpad, indices_q, _, _ = unpad_input(q, (torch.arange(N_CTX, device=q.device).unsqueeze(0) < seqlens_q.unsqueeze(1)))
        k_unpad, indices_k, _, _ = unpad_input(k, (torch.arange(N_CTX, device=k.device).unsqueeze(0) < seqlens_k.unsqueeze(1)))
        v_unpad, _, _, _ = unpad_input(v, (torch.arange(N_CTX, device=v.device).unsqueeze(0) < seqlens_k.unsqueeze(1)))
        total_q = q_unpad.shape[0]
        total_kv = k_unpad.shape[0]
        kernel = flashattn_fwd(BATCH, total_q, total_kv, N_CTX, H, max_seqlen_q, D_HEAD_QK, D_HEAD_V, causal, block_M, block_N, groups)
        o_unpad, lse = kernel(q_unpad, k_unpad, v_unpad, cu_seqlens_q, cu_seqlens_k)
        o = pad_input(o_unpad, indices_q, BATCH, N_CTX)
        ctx.save_for_backward(q_unpad, k_unpad, v_unpad, o_unpad, lse, seqlens_q, cu_seqlens_q, cu_seqlens_k)
        ctx.causal = causal
        ctx.max_seqlen_q = max_seqlen_q
        ctx.indices_q = indices_q
        ctx.indices_k = indices_k
        return o

    @staticmethod
    def backward(ctx, do):
        N_CTX = do.shape[1]
        q, k, v, o, lse, seqlens_q, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
        do_unpad, _, _, _ = unpad_input(do, (torch.arange(N_CTX, device=do.device).unsqueeze(0) < seqlens_q.unsqueeze(1)))
        total_q, H, D_HEAD_QK = q.shape
        total_kv, HEAD_KV, D_HEAD_V = v.shape
        groups = H // HEAD_KV
        BATCH = len(cu_seqlens_q) - 1
        do = do_unpad.contiguous()
        block_M, block_N, threads = 128, 32, 256
        delta = flashattn_bwd_preprocess(BATCH, H, total_q, N_CTX, ctx.max_seqlen_q, D_HEAD_V)(o, do, cu_seqlens_q)
        args = (BATCH, total_q, total_kv, N_CTX, H, ctx.max_seqlen_q, D_HEAD_QK, D_HEAD_V, ctx.causal, block_M, block_N)
        kernel_dkdv = flashattn_bwd_dkdv(*args, threads=threads, groups=groups)
        kernel_dq = flashattn_bwd_dq(*args, threads=threads, groups=groups)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        kernel_dkdv(q, k, v, do, lse, delta, cu_seqlens_q, cu_seqlens_k, dk, dv)
        kernel_dq(q, k, v, do, lse, delta, cu_seqlens_q, cu_seqlens_k, dq)
        dq = pad_input(dq, ctx.indices_q, BATCH, N_CTX)
        dk = pad_input(dk, ctx.indices_k, BATCH, N_CTX)
        dv = pad_input(dv, ctx.indices_k, BATCH, N_CTX)
        return dq, dk, dv, None, None, None, None, None, None, None, None


attention = _attention.apply


def main(
    BATCH: int = 1,
    H: int = 32,
    N_CTX: int = 256,
    D_HEAD_QK: int = 192,
    D_HEAD_V: int = 128,
    groups: int = 16,
    causal: bool = False,
):
    flops_per_qk = 2.0 * BATCH * H * N_CTX * N_CTX * D_HEAD_QK
    flops_per_v = 2.0 * BATCH * H * N_CTX * N_CTX * D_HEAD_V
    total_flops = 3 * flops_per_qk + 2 * flops_per_v
    if causal:
        total_flops *= 0.5
    device = get_current_device()
    head_kv = H // groups
    Q = torch.empty(BATCH, N_CTX, H, D_HEAD_QK, dtype=torch.half, device=device).normal_().requires_grad_()
    K = torch.empty(BATCH, N_CTX, head_kv, D_HEAD_QK, dtype=torch.half, device=device).normal_().requires_grad_()
    V = torch.empty(BATCH, N_CTX, head_kv, D_HEAD_V, dtype=torch.half, device=device).normal_().requires_grad_()
    dO = torch.empty(BATCH, N_CTX, H, D_HEAD_V, dtype=torch.half, device=device).normal_()
    padding_mask = generate_random_padding_mask(N_CTX, BATCH, device, mode="random")
    seqlens_q = padding_mask.sum(dim=-1, dtype=torch.int32)
    cu_seqlens_q = F.pad(torch.cumsum(seqlens_q, dim=0, dtype=torch.int32), (1, 0))
    max_seqlen_q = seqlens_q.max().item()
    # In training backward pass, seqlens_k should be the same as seqlens_q
    seqlens_k, cu_seqlens_k, max_seqlen_k = seqlens_q, cu_seqlens_q, max_seqlen_q

    O = attention(Q, K, V, seqlens_q, seqlens_k, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal, groups)
    O.backward(dO, retain_graph=True)
    dQ, Q.grad = Q.grad.clone(), None
    dK, K.grad = K.grad.clone(), None
    dV, V.grad = V.grad.clone(), None

    O_ref = ref_program(Q, K, V, padding_mask, causal, groups)
    O_ref.backward(dO, retain_graph=True)
    dQ_ref, Q.grad = Q.grad.clone(), None
    dK_ref, K.grad = K.grad.clone(), None
    dV_ref, V.grad = V.grad.clone(), None

    torch.testing.assert_close(O, O_ref.half(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dQ, dQ_ref.half(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dK, dK_ref.half(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(dV, dV_ref.half(), rtol=1e-2, atol=1e-2)
    print("All checks passed.✅")

    def run():
        O_ref.backward(dO, retain_graph=True)

    def run1():
        O.backward(dO, retain_graph=True)

    from tilelang.profiler import do_bench

    latency = do_bench(run, warmup=500)
    print("torch: {:.2f} ms".format(latency))
    print("torch: {:.2f} TFlops".format(total_flops / latency * 1e-9))
    latency = do_bench(run1, warmup=500)
    print("tilelang: {:.2f} ms".format(latency))
    print("tilelang: {:.2f} TFlops".format(total_flops / latency * 1e-9))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--h", type=int, default=32, help="Number of heads")
    parser.add_argument("--n_ctx", type=int, default=1024, help="Context size")
    parser.add_argument("--d_head_qk", type=int, default=192, help="Head dimension for Q/K")
    parser.add_argument("--d_head_v", type=int, default=128, help="Head dimension for V")
    parser.add_argument("--causal", action="store_true", help="Causal flag")
    parser.add_argument("--groups", type=int, default=16, help="groups")
    args = parser.parse_args()
    main(args.batch, args.h, args.n_ctx, args.d_head_qk, args.d_head_v, args.groups, args.causal)
