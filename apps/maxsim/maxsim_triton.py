"""Fused Triton MaxSim kernel (fp16 tensor-core GEMM + per-doc max + per-query sum in the epilogue,
the (query-token x doc-token) similarity matrix never goes to HBM).

Requires power-of-two bucket lengths L (16/32/64/128; use --bucket pow2) because Triton block shapes
must be powers of two.  Each program keeps one 128-row query tile (4 queries x 32 tokens) and walks
TILES doc tiles of BLOCK_N tokens.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _maxsim_kernel(Q, D, Out, n_docs, n_q, stride_out,
                   L: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, TILES: tl.constexpr):
    pid_d = tl.program_id(0)
    pid_q = tl.program_id(1)
    DPT: tl.constexpr = BLOCK_N // L          # docs per tile
    QPB: tl.constexpr = BLOCK_M // 32         # queries per block
    offs_m = pid_q * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, 128)
    q = tl.load(Q + offs_m[:, None] * 128 + offs_k[None, :], mask=offs_m[:, None] < n_q * 32, other=0.0)
    out_q = pid_q * QPB + tl.arange(0, QPB)
    for t in range(TILES):
        tile = pid_d * TILES + t
        offs_n = tile * BLOCK_N + tl.arange(0, BLOCK_N)
        d = tl.load(D + offs_n[:, None] * 128 + offs_k[None, :], mask=offs_n[:, None] < n_docs * L, other=0.0)
        s = tl.dot(q, tl.trans(d))                                   # (BLOCK_M, BLOCK_N) fp32
        if DPT == 1:
            m1 = tl.max(s, axis=1)                                   # (BLOCK_M,)
            sc1 = tl.sum(tl.reshape(m1, (QPB, 32)), axis=1)          # (QPB,)
            tl.store(Out + out_q * stride_out + tile, sc1, mask=(out_q < n_q) & (tile < n_docs))
        else:
            m = tl.max(tl.reshape(s, (BLOCK_M, DPT, L)), axis=2)    # (BLOCK_M, DPT)
            sc = tl.sum(tl.reshape(m, (QPB, 32, DPT)), axis=1)      # (QPB, DPT)
            out_d = tile * DPT + tl.arange(0, DPT)
            tl.store(Out + out_q[:, None] * stride_out + out_d[None, :], sc,
                     mask=(out_q[:, None] < n_q) & (out_d[None, :] < n_docs))


def maxsim_scores_triton(Qb, seg, exact, BLOCK_N=None, TILES=8, num_warps=8, num_stages=3, BLOCK_M=256):
    B = Qb.shape[0]; n, L, _ = seg.shape
    BLOCK_N = BLOCK_N or max(L, 128)
    out = torch.empty(B, n, device=Qb.device, dtype=torch.float32)
    ntiles = triton.cdiv(n * L, BLOCK_N)
    grid = (triton.cdiv(ntiles, TILES), triton.cdiv(B * 32, BLOCK_M))
    _maxsim_kernel[grid](Qb, seg, out, n, B, out.stride(0), L=L, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                         TILES=TILES, num_warps=num_warps, num_stages=num_stages)
    if exact:
        return ((out + 32 * 128) * 0.5).round().to(torch.int32)
    return out
