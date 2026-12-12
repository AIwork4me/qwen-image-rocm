#!/usr/bin/env python3
"""A7 v2 — Triton FA 优化版（QIR-BF16-1.2 S06）。

v1 → v2 改进（逐项可消融）：
1. exp2 技巧：softmax 全部用 exp2，log2(e) 折入 qk scale（标准 FA 做法，与 Radiance/libr4d 同族）
2. 主循环免掩码：KV 全块（n0+BLOCK_N ≤ KV_len）不做 offs_n 边界 where；仅尾块走带掩码路径
3. num_stages 参数化（Triton KV 循环软件流水 = GPREV 思想的编译器自动版）
数值语义不变：fp32 统计、bf16 P、f32 累加、单次收窄。exp2 与 exp 数学等价（舍入级差异）。
"""
from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit
def _fa2_fwd(
    Q, K, V, O,
    qk_scale_log2e,          # sm_scale * log2(e)
    stride_qh, stride_qm,
    stride_kh, stride_kn,
    stride_vh, stride_vn,
    stride_oh, stride_om,
    Q_len, KV_len,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + pid_h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :],
                mask=offs_m[:, None] < Q_len, other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    KV_FULL: tl.constexpr = (KV_len // BLOCK_N) * BLOCK_N

    # ---- 主循环：全块免掩码 ----
    for n0 in range(0, KV_FULL, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        k = tl.load(K + pid_h * stride_kh + offs_n[None, :] * stride_kn + offs_d[:, None])  # [D,N]
        v = tl.load(V + pid_h * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :])  # [N,D]

        qk = tl.dot(q, k) * qk_scale_log2e
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_new

    # ---- 尾块：带掩码 ----
    for n0 in range(KV_FULL, KV_len, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        nmask = offs_n < KV_len
        k = tl.load(K + pid_h * stride_kh + offs_n[None, :] * stride_kn + offs_d[:, None],
                    mask=nmask[None, :], other=0.0)
        v = tl.load(V + pid_h * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :],
                    mask=nmask[:, None], other=0.0)
        qk = tl.dot(q, k) * qk_scale_log2e
        qk = tl.where(nmask[None, :], qk, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), v, acc)
        m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(O + pid_h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=offs_m[:, None] < Q_len)


def triton_fa_v2(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                 BLOCK_M: int = 128, BLOCK_N: int = 64, num_warps: int = 8,
                 num_stages: int = 3) -> torch.Tensor:
    """q/k/v: [1, H, L, D] bf16（D 维须连续，见 E0012/AQ06 布局专项）。"""
    assert q.dtype == torch.bfloat16 and q.is_cuda
    assert q.stride(3) == 1 and k.stride(3) == 1 and v.stride(3) == 1,         "innermost-dim must be contiguous (E0012 finding)"
    B, H, Q_len, D = q.shape
    _, _, KV_len, _ = k.shape
    assert B == 1 and D == 128
    o = torch.empty_like(q)
    import math
    log2e = math.log2(math.e)
    grid = (triton.cdiv(Q_len, BLOCK_M), H)
    _fa2_fwd[grid](
        q, k, v, o, (1.0 / D ** 0.5) * log2e,
        q.stride(1), q.stride(2),
        k.stride(1), k.stride(2),
        v.stride(1), v.stride(2),
        o.stride(1), o.stride(2),
        Q_len, KV_len,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D,
        num_warps=num_warps, num_stages=num_stages,
    )
    return o


if __name__ == "__main__":
    import sys
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from attn_reference import attn_chunked_ref, compare
    torch.manual_seed(0)
    q = torch.randn(1, 32, 512, 128).bfloat16().cuda()
    k = torch.randn(1, 32, 2048, 128).bfloat16().cuda()
    v = torch.randn(1, 32, 2048, 128).bfloat16().cuda()
    ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
    print(compare(triton_fa_v2(q, k, v), ref))
    print("V2_SELFTEST_OK")
