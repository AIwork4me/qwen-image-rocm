#!/usr/bin/env python3
"""AQ04 三因子消融内核（QIR-BF16-1.2-M2）。

单内核承载三因子全部组合，因子以 constexpr 开关暴露：
  Factor E (USE_EXP2)   : exp2 技巧（log2e 折入 qk scale；softmax 用 exp2）
  Factor M (MASK_ELIM)  : 主循环免边界掩码（全 KV 块无 where；仅尾块掩码）
  Factor P (num_stages) : 软件流水（launch 参数 2=原始 / 3=流水）

语义锚定：
  (E=0, M=0) 逐步复刻 triton_fa.py v1 的算子顺序（同 load mask、同 where、tl.exp）
  (E=1, M=1) 逐步复刻 triton_fa_v2.py 的算子顺序（exp2、双循环、尾块掩码）
锚定单元（aq04_factorial_probe.py）用逐位对比验证本内核与 v1/v2 的忠实性。
数值语义不变：fp32 统计、bf16 P、f32 累加、单次收窄。
"""
from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit
def _fa_fact_fwd(
    Q, K, V, O,
    sm_scale, qk_scale_log2e,
    stride_qh, stride_qm,
    stride_kh, stride_kn,
    stride_vh, stride_vn,
    stride_oh, stride_om,
    Q_len, KV_len,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    USE_EXP2: tl.constexpr, MASK_ELIM: tl.constexpr,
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

    if MASK_ELIM:
        # ---- v2 语义：全块免掩码主循环 + 尾块掩码 ----
        KV_FULL: tl.constexpr = (KV_len // BLOCK_N) * BLOCK_N
        for n0 in range(0, KV_FULL, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            k = tl.load(K + pid_h * stride_kh + offs_n[None, :] * stride_kn + offs_d[:, None])  # [D,N]
            v = tl.load(V + pid_h * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :])  # [N,D]
            if USE_EXP2:
                qk = tl.dot(q, k) * qk_scale_log2e
                m_new = tl.maximum(m_i, tl.max(qk, 1))
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.math.exp2(qk - m_new[:, None])
            else:
                qk = tl.dot(q, k)
                qk = qk * sm_scale
                m_new = tl.maximum(m_i, tl.max(qk, 1))
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(tl.bfloat16), v, acc)
            m_i = m_new
        for n0 in range(KV_FULL, KV_len, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            nmask = offs_n < KV_len
            k = tl.load(K + pid_h * stride_kh + offs_n[None, :] * stride_kn + offs_d[:, None],
                        mask=nmask[None, :], other=0.0)
            v = tl.load(V + pid_h * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :],
                        mask=nmask[:, None], other=0.0)
            if USE_EXP2:
                qk = tl.dot(q, k) * qk_scale_log2e
            else:
                qk = tl.dot(q, k)
                qk = qk * sm_scale
            qk = tl.where(nmask[None, :], qk, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            if USE_EXP2:
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.math.exp2(qk - m_new[:, None])
            else:
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(tl.bfloat16), v, acc)
            m_i = m_new
    else:
        # ---- v1 语义：单循环全程掩码 ----
        for n0 in range(0, KV_len, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            k = tl.load(K + pid_h * stride_kh + offs_n[None, :] * stride_kn + offs_d[:, None],
                        mask=offs_n[None, :] < KV_len, other=0.0)   # [D, BLOCK_N]
            v = tl.load(V + pid_h * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :],
                        mask=offs_n[:, None] < KV_len, other=0.0)   # [BLOCK_N, D]
            qk = tl.dot(q, k)                                          # f32 acc
            if USE_EXP2:
                qk = qk * qk_scale_log2e
            else:
                qk = qk * sm_scale
            qk = tl.where(offs_n[None, :] < KV_len, qk, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            if USE_EXP2:
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.math.exp2(qk - m_new[:, None])
            else:
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            acc = tl.dot(p.to(tl.bfloat16), v, acc)                   # bf16 P × V，f32 acc
            m_i = m_new

    acc = acc / l_i[:, None]
    tl.store(O + pid_h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :],
             acc.to(O.dtype.element_ty), mask=offs_m[:, None] < Q_len)


def fa_factorial(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                 use_exp2: bool, mask_elim: bool,
                 BLOCK_M: int = 128, BLOCK_N: int = 64, num_warps: int = 8,
                 num_stages: int = 2) -> torch.Tensor:
    """q/k/v: [1, H, L, D] bf16。返回 [1, H, Q, D] bf16。

    布局约束（E0012/AQ06 发现）：内核按最内维 stride=1 寻址（offs_d 直接累加），
    q/k/v 的 D 维必须 stride==1（产品 (B,N,H,D)→(B,H,N,D) 转置天然满足）。
    D 维非连续输入会静默错算 —— 此处显式拒绝（v1 内核传 stride_kd 无此限制）。
    """
    assert q.dtype == torch.bfloat16 and q.is_cuda
    assert q.stride(3) == 1 and k.stride(3) == 1 and v.stride(3) == 1,         "a7 kernels require innermost-dim contiguous (stride_d==1); use .contiguous() or fallback"
    B, H, Q_len, D = q.shape
    _, _, KV_len, _ = k.shape
    assert B == 1 and D == 128
    o = torch.empty_like(q)
    import math
    log2e = math.log2(math.e)
    grid = (triton.cdiv(Q_len, BLOCK_M), H)
    _fa_fact_fwd[grid](
        q, k, v, o, 1.0 / (D ** 0.5), (1.0 / D ** 0.5) * log2e,
        q.stride(1), q.stride(2),
        k.stride(1), k.stride(2),
        v.stride(1), v.stride(2),
        o.stride(1), o.stride(2),
        Q_len, KV_len,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D,
        USE_EXP2=use_exp2, MASK_ELIM=mask_elim,
        num_warps=num_warps, num_stages=num_stages,
    )
    return o


# AQ04 8 格：T0..T7 = (E, M, P=stages)
CELLS = {
    "T0": (False, False, 2),   # = v1 精确语义锚
    "T1": (True,  False, 2),
    "T2": (False, True,  2),
    "T3": (True,  True,  2),   # = v2 stages=2 锚（E0008 "exp2+免掩码" 联合）
    "T4": (False, False, 3),
    "T5": (True,  False, 3),
    "T6": (False, True,  3),
    "T7": (True,  True,  3),   # = A7 v2 冠军锚
}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from attn_reference import attn_chunked_ref, compare
    torch.manual_seed(0)
    q = torch.randn(1, 32, 512, 128).bfloat16().cuda()
    k = torch.randn(1, 32, 2048, 128).bfloat16().cuda()
    v = torch.randn(1, 32, 2048, 128).bfloat16().cuda()
    ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
    for name, (e, m, s) in CELLS.items():
        out = fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s)
        print(name, compare(out, ref))
    print("FACTORIAL_SELFTEST_OK")
