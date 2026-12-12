#!/usr/bin/env python3
"""S06 — Attention 正确性 oracle 与合法后端探针。

attn_chunked_ref: 显存/宿主有界的分块精确参考（fp32 统计，逐 KV 块在线 softmax——
数学上等价于完整 softmax 的精确重排，误差仅浮点求和次序，无物化完整 Score）。

sdpa_math_bounded: torch SDPA MATH 后端，仅当物化上界 ≤ bound 时允许（小 Shape 探针）。

数值验证输出：rel_l2 / max_abs / softmax 稳定性（大尺度输入）/ NaN 分类。
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

def attn_chunked_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                     kv_chunk: int = 1024, scale: float | None = None) -> torch.Tensor:
    """q[B,H,Q,D] bf16/fp32, k/v[B,H,KV,D]。返回 fp32 精确参考输出（分块在线 softmax）。

    stats 全 fp32；softmax 权重在 fp32 域与 V(fp32 化) 相乘累加。
    """
    B, H, Q, D = q.shape
    _, _, KV, _ = k.shape
    s = scale if scale is not None else 1.0 / math.sqrt(D)
    qf = q.float()
    out = torch.zeros(B, H, Q, D, dtype=torch.float32, device=q.device)
    m_i = torch.full((B, H, Q, 1), -torch.inf, dtype=torch.float32, device=q.device)
    l_i = torch.zeros(B, H, Q, 1, dtype=torch.float32, device=q.device)
    for k0 in range(0, KV, kv_chunk):
        kf = k[:, :, k0:k0 + kv_chunk, :].float()
        vf = v[:, :, k0:k0 + kv_chunk, :].float()
        scores = (qf @ kf.transpose(-1, -2)) * s          # [B,H,Q,ck]
        m_new = torch.maximum(m_i, scores.amax(dim=-1, keepdim=True))
        p = torch.exp(scores - m_new)                      # fp32 在线 softmax
        corr = torch.exp(m_i - m_new)
        l_i = l_i * corr + p.sum(dim=-1, keepdim=True)
        out = out * corr + p @ vf
        m_i = m_new
    return out / l_i

def materialized_score_mib(B: int, H: int, Q: int, KV: int, bytes_: int = 4) -> int:
    return B * H * Q * KV * bytes_ // 2**20

def sdpa_math_bounded(q, k, v, bound_mib: int = 512, scale=None):
    """SDPA MATH 探针：物化上界超限即拒绝（返回 None）。"""
    B, H, Q, D = q.shape
    _, _, KV, _ = k.shape
    if materialized_score_mib(B, H, Q, KV) > bound_mib:
        return None
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v, scale=scale)

def compare(a: torch.Tensor, b: torch.Tensor) -> dict:
    d = (a.float() - b.float())
    return {"rel_l2": float(d.norm() / b.float().norm()),
            "max_abs": float(d.abs().max()),
            "nan_inf": int((~torch.isfinite(a.float())).sum())}
