#!/usr/bin/env python3
"""A7 — Radiance-inspired Triton Flash Attention（QIR-BF16-1.2 S06 核心研究物）。

设计（对应 S02 普查迁移项 A01-A05）：
- 分块在线 softmax（A02）：fp32 统计（m_i/l_i）+ fp32 累加 —— 数值红线合规
- QK/PV 用 tl.dot（bf16 输入 → f32 累加，gfx1100 上编译为 wmma_f32_16x16x16_bf16 路径）
- 非因果（DiT 全注意力）；D=128 constexpr；无 dropout
- KV 主循环（A04 GPREV 思想的编译器自动版：Triton 软件流水）
- 无完整 Score 物化 —— 单块 O(BLOCK_M×BLOCK_N) 显存

数值语义：bf16 输入 QK^T（dot 内 f32 累加）→ fp32 softmax → bf16 P 与 V dot（f32 累加）
→ fp32 输出收窄一次。与 oracle（全程 fp32 统计）同统计量精度等级；差异源是 P 的 bf16 舍入
（flash 标准做法，孟总 F0 Triton FA 同类）——分级验证见 attn_probe。
"""
from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit
def _fa_fwd(
    Q, K, V, O,
    sm_scale,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    H, Q_len, KV_len,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_ptrs = Q + pid_h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=offs_m[:, None] < Q_len, other=0.0)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    for n0 in range(0, KV_len, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        k_ptrs = K + pid_h * stride_kh + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kd
        v_ptrs = V + pid_h * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        k = tl.load(k_ptrs, mask=offs_n[None, :] < KV_len, other=0.0)   # [D, BLOCK_N]
        v = tl.load(v_ptrs, mask=offs_n[:, None] < KV_len, other=0.0)   # [BLOCK_N, D]

        qk = tl.dot(q, k)                                               # f32 acc
        qk = qk * sm_scale
        qk = tl.where(offs_n[None, :] < KV_len, qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])                                 # fp32 统计
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.bfloat16), v, acc)                         # bf16 P × V，f32 acc

        m_i = m_new

    acc = acc / l_i[:, None]
    o_ptrs = O + pid_h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=offs_m[:, None] < Q_len)


def triton_fa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              BLOCK_M: int = 128, BLOCK_N: int = 64, num_warps: int = 8) -> torch.Tensor:
    """q/k/v: [B, H, L, D] bf16 contiguous（B=1）。返回 [B, H, Q, D] bf16。"""
    assert q.dtype == torch.bfloat16 and q.is_cuda
    B, H, Q_len, D = q.shape
    _, _, KV_len, _ = k.shape
    assert B == 1 and D == 128, "本轮支持 B=1, D=128（真实工作点）"
    o = torch.empty_like(q)
    grid = (triton.cdiv(Q_len, BLOCK_M), H)
    _fa_fwd[grid](
        q, k, v, o, 1.0 / (D ** 0.5),
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        H, Q_len, KV_len,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D,
        num_warps=num_warps, num_stages=2,
    )
    return o


if __name__ == "__main__":
    # 快速自检（小 Shape，开发用；正式验证走 attn_probe 协议）
    import sys
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from attn_reference import attn_chunked_ref, compare
    torch.manual_seed(0)
    q = torch.randn(1, 32, 512, 128).bfloat16().cuda()
    k = torch.randn(1, 32, 2048, 128).bfloat16().cuda()
    v = torch.randn(1, 32, 2048, 128).bfloat16().cuda()
    ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
    out = triton_fa(q, k, v)
    print(compare(out, ref))
    assert torch.isfinite(out.float()).all()
    print("TRITON_FA_SELFTEST_OK")
