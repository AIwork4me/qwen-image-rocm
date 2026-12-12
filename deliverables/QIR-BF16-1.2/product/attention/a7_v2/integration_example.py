#!/usr/bin/env python3
"""A7 v2 集成示例（PT02 最小侵入模式）：不改模型/API，dispatcher 插入 + 原路径回退。"""
import os
import torch

# 生产默认关闭（PT03）；孟总验收 Native Linux 后可按 manifest 开启
os.environ.setdefault("QIR_A7V2_ENABLED", "0")

from dispatcher import dispatch_a7_v2


def product_attention_original(q, k, v):
    """孟总现有 F0/产品 attention 路径的占位签名（集成时替换为真实调用）。"""
    # 实际产品中：return qwen_f0_attention(q, k, v, ...)
    return torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float()).to(q.dtype)


def attention_with_a7v2(q, k, v):
    """最小侵入插入点：qualified dispatcher 优先，未命中回退原产品路径。"""
    out, info = dispatch_a7_v2(q, k, v, variant="a7_v2_perf",
                               fallback=product_attention_original)
    # info["used"] in {"a7_v2_perf", "fallback", "rejected"} —— 可接入产品日志
    return out, info


if __name__ == "__main__":
    g = torch.Generator().manual_seed(7)
    q = torch.randn(1, 32, 512, 128, generator=g).bfloat16().cuda()
    k = torch.randn(1, 32, 756, 128, generator=g).bfloat16().cuda()
    v = torch.randn(1, 32, 756, 128, generator=g).bfloat16().cuda()
    out, info = attention_with_a7v2(q, k, v)
    print("used =", info["used"], "| reasons =", info["reasons"][:2] or "-")
    if info["config"]:
        print("config =", info["config"])
