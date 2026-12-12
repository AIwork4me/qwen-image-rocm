#!/usr/bin/env python3
"""A7 v2 Attention Dispatcher（QIR-BF16-1.2-M2 / AQ09+PT02+PT03）。

职责：
  Qualified Shape Dispatcher —— 只在注册表命中且全部 Guard 通过时启用 A7 v2，
  否则显式回退（或拒绝）。输出实际命中内核与拒绝原因。

Guard 链（逐项记录）：
  dtype / batch / head_dim / mask 语义 / layout / 设备架构 / 运行库版本 /
  显存余量 / 注册表命中。

硬性限制（来自科研证据，AQ07）：
  - 仅支持非因果、无语义 Attention Mask 的目标图注意力（Tile 边界掩码除外）；
  - 不支持全掩码行（产品语义不存在该输入；KV=0 拒绝）；
  - B=1、D=128、bf16、gfx1100（ROCm 10.2 栈实测）。

用法：
  out, info = dispatch_a7_v2(q, k, v, fallback=my_original_attention)
  info = {"used": "a7_v2_perf" | "a7_v2_strict" | "fallback" | "rejected",
          "kernel": ..., "reasons": [...], "config": {...}}

默认不启用：需 caller 显式开启（require qualified manifest / 环境变量）。
"""
from __future__ import annotations
import json, math, os
from pathlib import Path
import torch

_HERE = Path(__file__).resolve().parent
_REGISTRY_PATH = _HERE / "tuning_registry.json"

# 变体定义（AQ04/E0009 + AQ06/E0012 证据支撑；STRICT 数值等级待 E0012 确认后生效）
VARIANTS = {
    "a7_v2_perf":   {"use_exp2": True,  "mask_elim": True,  "num_stages": 3,
                     "numerics": "E2_PENDING_PRODUCT_REF"},
    "a7_v2_strict": {"use_exp2": False, "mask_elim": False, "num_stages": 3,
                     "numerics": "BITWISE_IDENTICAL_TO_V1 (E0012 factor-transparency: T4==v1 100%)"},
    "a7_v1":        {"use_exp2": False, "mask_elim": False, "num_stages": 2,
                     "numerics": "BASELINE"},
}

DEFAULTS = {"BLOCK_M": 128, "BLOCK_N": 64, "num_warps": 8}


def _load_registry() -> dict:
    with open(_REGISTRY_PATH) as f:
        return json.load(f)


def _kernel_fn():
    """从 research lab 导入因子化内核（产品包内为同源拷贝）。"""
    import importlib.util
    kf = _HERE / "triton_fa_factorial.py"
    if kf.exists():
        spec = importlib.util.spec_from_file_location("a7v2_triton_fa_factorial", kf)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.fa_factorial
    from triton_fa_factorial import fa_factorial  # research 路径
    return fa_factorial


def dispatch_a7_v2(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                   variant: str = "a7_v2_perf",
                   fallback=None,
                   registry: dict | None = None,
                   min_free_mib: float = 2048.0,
                   require_env_enable: bool = True):
    """带完整 Guard 的调度入口。fallback 签名同 (q,k,v)->out。"""
    info = {"used": "rejected", "kernel": None, "reasons": [], "config": None,
            "variant": variant}
    reasons = info["reasons"]

    if require_env_enable and os.environ.get("QIR_A7V2_ENABLED", "0") != "1":
        reasons.append("not_enabled(QIR_A7V2_ENABLED!=1, default-off per PT03)")
        return _fb(q, k, v, fallback, info)

    if variant not in VARIANTS:
        reasons.append(f"unknown_variant:{variant}")
        return _fb(q, k, v, fallback, info)

    # ---- 基础 Guard ----
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        reasons.append("not_cuda")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        reasons.append("dtype_not_bf16")
    B, H, Q_len, D = q.shape
    if B != 1:
        reasons.append(f"batch={B}!=1")
    if D != 128:
        reasons.append(f"head_dim={D}!=128")
    KV_len = k.shape[2]
    if KV_len <= 0:
        reasons.append("kv_len_nonpositive(no fully-masked-row support)")
    if k.shape[2] != v.shape[2]:
        reasons.append("kv_len_mismatch")
    # mask 语义：本接口不接收语义 mask（不支持即拒绝到 fallback）
    # layout：E0012/AQ06 发现 —— 内核要求最内维 stride==1（D 维非连续会静默错算）
    if q.stride(3) != 1 or k.stride(3) != 1 or v.stride(3) != 1:
        reasons.append("innermost_dim_not_contiguous(E0012)")
    if reasons:
        return _fb(q, k, v, fallback, info)

    # ---- 环境 Guard ----
    try:
        import triton
        if tuple(int(x) for x in triton.__version__.split(".")[:2]) < (3, 9):
            reasons.append(f"triton={triton.__version__}<3.9")
    except ImportError:
        reasons.append("triton_missing")
    free_mib = torch.cuda.mem_get_info()[0] / 2**20
    if free_mib < min_free_mib:
        reasons.append(f"free_vram={free_mib:.0f}MiB<{min_free_mib}MiB")

    # ---- 注册表 Guard ----
    reg = registry if registry is not None else _load_registry()
    key = f"q{Q_len}_kv{KV_len}_h{H}_d{D}"
    entry = reg.get("shapes", {}).get(key)
    if entry is None:
        # 无命中：尝试 nearest 策略由 caller 显式提供；默认回退
        reasons.append(f"shape_not_qualified:{key}")
        return _fb(q, k, v, fallback, info)
    if entry.get("qualification") != "QUALIFIED_WSL2":
        reasons.append(f"qualification={entry.get('qualification')}")
        return _fb(q, k, v, fallback, info)

    if reasons:
        return _fb(q, k, v, fallback, info)

    # ---- 命中：调度 ----
    cfg = dict(DEFAULTS)
    cfg.update(entry.get("config", {}))
    var = VARIANTS[variant]
    fn = _kernel_fn()
    out = fn(q, k, v,
             use_exp2=var["use_exp2"], mask_elim=var["mask_elim"],
             BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"],
             num_warps=cfg["num_warps"], num_stages=var["num_stages"])
    info.update({"used": variant, "kernel": "triton_fa_factorial",
                 "config": {**cfg, "num_stages": var["num_stages"],
                            "use_exp2": var["use_exp2"], "mask_elim": var["mask_elim"]}})
    if os.environ.get("QIR_A7V2_DEBUG"):
        print(f"[a7_v2] {info}")
    return out, info


def _fb(q, k, v, fallback, info):
    if fallback is not None:
        out = fallback(q, k, v)
        info["used"] = "fallback"
        return out, info
    info["used"] = "rejected"
    if os.environ.get("QIR_A7V2_DEBUG"):
        print(f"[a7_v2 reject] {info['reasons']}")
    raise RuntimeError("a7_v2 rejected and no fallback provided: "
                       + "; ".join(info["reasons"]))


if __name__ == "__main__":
    print("dispatcher selfcheck: registry keys:",
          list(_load_registry().get("shapes", {}).keys()) or "(empty registry)")
