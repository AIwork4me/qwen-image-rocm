#!/usr/bin/env python3
"""QIR-BF16-1.2 Replay Harness 公共层（S03）。

在不加载完整模型的前提下，按 V2 Shape Registry 物化 D2 级真实 Shape/Layout Tensor，
提供 HIP Event 计时协议（S11.2）与数值参考计算。

纪律：
- 单进程单 GPU；形状间显式 free + empty_cache（远离危险域，规模有界）；
- 计时边界显式（warmup 后 event 对夹紧密循环）；统计样本完整落盘。
"""
from __future__ import annotations
import json, math, statistics as st, sys, time
from pathlib import Path
import torch

REGISTRY = Path(__file__).resolve().parent / "REAL_SHAPE_REGISTRY_V2.json"

def load_registry() -> dict:
    with open(REGISTRY) as f:
        return json.load(f)

def img_tokens(res: str) -> int:
    return load_registry()["resolutions"][res]["img_tokens"]

def gemm_shape(role: str, res: str, txt_tokens: int = 14) -> tuple[int, int, int]:
    reg = load_registry()
    for r in reg["gemm_roles"]:
        if r["role"] == role:
            rule = r["M_rule"]
            M = (img_tokens(res) if rule == "img_tokens"
                 else txt_tokens if "txt" in rule else 4 if rule.startswith("4") else int(rule))
            return M, r["N"], r["K"]
    raise KeyError(role)

def make_bf16_d2(M: int, N: int, K: int, seed: int = 1234, scale: float = 1.0):
    """D2：真实 shape/layout（row-major 连续 NT 布局），合成值（randn*scale）。

    权重按产品线性层分布近似（std ~ 1/sqrt(K) 量级由 scale 控制）。
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    a = (torch.randn(M, K, generator=g) * scale).to(torch.bfloat16).cuda()
    b = (torch.randn(N, K, generator=g) * (scale / math.sqrt(K))).to(torch.bfloat16).cuda()
    return a, b

def fp32_reference(a_bf16: torch.Tensor, b_bf16: torch.Tensor) -> torch.Tensor:
    return a_bf16.float() @ b_bf16.float().T

def numeric_report(c_bf16: torch.Tensor, ref_f32: torch.Tensor) -> dict:
    c32 = c_bf16.float()
    diff = (c32 - ref_f32)
    rel_l2 = float(diff.norm() / ref_f32.norm())
    return {"rel_l2": rel_l2,
            "max_abs": float(diff.abs().max()),
            "mean_abs": float(diff.abs().mean()),
            "nan_inf": int((~torch.isfinite(c32)).sum()),
            "dtype": "bf16", "ref": "gpu_fp32"}

def bench_fn(fn, warmup: int = 5, iters: int = 20) -> dict:
    """HIP Event 计时协议（S11.2）：warmup 后 event 对夹紧密循环。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples_ms = []
    for _ in range(iters):            # 每迭代独立 event 对：逐样本留档
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
        samples_ms.append(s.elapsed_time(e))
    return stats(samples_ms)

def stats(xs: list[float]) -> dict:
    xs2 = sorted(xs)
    n = len(xs)
    return {"n": n, "p50": xs2[n // 2], "mean": st.fmean(xs),
            "std": st.pstdev(xs), "min": min(xs), "max": max(xs),
            "p95": xs2[min(n - 1, math.ceil(0.95 * n) - 1)],
            "samples": [round(x, 6) for x in xs]}

def gemm_tflops(M: int, N: int, K: int, ms: float) -> float:
    return 2 * M * N * K / (ms / 1e3) / 1e12

def vram_free_mib() -> float:
    return torch.cuda.mem_get_info()[0] / 2**20

def result_record(exp: str, op: str, backend: str, shape: dict, timing: dict,
                  numeric: dict | None, extra: dict | None = None) -> dict:
    rec = {"schema": "qir-bf16-1.2-bench/1", "exp": exp, "op": op, "backend": backend,
           "shape": shape, "timing_ms": timing, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "data_grade": "D2", "platform": "WSL2-RX7900XTX-ROCm10.2"}
    if numeric:
        rec["numeric"] = numeric
    if extra:
        rec.update(extra)
    return rec

def append_jsonl(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def free_and_report(tags: list[str]):
    """形状切换之间的清退（有界规模下的常规纪律，非危险域操作）。"""
    for t in tags:
        del t
    torch.cuda.empty_cache()
    return round(vram_free_mib(), 1)
