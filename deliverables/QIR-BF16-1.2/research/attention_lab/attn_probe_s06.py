#!/usr/bin/env python3
"""E0005 — S06 第一批：attention 正确性 oracle 交叉验证 + 后端能力矩阵实测。

小 Shape（物化 ≤512MiB 判定内）：
  1) chunked fp32 oracle（kv_chunk=1024 分块）vs 自身不同块大小（求和次序稳定性）
  2) SDPA MATH bf16 vs oracle（产品等价路径的数值位置）
  3) 大尺度输入 softmax 稳定性（scale=1/sqrt(128)，±50 范围 q/k）
真实工作点（BDU1024cens / UPL1920 / RLG2752）：只测 oracle 的分块有界性（内存不越界），
  math 后端按门禁 REJECT_UNSAFE_FALLBACK 记录（不执行）。
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workload_replay"))
import bench_common as bc
from attn_reference import attn_chunked_ref, materialized_score_mib, sdpa_math_bounded, compare

OUT = Path.home() / "qir/bf16_12/evidence/attn_probe.jsonl"

def rec(**kw):
    kw.update({"schema": "qir-bf16-1.2-attn-probe/1", "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "platform": "WSL2-RX7900XTX-ROCm10.2", "data_grade": "D1"})
    with open(OUT, "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw, ensure_ascii=False))

def main() -> int:
    torch.manual_seed(42)
    B, H, D = 1, 32, 128
    fails = 0

    # 1) oracle 块尺寸稳定性（Q=512, KV=2048, fp32 统计）
    Q, KV = 512, 2048
    q = (torch.randn(B, H, Q, D) * 1.0).bfloat16().cuda()
    k = (torch.randn(B, H, KV, D) * 1.0).bfloat16().cuda()
    v = (torch.randn(B, H, KV, D) * 1.0).bfloat16().cuda()
    o_1024 = attn_chunked_ref(q, k, v, kv_chunk=1024)
    o_256 = attn_chunked_ref(q, k, v, kv_chunk=256)
    c = compare(o_1024, o_256)
    rec(test="oracle_chunk_stability", Q=Q, KV=KV, chunk=(1024, 256), **c)
    if c["rel_l2"] > 1e-5: fails += 1

    # 2) SDPA MATH bf16 vs oracle（该 shape 物化 256MiB fp32，门禁内）
    y = sdpa_math_bounded(q, k, v, bound_mib=512)
    c2 = compare(y, o_1024)
    rec(test="sdpa_math_vs_oracle", Q=Q, KV=KV, sdpa_dtype="bf16",
        mat_score_mib=materialized_score_mib(B, H, Q, KV), **c2)
    if c2["rel_l2"] > 5e-2 or c2["nan_inf"]: fails += 1

    # 3) 大尺度稳定性（q/k ±50）
    qe = (torch.rand(B, H, Q, D) * 100 - 50).bfloat16().cuda()
    ke = (torch.rand(B, H, KV, D) * 100 - 50).bfloat16().cuda()
    v2 = torch.randn(B, H, KV, D).bfloat16().cuda()
    oe = attn_chunked_ref(qe, ke, v2, kv_chunk=1024)
    ye = sdpa_math_bounded(qe, ke, v2, bound_mib=512)
    c3 = compare(ye, oe)
    rec(test="extreme_input_stability", range="±50", **c3)
    if c3["nan_inf"] or c3["rel_l2"] > 5e-2: fails += 1

    # 4) 真实工作点：math 后端门禁裁决（不执行）+ oracle 有界性验证（RLG2752）
    verdicts = []
    for name, Q_, KV_ in [("BDU1024cens", 4096, 4110), ("UPL1920", 8160, 9001),
                          ("BDAportrait", 12288, 12537), ("RLG2752", 16512, 18428)]:
        mib = materialized_score_mib(1, 32, Q_, KV_)
        verdicts.append({"wp": name, "Q": Q_, "KV": KV_, "mat_score_mib": mib,
                         "sdpa_math": "REJECT_UNSAFE_FALLBACK" if mib > 512 else "allowed"})
    rec(test="real_workpoint_gate", verdicts=verdicts)

    # RLG2752 oracle 有界运行（分块 1024；显存：q 32×16512×128×2B=135MB，同 k/v ≈151/151MB，
    # out fp32 1.08GB，分块内 score 32×16512×1024×4B=2.2GB —— 超单块？chunk 缩到 512：1.1GB。
    # 仍偏大 → chunk 256：553MB。可以。时间约数十秒。）
    Q_, KV_ = 16512, 18428
    q3 = torch.randn(B, H, Q_, D).bfloat16().cuda()
    k3 = torch.randn(B, H, KV_, D).bfloat16().cuda()
    v3 = torch.randn(B, H, KV_, D).bfloat16().cuda()
    free0 = bc.vram_free_mib()
    t0 = time.time()
    o3 = attn_chunked_ref(q3, k3, v3, kv_chunk=256)
    torch.cuda.synchronize()
    dt = time.time() - t0
    rec(test="oracle_bounded_RLG2752", Q=Q_, KV=KV_, kv_chunk=256,
        free_before_mib=round(free0), free_after_mib=round(bc.vram_free_mib(), 1),
        wall_s=round(dt, 1), nan_inf=int((~torch.isfinite(o3)).sum()))
    if not torch.isfinite(o3).all(): fails += 1
    del q3, k3, v3, o3
    torch.cuda.empty_cache()

    rec(test="summary", status="PASS" if fails == 0 else f"FAIL:{fails}")
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
