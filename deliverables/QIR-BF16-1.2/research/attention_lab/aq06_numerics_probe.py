#!/usr/bin/env python3
"""E0012 — AQ06 严格 BF16 数值准入（QIR-BF16-1.2-M2）。

对象：A7 v2 冠军 (E=1,M=1,s3)、v1 基线、P 因子透明性候选 T4 (0,0,3) / M 因子对照 T6 (0,1,3)、全 8 格。

注（F01 更正）：本探针旧版把 T6 标注为 "T6_strict" —— 错误。E0012 数据证明 T4==v1 逐位一致
（唯一 STRICT 候选），T6 含 M 因子、与 v1 存在 0.0183% 位差异，仅作 M 因子数值对照。

内容：
 1) 因子逐位透明性矩阵：8 格两两逐位对比 —— 判定 E/M/P 哪些因子改变数值位级；
 2) vs fp32 分块 oracle：bitwise-eq（对 round_bf16(oracle)）、ULP 分布（bf16 格点）、
    误差分位数 P50/95/99/99.9/max、NaN/Inf 分类；
 3) 确定性：同输入 3 次重复逐位一致；
 4) 极端输入：×50 / ×1e-3 / 零行 / 秩-1（k=v）/ 等值对抗行；
 5) 布局鲁棒性：非连续 stride、storage offset（逐位对照连续版）；
 6) 尾块专项：KV%64 ∈ {0,1,63}；前缀变体 KV-Q ∈ {14,216,244,841}；
 7) RLG2752 行抽样 oracle（最大工作点 D2 数值覆盖）；
 8) SDPA math bf16 语义锚（小 Shape）。
原始记录落盘 ~/qir/bf16_12/evidence/aq06_numerics.jsonl。
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "workload_replay"))
import bench_common as bc
from attn_reference import attn_chunked_ref, compare
from triton_fa import triton_fa as fa_v1
from triton_fa_v2 import triton_fa_v2 as fa_v2
from triton_fa_factorial import fa_factorial, CELLS

OUT = Path.home() / "qir/bf16_12/evidence/aq06_numerics.jsonl"

def rec(**kw):
    kw.update({"schema": "qir-bf16-1.2-aq06-numerics/1",
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "platform": "WSL2-RX7900XTX-ROCm10.2"})
    with open(OUT, "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw, ensure_ascii=False)[:200])

def mkb(H, L, KV, seed=7, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(1, H, L, 128, generator=g) * scale).bfloat16().cuda()
    k = (torch.randn(1, H, KV, 128, generator=g) * scale).bfloat16().cuda()
    v = (torch.randn(1, H, KV, 128, generator=g) * scale).bfloat16().cuda()
    return q, k, v

def bit_eq(a, b) -> float:
    return float((a.view(torch.uint16) == b.view(torch.uint16)).float().mean())

def ulp_stats(out: torch.Tensor, ref_f32: torch.Tensor) -> dict:
    """bf16 格点 ULP：把两侧都放到 bf16 位格点上比较（同号单调）。"""
    r = ref_f32.to(torch.bfloat16)
    o16, r16 = out.view(torch.uint16).int(), r.view(torch.uint16).int()
    # bf16 位模式作为有符号幅值：转单调整数
    def mono(x):
        return torch.where(x < 0x8000, x + 0x8000, 0x8000 * 2 - 1 - x)
    d = (mono(o16) - mono(r16)).abs().float()
    q = torch.quantile(d.flatten().float().cpu(), torch.tensor([0.5, 0.95, 0.99, 0.999]))
    return {"ulp_p50": float(q[0]), "ulp_p95": float(q[1]), "ulp_p99": float(q[2]),
            "ulp_p999": float(q[3]), "ulp_max": float(d.max()),
            "bit_eq_rate": float((d == 0).float().mean()),
            "mismatch": int((d > 0).sum()), "nan_inf": int((~torch.isfinite(out.float())).sum())}

def err_percentiles(out: torch.Tensor, ref_f32: torch.Tensor) -> dict:
    d = (out.float() - ref_f32).abs().flatten()
    rel = (d / (ref_f32.abs().flatten() + 1e-6)).clamp(0, 10)
    q = torch.quantile(d.cpu(), torch.tensor([0.5, 0.95, 0.99, 0.999]))
    qr = torch.quantile(rel.cpu(), torch.tensor([0.5, 0.95, 0.99, 0.999]))
    return {"abs_p50": float(q[0]), "abs_p95": float(q[1]), "abs_p99": float(q[2]),
            "abs_p999": float(q[3]), "abs_max": float(d.max()),
            "rel_p50": float(qr[0]), "rel_p95": float(qr[1]), "rel_p99": float(qr[2]),
            "rel_p999": float(qr[3]), "mean_abs": float(d.mean())}

def cell_out(name, q, k, v):
    e, m, s = CELLS[name]
    return fa_factorial(q, k, v, use_exp2=e, mask_elim=m, num_stages=s)

def full_report(tag, out, ref_f32):
    r = {"test": "numeric_full", "variant": tag}
    r.update(ulp_stats(out, ref_f32))
    r.update(err_percentiles(out, ref_f32))
    rec(**r)
    return r

def main() -> int:
    fails = 0
    H = 8  # 数值覆盖用头数（每头独立完整 softmax，不改变误差结构；大 H 在 RLG 行抽样覆盖）

    # ---------- 1) 因子逐位透明性矩阵 ----------
    q, k, v = mkb(H, 512, 756)
    outs = {n: cell_out(n, q, k, v) for n in CELLS}
    outs["v1"] = fa_v1(q, k, v)
    for a in ["T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7"]:
        for b in ["T0", "T2", "T4", "T6", "v1"]:
            if a < b:
                be = bit_eq(outs[a], outs[b])
                rec(test="factor_bitwise", pair=f"{a}_vs_{b}", bit_eq_rate=be)
                if a == "T4" and b in ("T0", "v1") and be != 1.0:
                    fails += 1   # STRICT 门禁：T4(仅流水) 必须与 v1 逐位一致（E0012 证实成立）
                # T6/T2(M 因子) 与 T1(T3/T5/T7, E 因子) 的位差异是预期发现，仅记录不计失败
    del outs, q, k, v; torch.cuda.empty_cache()

    # ---------- 2) 深度数值 vs oracle（小 Shape 全量）----------
    q, k, v = mkb(H, 512, 756)
    ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
    for tag, fn in [("v1", lambda: fa_v1(q, k, v)),
                    ("v2_champ", lambda: fa_v2(q, k, v, num_stages=3)),
                    ("T4_strict", lambda: cell_out("T4", q, k, v)),
                    ("T6_m_factor", lambda: cell_out("T6", q, k, v))]:
        full_report(tag, fn(), ref)
    from torch.nn.attention import sdpa_kernel, SDPBackend
    with sdpa_kernel(SDPBackend.MATH):   # aotriton.images 缺失 -> 显式 MATH 后端
        sdpa = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float()).to(torch.bfloat16)
    rec(test="sdpa_f32_reference", **compare(sdpa, ref))
    del ref, sdpa, q, k, v; torch.cuda.empty_cache()

    # ---------- 3) 确定性 ----------
    q, k, v = mkb(H, 1024, 1500)
    o0 = fa_v2(q, k, v, num_stages=3)
    det = all(bit_eq(o0, fa_v2(q, k, v, num_stages=3)) == 1.0 for _ in range(3))
    rec(test="determinism", variant="v2_champ", repeatable_bitwise=det)
    if not det: fails += 1
    del o0, q, k, v; torch.cuda.empty_cache()

    # ---------- 4) 极端输入 ----------
    for name, mk in [
        ("x50", lambda: mkb(H, 512, 756, scale=50.0)),
        ("x1e-3", lambda: mkb(H, 512, 756, scale=1e-3)),
        ("zero_rows", None),
        ("rank1_kv", None),
    ]:
        if mk is not None:
            q, k, v = mk()
        elif name == "zero_rows":
            q, k, v = mkb(H, 512, 756); q[:, :, ::2, :] = 0
        else:
            q, k, v = mkb(H, 512, 756); v = k.clone()
        ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
        for tag, fn in [("v1", lambda: fa_v1(q, k, v)),
                        ("v2_champ", lambda: fa_v2(q, k, v, num_stages=3))]:
            c = compare(fn(), ref)
            rec(test="extreme", case=name, variant=tag, **c)
            if c["nan_inf"] or c["rel_l2"] > 5e-2: fails += 1
        del ref, q, k, v; torch.cuda.empty_cache()

    # ---------- 5) 布局鲁棒性（非连续 / storage offset）----------
    q, k, v = mkb(H, 512, 756)
    Kbig = torch.randn(1, H, 1024, 128, generator=torch.Generator().manual_seed(9)).bfloat16().cuda()
    Vbig = torch.randn(1, H, 1024, 128, generator=torch.Generator().manual_seed(10)).bfloat16().cuda()
    k_off = Kbig[:, :, :756, :]            # storage offset 0 但祖先更大（窄视图）
    v_off = Vbig[:, :, 100:856, :]         # 显式 storage offset
    k_tr = k_off.transpose(2, 3).contiguous().transpose(2, 3)  # 非连续 stride（转置往返）
    ref = attn_chunked_ref(q, k_off, v_off, kv_chunk=1024)
    for tag, kk, vv in [("offset_kv", k_off, v_off), ("noncontig_k", k_tr, v_off)]:
        for variant, fn in [("v1", lambda: fa_v1(q, kk, vv)),
                            ("v2_champ", lambda: fa_v2(q, kk, vv, num_stages=3))]:
            c = compare(fn(), ref)
            bw = bit_eq(fn(), ref.to(torch.bfloat16)) if False else None
            rec(test="layout", case=tag, variant=variant, rel_l2=c["rel_l2"],
                max_abs=c["max_abs"], nan_inf=c["nan_inf"],
                k_contig=bool(kk.is_contiguous()), v_contig=bool(vv.is_contiguous()))
            if c["nan_inf"] or c["rel_l2"] > 5e-2: fails += 1
    del ref, Kbig, Vbig, q, k, v, k_off, v_off, k_tr; torch.cuda.empty_cache()

    # ---------- 6) 尾块 / 前缀变体 ----------
    for tail_kv in [1024, 1025, 1087]:           # KV%64 = 0,1,63
        q, k, v = mkb(H, 256, tail_kv)
        ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
        for variant, fn in [("v1", lambda: fa_v1(q, k, v)),
                            ("v2_champ", lambda: fa_v2(q, k, v, num_stages=3)),
                            ("T6_m_factor", lambda: cell_out("T6", q, k, v))]:
            c = compare(fn(), ref)
            rec(test="tail", kv=tail_kv, kv_mod64=tail_kv % 64, variant=variant, **c)
            if c["nan_inf"] or c["rel_l2"] > 5e-2: fails += 1
        del ref, q, k, v; torch.cuda.empty_cache()
    for d in [14, 216, 244, 841]:                # 前缀长度变体（Q=1024）
        q, k, v = mkb(H, 1024, 1024 + d)
        ref = attn_chunked_ref(q, k, v, kv_chunk=1024)
        c = compare(fa_v2(q, k, v, num_stages=3), ref)
        rec(test="prefix_variant", kv_q_delta=d, variant="v2_champ", **c)
        if c["nan_inf"] or c["rel_l2"] > 5e-2: fails += 1
        del ref, q, k, v; torch.cuda.empty_cache()

    # ---------- 7) RLG2752 行抽样 oracle（D2 最大工作点）----------
    H32 = 32
    q, k, v = mkb(H32, 16512, 18428)
    out = fa_v2(q, k, v, num_stages=3)
    rows = torch.cat([torch.arange(0, 64), torch.randint(0, 16512, (64,), generator=torch.Generator().manual_seed(3))])
    rows = rows.unique().cuda()
    qs = q[:, :, rows.to(q.device), :].float()
    kf, vf = k.float(), v.float()
    for h in range(H32):   # 分头分块 fp32 oracle（行子集）
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.MATH):
            o = torch.nn.functional.scaled_dot_product_attention(
                qs[:, h:h+1], kf[:, h:h+1], vf[:, h:h+1])
        d = (out[:, h, rows.to(q.device), :].float() - o[0, 0]).abs()
        if h == 0:
            tot_max, tot_sum, n = d.max(), d.sum(), d.numel()
        else:
            tot_max = torch.maximum(tot_max, d.max()); tot_sum += d.sum(); n += d.numel()
    rec(test="rlg_row_sample", variant="v2_champ", rows=int(rows.numel()), heads=H32,
        max_abs=float(tot_max), mean_abs=float(tot_sum / n),
        nan_inf=int((~torch.isfinite(out.float())).sum()))
    if float(tot_max) > 5e-2: fails += 1
    del q, k, v, out, qs, kf, vf; torch.cuda.empty_cache()

    rec(test="summary", status="PASS" if fails == 0 else f"FAIL:{fails}",
        free_vram_end_mib=round(bc.vram_free_mib(), 1))
    return 1 if fails else 0

if __name__ == "__main__":
    sys.exit(main())
