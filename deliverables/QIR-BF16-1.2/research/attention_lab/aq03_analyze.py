#!/usr/bin/env python3
"""AQ03 跨进程统计聚合（QIR-BF16-1.2-M2）。CPU-only。

输入：~/qir/bf16_12/evidence/aq03_stat_p{1,2,3}.jsonl
输出：
  - A7_V2_REPRODUCIBILITY.csv（每进程/总体 P50/P95/mean/std/CV + 配对加速比 + 95%CI）
  - ATTENTION_PAIRED_BENCHMARK.jsonl（配对块记录）
统计口径：
  - 每进程每候选每工作点 = 40 样本（8 交错块 ×10；协议要求 ≥20，超出如实标注）；
  - 配对单位 = 块（10 样本均值），ABBA/BAAB 交错控时钟漂移；
  - 95%CI 用配对 t（块对 n=8/工作点/进程组，跨进程合并）。
"""
from __future__ import annotations
import json, math, statistics as st
from pathlib import Path

EV = Path.home() / "qir/bf16_12/evidence"
REP = Path("/mnt/c/Users/Rocm/Desktop/Meng/repo/deliverables/QIR-BF16-1.2/reports")

def load_procs():
    procs = {}
    for p in (1, 2, 3):
        f = EV / f"aq03_stat_p{p}.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in open(f)]
        procs[p] = rows
    return procs

def pct(xs, q):
    xs2 = sorted(xs)
    return xs2[min(len(xs2) - 1, math.ceil(q * len(xs2)) - 1)]

def main():
    procs = load_procs()
    out_rows = []
    paired_jsonl = open(REP / "ATTENTION_PAIRED_BENCHMARK.jsonl", "w")

    # 聚合 per (wp, cand): per-proc p50/p95, overall
    data = {}       # (wp, cand) -> {proc: [block_means]}
    samples = {}    # (wp, cand) -> [all raw]
    metas = {}
    for p, rows in procs.items():
        for r in rows:
            if r.get("test") == "proc_meta":
                metas[p] = r
            if r.get("test") == "block":
                key = (r["wp"], r["cand"])
                data.setdefault(key, {}).setdefault(p, []).append(st.fmean(r["samples"]))
                samples.setdefault(key, []).extend(r["samples"])

    wps = sorted({k[0] for k in data})
    hdr = ["wp", "cand", "procs", "n_samples", "p50", "p95", "mean", "std", "cv_pct"]
    lines = [",".join(hdr)]
    for wp in wps:
        for cand in ("A", "B"):
            key = (wp, cand)
            if key not in samples:
                continue
            xs = samples[key]
            lines.append(",".join(map(str, [
                wp, cand, len(data[key]), len(xs),
                round(pct(xs, 0.5), 3), round(pct(xs, 0.95), 3),
                round(st.fmean(xs), 3), round(st.pstdev(xs), 3),
                round(100 * st.pstdev(xs) / st.fmean(xs), 2)])))

        # 配对加速比（块均值配对：同进程同 wp 内 A/B 按块序配对——ABBA/BAAB 结构下块序对齐）
        ka, kb = (wp, "A"), (wp, "B")
        if ka in data and kb in data:
            pairs = []
            for p in set(data[ka]) & set(data[kb]):
                na, nb = data[ka][p], data[kb][p]
                for i in range(min(len(na), len(nb))):
                    pairs.append((na[i], nb[i], p))
                    paired_jsonl.write(json.dumps({
                        "wp": wp, "proc": p, "pair_i": i,
                        "A_block_mean_ms": round(na[i], 3), "B_block_mean_ms": round(nb[i], 3),
                        "speedup": round(na[i] / nb[i], 4)}) + "\n")
            if pairs:
                sp = [a / b for a, b, _ in pairs]
                m = st.fmean(sp)
                sd = st.stdev(sp) if len(sp) > 1 else 0.0
                n = len(sp)
                tcrit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
                         7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
                         13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120}.get(n, 2.0)
                ci = tcrit * sd / math.sqrt(n)
                lines.append(",".join(map(str, [
                    wp, "PAIRED(A/B)", n, n * 10,
                    round(pct(sp, 0.5), 4), round(pct(sp, 0.95), 4),
                    round(m, 4), round(sd, 4), round(100 * sd / m, 2)])))
                lines.append(f"{wp},CI95,{n},{n*10},{round(m-ci,4)},{round(m+ci,4)},t-paired blocks,proc-mixed,")
    paired_jsonl.close()
    (REP / "A7_V2_REPRODUCIBILITY.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\nproc metas:")
    for p, m in sorted(metas.items()):
        print(f"  p{p}: order={m['order']} import={m['import_wall_s']}s cache={m['triton_cache_dir']}")

if __name__ == "__main__":
    main()
