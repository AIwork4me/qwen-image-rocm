#!/usr/bin/env python3
"""E0011 — AQ05 RDNA3 编译器与资源悬崖分析（QIR-BF16-1.2-M2）。纯编译，不执行内核。

矩阵：
  因子格 (E,M) × num_stages ∈ {1,2,3,4,5} —— 资源曲线与 stages=4 悬崖的静态证据；
  (E=1,M=1,s=3) × {BM}×{BN} tile 扫描 —— AQ08 注册表资源列。
每特化采集：VGPR(n_regs)、Spill(n_spills)、LDS(metadata.shared)、asm 全层级文本
（ttir/ttgir/llir/...）与 hsaco 二进制（供 llvm-objdump ISA 反汇编）。

注意：全部指标来自编译产物 = STATIC_RESOURCE_ESTIMATE，非 GPU Hardware Counter。
stages=4 仅编译不运行（任务书 §3.2：禁止重跑，静态分析闭环）。
"""
from __future__ import annotations
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import torch
import triton

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from triton_fa_factorial import _fa_fact_fwd
from triton_fa import _fa_fwd
from triton_fa_v2 import _fa2_fwd

OUT = Path.home() / "qir/bf16_12/evidence/aq05_compile.jsonl"
DUMP = Path.home() / "qir/bf16_12/evidence/aq05_artifacts"
DUMP.mkdir(parents=True, exist_ok=True)
OBJDUMP = Path("/opt/rocm/llvm/bin/llvm-objdump")

def rec(**kw):
    kw.update({"schema": "qir-bf16-1.2-aq05-compile/1",
               "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "platform": "WSL2-RX7900XTX-ROCm10.2-static"})
    with open(OUT, "a") as f:
        f.write(json.dumps(kw) + "\n")
    print(json.dumps(kw, ensure_ascii=False)[:180])

def compile_factorial(e, m, s, bm=128, bn=64, nw=8):
    """warmup = 只编译不执行。"""
    q = torch.empty(1, 2, 64, 128, dtype=torch.bfloat16, device="cuda")
    k = torch.empty(1, 2, 128, 128, dtype=torch.bfloat16, device="cuda")
    o = torch.empty_like(q)
    import math
    log2e = math.log2(math.e)
    ck = _fa_fact_fwd.warmup(
        q, k, k, o, 0.088, 0.088 * log2e,
        q.stride(1), q.stride(2), k.stride(1), k.stride(2),
        k.stride(1), k.stride(2), o.stride(1), o.stride(2),
        64, 128,
        BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=128,
        USE_EXP2=e, MASK_ELIM=m,
        num_warps=nw, num_stages=s,
        grid=(1, 2),
    )
    return ck

def collect(ck, tag) -> dict:
    ck._init_handles()  # 装载二进制（不执行）
    md = ck.metadata
    asm = ck.asm if isinstance(ck.asm, dict) else {}
    entry = {
        "tag": tag,
        "n_regs_vgpr": getattr(ck, "n_regs", None),
        "n_spills": getattr(ck, "n_spills", None),
        "lds_bytes": getattr(md, "shared", None),
        "num_warps": getattr(md, "num_warps", None),
        "num_stages": getattr(md, "num_stages", None),
        "asm_keys": sorted(asm.keys()) if asm else [],
        "STATIC_RESOURCE_ESTIMATE": True,
    }
    # 文本层 dump
    for key in ("ttir", "ttgir", "llir"):
        if key in asm:
            (DUMP / f"{tag}.{key}").write_text(asm[key] if isinstance(asm[key], str) else str(asm[key]))
    # hsaco dump + 可选 ISA 反汇编
    h = asm.get("hsaco") or asm.get("cubin")
    isa_text = None
    if h:
        hp = DUMP / f"{tag}.hsaco"
        hp.write_bytes(h if isinstance(h, (bytes, bytearray)) else bytes(h))
        if OBJDUMP.exists():
            try:
                r = subprocess.run([str(OBJDUMP), "-d", "--no-show-raw-insn", str(hp)],
                                   capture_output=True, text=True, timeout=120)
                if r.returncode == 0 and r.stdout:
                    isa_text = r.stdout
                    (DUMP / f"{tag}.isa").write_text(isa_text)
            except Exception as ex:
                entry["objdump_error"] = str(ex)[:120]
    if isa_text:
        counts = {}
        for ln in isa_text.splitlines():
            t = ln.strip().split("\t")
            if len(t) >= 2 and t[-2].startswith(("v_", "s_", "ds_", "global_", "buffer_", "flat_")):
                op = t[-2]
                counts[op] = counts.get(op, 0) + 1
        entry["isa_op_counts_top"] = dict(sorted(counts.items(), key=lambda x: -x[1])[:25])
        entry["isa_total_instr"] = sum(counts.values())
        for probe in ("v_exp_f32", "v_mul_f32", "v_wmma_f32_16x16x16_bf16_w32",
                      "v_maxnum_f32", "v_cndmask_b32", "s_barrier", "s_waitcnt",
                      "global_load_dwordx4", "ds_read_b128", "ds_write_b128"):
            entry[f"isa_{probe}"] = counts.get(probe, 0)
    return entry

def main() -> int:
    import triton as _t
    rec(test="meta", triton=_t.__version__, torch=torch.__version__,
        note="compile-only, STATIC_RESOURCE_ESTIMATE, stages=4 not executed")

    # 1) 因子 × stages 资源曲线
    for (e, m) in [(False, False), (True, False), (False, True), (True, True)]:
        for s in (1, 2, 3, 4, 5):
            tag = f"fact_E{int(e)}_M{int(m)}_s{s}"
            try:
                t0 = time.perf_counter()
                ck = compile_factorial(e, m, s)
                dt = time.perf_counter() - t0
                entry = collect(ck, tag)
                entry["compile_s"] = round(dt, 2)
                rec(test="kernel_resource", **entry)
            except Exception as ex:
                rec(test="kernel_resource", tag=tag, error=str(ex)[:200])

    # 2) 冠军路径 tile 扫描（AQ08 资源列）
    for bm in (64, 128, 256):
        for bn in (32, 64, 128):
            for nw in (4, 8):
                tag = f"tile_bm{bm}_bn{bn}_w{nw}_s3"
                try:
                    ck = compile_factorial(True, True, 3, bm=bm, bn=bn, nw=nw)
                    rec(test="kernel_resource", **collect(ck, tag))
                except Exception as ex:
                    rec(test="kernel_resource", tag=tag, error=str(ex)[:200])

    rec(test="summary", status="DONE", artifacts_dir=str(DUMP))
    return 0

if __name__ == "__main__":
    sys.exit(main())
