#!/usr/bin/env python3
"""F01.4 — A7 v2 产品 Guard 回归（CPU-only，GPU 全程不可见）。

覆盖：STRICT 配置一致性 / 各类拒绝 / 三模式 / PRODUCTION 门禁（记录+身份+工件哈希）/
回退与显式拒绝 / registry 注入移除 / release 脚本语法与安装-回滚。
内核启动路径以 mock 验证 Python 守卫逻辑（Triton 内核无法在 CPU 运行）。

用法: python3 test_a7_guards.py   (或经 run_product_regression.sh)
输出: 逐项 PASS/FAIL + tests/product/PRODUCT_GUARD_REGRESSION.json
"""
from __future__ import annotations
import os
# 必须在 import torch 之前隐藏 GPU（CPU-only 纪律）
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")

import hashlib, json, subprocess, sys, tempfile, time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PKG = HERE.parent.parent / "product" / "attention" / "a7_v2"
RELEASE = HERE.parent.parent / "release"
sys.path.insert(0, str(PKG))

RESULTS = []

def check(name, ok, detail=""):
    RESULTS.append({"test": name, "status": "PASS" if ok else "FAIL", "detail": str(detail)[:300]})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))

def cpu_qkv(H=32, L=512, KV=756):
    g = torch.Generator().manual_seed(7)
    mk = lambda n: (torch.randn(1, H, n, 128, generator=g) * 0.5).bfloat16()
    return mk(L), mk(KV), mk(KV)

def fb(q, k, v):
    return torch.zeros_like(q)

def main() -> int:
    os.environ.pop("QIR_A7V2_ENABLED", None)
    os.environ.pop("QIR_A7V2_MODE", None)
    os.environ.pop("QIR_A7V2_DEBUG", None)

    import dispatcher as disp
    from triton_fa_factorial import CELLS

    # ---------- 1) 配置一致性（F01.1）----------
    cfg = json.load(open(PKG / "a7_config.json", encoding="utf-8"))
    ok = True
    for vn, var in cfg["variants"].items():
        cell = CELLS.get(var["cell"])
        ok &= cell == (var["use_exp2"], var["mask_elim"], var["num_stages"])
    check("config_consistency_a7_config_vs_KERNEL_CELLS", ok,
          {vn: (v["cell"], CELLS.get(v["cell"])) for vn, v in cfg["variants"].items()})
    check("config_strict_is_T4_not_T6",
          cfg["variants"]["a7_v2_strict"]["cell"] == "T4"
          and cfg["variants"]["a7_v2_perf"]["cell"] == "T7"
          and cfg["variants"]["a7_v1"]["cell"] == "T0")
    # 所有包内 python 文件不得再把 T6 当 STRICT
    offenders = []
    for p in PKG.glob("*.py"):
        txt = p.read_text(encoding="utf-8")
        if "T6" in txt and "strict" in txt.lower():
            # 允许出现 T6 的地方必须同时出现 "不得/never/mislabel/banned/对照" 语义或位于 banned_cells 检查
            if 'CELLS["T6"]' in txt and "strict" in txt and "T4" not in txt:
                offenders.append(p.name)
    check("no_T6_as_strict_left_in_package_py", not offenders, offenders)
    man = json.load(open(PKG / "qualification_manifest.json", encoding="utf-8"))
    check("manifest_strict_is_T4", "T4" in man["variants"]["a7_v2_strict"]["cfg"]
          and "T6" not in man["variants"]["a7_v2_strict"]["cfg"].split("(")[0])

    # ---------- 2) 张量 Guard（CPU 张量触发 reason；内核不可达）----------
    q, k, v = cpu_qkv()
    os.environ["QIR_A7V2_ENABLED"] = "1"
    out, info = disp.dispatch_a7_v2(q, k, v, fallback=fb)
    check("cpu_tensor_falls_back_with_not_cuda", info["used"] == "fallback" and
          any("not_cuda" in r for r in info["reasons"]))
    q3 = q.squeeze(0)
    _, info = disp.dispatch_a7_v2(q3, k, v, fallback=fb)
    check("rank3_rejected", any("rank=3" in r for r in info["reasons"]))
    qf = q.float()
    _, info = disp.dispatch_a7_v2(qf, k, v, fallback=fb)
    check("wrong_dtype_rejected", any("dtype_not_bf16" in r for r in info["reasons"]))
    # 非连续 D 维：转置往返制造 stride(3)!=1
    k_nc = k.transpose(2, 3).contiguous().transpose(2, 3)
    _, info = disp.dispatch_a7_v2(q, k_nc, v, fallback=fb)
    check("noncontig_D_rejected", any("innermost_dim_not_contiguous" in r for r in info["reasons"]),
          info["reasons"])
    # 头几何不匹配
    k_h16 = k[:, :16]
    _, info = disp.dispatch_a7_v2(q, k_h16, v, fallback=fb)
    check("head_geometry_mismatch_rejected", any("head_geometry_mismatch" in r for r in info["reasons"]))
    # KV 不匹配
    v_short = v[:, :, :64]
    _, info = disp.dispatch_a7_v2(q, k, v_short, fallback=fb)
    check("kv_len_mismatch_rejected", any("kv_len_mismatch" in r for r in info["reasons"]))
    # 未知变体
    _, info = disp.dispatch_a7_v2(q, k, v, variant="a7_v3", fallback=fb)
    check("unknown_variant_rejected", any("unknown_variant" in r for r in info["reasons"]))
    # 未启用 → 回退
    os.environ["QIR_A7V2_ENABLED"] = "0"
    _, info = disp.dispatch_a7_v2(q, k, v, fallback=fb)
    check("default_off_falls_back", info["used"] == "fallback" and
          any("not_enabled" in r for r in info["reasons"]))
    # 无 fallback 且被拒 → 显式 RuntimeError
    try:
        disp.dispatch_a7_v2(q, k, v)
        check("rejected_without_fallback_raises", False)
    except RuntimeError as ex:
        check("rejected_without_fallback_raises", "rejected" in str(ex))
    # registry 注入已移除
    try:
        disp.dispatch_a7_v2(q, k, v, registry={"shapes": {"q512_kv756_h32_d128": {"qualification": "QUALIFIED_WSL2", "config": {}}}})
        check("registry_injection_removed", False)
    except TypeError:
        check("registry_injection_removed", True)
    os.environ["QIR_A7V2_ENABLED"] = "1"

    # ---------- 3) 模式与 PRODUCTION 门禁 ----------
    check("mode_default_research", disp.resolve_mode(None) == "RESEARCH")
    os.environ["QIR_A7V2_MODE"] = "production"
    check("mode_env_resolves_case_insensitive", disp.resolve_mode(None) == "PRODUCTION")
    os.environ["QIR_A7V2_MODE"] = "BOGUS"
    check("mode_invalid_falls_back_default", disp.resolve_mode(None) == "RESEARCH")
    os.environ["QIR_A7V2_MODE"] = "PRODUCTION"
    # PRODUCTION：无记录目录 → 回退且原因含 qualification_records
    _, info = disp.dispatch_a7_v2(q, k, v, variant="a7_v2_strict", fallback=fb)
    check("production_without_records_falls_back", info["used"] == "fallback" and
          any("qualification_records" in r for r in info["reasons"]), info["reasons"][:3])
    # PRODUCTION：perf 变体不被允许
    _, info = disp.dispatch_a7_v2(q, k, v, variant="a7_v2_perf", fallback=fb)
    check("production_perf_variant_not_allowed", any("variant_not_production_allowed" in r for r in info["reasons"]))
    # 纯函数：记录校验（真实包目录无记录 → MISSING）
    ok, recs = disp._production_records_ok()
    check("production_records_missing_by_default", not ok and all(x == "MISSING" for x in recs.values()), recs)
    # 纯函数：工件哈希（manifest 当前哈希与文件一致）
    hok, hmsg = disp._artifact_hash_ok(man)
    check("artifact_hash_matches_current_files", hok, hmsg)
    # 纯函数：篡改哈希被拒
    bad = dict(man); bad["artifact_hashes"] = dict(man["artifact_hashes"])
    bad["artifact_hashes"]["triton_fa_factorial.py"] = "0" * 64
    hok2, _ = disp._artifact_hash_ok(bad)
    check("artifact_hash_mismatch_rejected", not hok2)
    # 纯函数：环境身份（CPU-only 环境：GPU 被环境变量隐藏 → 不可验证 → 拒）
    iok, idp = disp._env_identity_ok(man)
    check("env_identity_requires_gpu", not iok and any("cuda_hidden_by_env" in x for x in idp), idp)
    # 伪造记录文件的哈希自校验（tempdir 内直接测纯逻辑：构造合法/非法记录）
    with tempfile.TemporaryDirectory() as td:
        rd = PKG / cfg["modes"]["production"]["records_dir"]
        rd.mkdir(exist_ok=True)
        try:
            payload = {"record_type": "native_linux", "status": "PASS", "data": "x"}
            shash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            (rd / "native_linux.json").write_text(json.dumps(
                {"record_type": "native_linux", "status": "PASS",
                 "self_sha256_payload": payload, "self_sha256": shash}))
            (rd / "numerical.json").write_text(json.dumps({"record_type": "numerical", "status": "PASS"}))
            ok2, recs2 = disp._production_records_ok()
            check("record_validation_accepts_valid_rejects_invalid",
                  (not ok2) and recs2.get("native_linux") == "OK" and recs2.get("numerical") != "OK", recs2)
        finally:
            import shutil
            shutil.rmtree(rd, ignore_errors=True)
    check("no_qualification_records_dir_left_behind", not (PKG / cfg["modes"]["production"]["records_dir"]).exists())
    os.environ.pop("QIR_A7V2_MODE", None)

    # ---------- 4) release 脚本：语法 + 安装/回滚（隔离根）----------
    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / "a7v2_install"
        env = dict(os.environ, QIR_A7V2_DEST=str(dest))
        r = subprocess.run(["bash", str(RELEASE / "install.sh")], env=env, capture_output=True, text=True)
        installed = dest.exists() and (dest / "dispatcher.py").exists() and (dest / "a7_config.json").exists()
        check("install_into_temp_root", r.returncode == 0 and installed, r.stderr[-200:])
        r = subprocess.run(["bash", str(RELEASE / "rollback.sh")], env=env, capture_output=True, text=True)
        check("rollback_removes_temp_root", r.returncode == 0 and not dest.exists(), r.stderr[-200:])
    syn = []
    for sh in list(RELEASE.glob("*.sh")) + list((RELEASE / "native_linux").glob("*.sh")):
        r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        if r.returncode != 0:
            syn.append((sh.name, r.stderr.strip()[:120]))
    check("release_scripts_bash_n_clean", not syn, syn)

    # ---------- 汇总 ----------
    npass = sum(1 for r in RESULTS if r["status"] == "PASS")
    out_json = {"schema": "qir-bf16-1.2-final/product-guard-regression/1",
                "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "env": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                        "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES", ""),
                        "torch": torch.__version__, "gpu_probe": "skipped (ROCm build inits HIP on is_available; env-hidden by design)"},
                "pass": npass, "fail": len(RESULTS) - npass, "results": RESULTS,
                "not_coverable_cpu_only": [
                    "kernel launch + numerical behaviour (needs GPU; covered by validate.py on target)",
                    "PRODUCTION env identity positive case (needs qualified GPU env)",
                    "performance / fallback latency characteristics",
                ]}
    p = HERE / "PRODUCT_GUARD_REGRESSION.json"
    p.write_text(json.dumps(out_json, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"== product guard regression: {npass}/{len(RESULTS)} PASS ==\n(json -> {p})")
    return 0 if npass == len(RESULTS) else 1

if __name__ == "__main__":
    sys.exit(main())
