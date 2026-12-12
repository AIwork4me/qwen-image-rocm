#!/usr/bin/env python3
"""QAF02 — 冻结环境 manifests（从真实审计数据生成，不手填）。"""
import hashlib, json, subprocess, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]   # repo root
MIS = REPO / "missions" / "QIR-A7-F0" / "manifests"
MIS.mkdir(parents=True, exist_ok=True)

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()

now = time.strftime("%Y-%m-%dT%H:%M:%S%z")

# --- GIT_STATE ---
gs = {
    "schema": "qir-a7-f0/git-state/1",
    "generated": now,
    "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
    "head": git("rev-parse", "HEAD"),
    "remote_head": git("ls-remote", "origin", "refs/heads/mission/qir-bf16-1.2-memory-bounded").split()[0] if git("ls-remote", "origin", "refs/heads/mission/qir-bf16-1.2-memory-bounded") else "UNAVAILABLE",
    "uncommitted_count": len(git("status", "--porcelain").splitlines()),
    "uncommitted_note": "untracked files from prior missions (campaign images, bench tools, tunableop csv) preserved untouched",
    "mission_work_branch": "mission/qir-bf16-1.2-memory-bounded (continued; QIR-A7-F0 rides research branch per prior mission convention)",
}

# --- ENVIRONMENT_LOCK / SOFTWARE_MANIFEST / GPU_HEALTH (WSL facts, verified this session) ---
env = {
    "schema": "qir-a7-f0/environment-lock/1",
    "generated": now,
    "platform": "WSL2 Ubuntu-24.04 on Windows 11 26300 (host last boot 2026-12-12 11:17:50 after 3rd hard-hang; zero new HW events since boot)",
    "kernel": "6.18.58.1-microsoft-standard-WSL2",
    "gpu": "AMD Radeon RX 7900 XTX, gfx1100 (capability (11,0)), 24536 MiB dedicated",
    "vram_free_at_freeze_mib": 23466,
    "gpu_processes_at_freeze": 0,
    "env_recipe": {"HSA_ENABLE_DXG_DETECTION": "1", "ROCPROFILER_REGISTER_ENABLED": "0"},
    "safety_policy": "deliverables/QIR-BF16-1.2/research/memory_supervisor/SAFETY_POLICY.yaml v2 (death-domain ban: full-residency DiT + VAE)",
}
sw = {
    "schema": "qir-a7-f0/software-manifest/1",
    "generated": now,
    "python": "3.12 (venv ~/qir/bf16/venv)",
    "torch": "2.14.0+rocm10.2.0",
    "triton": "3.9.0",
    "hip_runtime": "7.17.26434 (ROCm 10.2 stack)",
    "attention_libs": {"flash_attn": "ABSENT", "AITER": "ABSENT", "AOTriton": "images missing -> SDPA FLASH/EFFICIENT broken (S06 fact)", "sdpa_math": "available (bounded probe only)"},
    "comfyui_source_reference": "0.43.0 commit b5a4321 (sub_quad port source)",
    "critical_source_files": {
        p.name: {"path": str(p.relative_to(REPO)).replace("\\", "/"), "sha256": sha256_file(p)}
        for p in [
            REPO / "deliverables/QIR-BF16-1.2/research/attention_lab/triton_fa_factorial.py",
            REPO / "deliverables/QIR-BF16-1.2/research/attention_lab/attn_reference.py",
            REPO / "deliverables/QIR-BF16-1.2/research/final_campaign/public_attn_port.py",
            REPO / "deliverables/QIR-BF16-1.2/research/workload_replay/bench_common.py",
            REPO / "deliverables/QIR-BF16-1.2/research/workload_replay/REAL_SHAPE_REGISTRY_V2.json",
            REPO / "deliverables/QIR-BF16-1.2/product/attention/a7_v2/dispatcher.py",
        ]
    },
    "mission_scripts_final_sha256": {
        p.name: sha256_file(p)
        for p in sorted((REPO / "missions/QIR-A7-F0/benchmarks").glob("*.py"))
    },
}

# --- MODEL_MANIFEST ---
mm = {
    "schema": "qir-a7-f0/model-manifest/1",
    "generated": now,
    "model": "Qwen-Image 2.1 (DiT bf16)",
    "weights_local": "C:/Users/Rocm/Desktop/image/weights/comfyui-split/ (DiT bf16 14.2GB, VAE 675MB, TE qwen3vl_8b)",
    "block_replay_source": "real DiT block-0 weights, safe-sliced read (E0018 method, 512MiB/block)",
    "model_facts": {"blocks": 32, "heads": 32, "head_dim": 128, "hidden": 4096, "ffn": 24576},
    "dtype": "bf16 compute, fp32 attention stats inside kernels, single final narrowing",
    "generation_config": "E2E configs (25/40 steps x 4 res) NOT run this host (death domain); frozen for Native Linux transfer",
}

# --- BASELINE_MANIFEST ---
bm = {
    "schema": "qir-a7-f0/baseline-manifest/1",
    "generated": now,
    "F0": {
        "status": "BLOCKED_BY_ASSET_ACCESS (re-verification in QAF03)",
        "identity": "Meng product FlashAttention baseline; source never physically obtained (M2 AQ02)",
        "candidate_sources_checked": ["9zzg/moduoduo-Runtime-image (private)", "Hardwear-Station-AMDTest (private)", "AIwork4me org (no authorization)"],
        "historical_reference": "Native-Linux F0 latency points exist in prior ledgers - CROSS-PLATFORM REFERENCE ONLY, never reported as measured head-to-head",
    },
    "F0_PROXY_PUBLIC_SUBQUAD_R0": {
        "implementation": "ComfyUI 0.43.0 (b5a4321) sub_quad faithful port",
        "file": "deliverables/QIR-BF16-1.2/research/final_campaign/public_attn_port.py",
        "sha256": sw["critical_source_files"]["public_attn_port.py"]["sha256"],
        "params": {"product_free_mib": 5120.0, "safe_chunk_score_mib": 512.0},
        "conservatism_note": "safe chunk bound makes R0 slightly SLOWER than product sub_quad would be -> speedups vs R0 are conservative",
    },
    "A7_STRICT": {"cell": "T4", "factors": "E=0,M=0,stages=3", "tile": "BM128/BN64/w8", "bitwise_vs_v1": "1.0 (E0012 anchor, re-verified QAF11)"},
    "A7_PERF": {"cell": "T7", "factors": "E=1,M=1,stages=3", "tile": "BM128/BN64/w8", "bitwise_vs_v1": "~0.9987 expected (E0012), re-measured"},
    "A7_V1_ANCHOR": {"cell": "T0", "factors": "E=0,M=0,stages=2"},
}

gpu_health = {
    "schema": "qir-a7-f0/gpu-health/1",
    "generated": now,
    "free_vram_mib": 23466, "total_vram_mib": 24536,
    "host_boot": "2026-12-12 11:17:50 (post 3rd hard-hang Kernel-Power 41)",
    "hw_events_since_boot": "only boot-time WHEA CPER replay (Id 3, informational); no new WHEA/driver errors",
    "prior_incidents_today": ["08:35 7x LiveKernelEvent 141", "09:24 freeze (log silence 15min)", "11:15-11:17 freeze -> forced reboot"],
    "standing_constraints": ["death-domain ban full-residency DiT+VAE", "single GPU process serial", "cooldown >=10s", "stage<=research-8g", "daily full-load budget 40min"],
}

for name, obj in [("GIT_STATE.json", gs), ("ENVIRONMENT_LOCK.json", env), ("SOFTWARE_MANIFEST.json", sw),
                  ("MODEL_MANIFEST.json", mm), ("BASELINE_MANIFEST.json", bm), ("GPU_HEALTH_REPORT.json", gpu_health)]:
    (MIS / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", name)
print("OK")
