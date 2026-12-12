#!/usr/bin/env python3
"""S01.5 — CPU-only 故障注入全表验证（任务书 §8.5）。不占用 GPU。

通过注入假探针（FakeProbes）在临时账本目录上验证每类故障的预期行为。
运行：~/qir/bf16/venv/bin/python test_fault_injection.py   （需要 pyyaml）
"""
from __future__ import annotations
import json, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/memory_supervisor"))
import memory_supervisor as ms

PASS_CNT, FAIL_CNT = 0, 0

def check(name: str, cond: bool, detail: str = ""):
    global PASS_CNT, FAIL_CNT
    tag = "PASS" if cond else "FAIL"
    if cond: PASS_CNT += 1
    else: FAIL_CNT += 1
    print(f"[{tag}] {name}" + (f" :: {detail}" if detail and not cond else ""))

class FakeProbes(ms.Probes):
    def __init__(self, free_mib=23552, host_gib=22.0, commit=64.0):
        self.free_mib, self.host_gib, self.commit = free_mib, host_gib, commit
    def device_free_mib(self): return self.free_mib
    def device_total_mib(self): return 24536
    def host_available_gib(self): return self.host_gib
    def windows_commit_available_gib(self): return self.commit
    def gpu_identity(self): return "FAKE/gfx1100"
    def source_commit(self): return "fake123"
    def env_hash(self): return "fakehash"

def base_spec(**kw):
    d = dict(exp_id="T0001", stage="research-2g", fixture="D1:synthetic", kernel_variant="test",
             predicted_device_mib={"input": 64, "weight": 128, "output": 64, "reference": 64,
                                   "temp": 32, "workspace": 128, "runtime": 512},
             predicted_host_gib=0.5)
    d.update(kw)
    return ms.ExpSpec(**d)

def fresh_sup(tmp: Path, probes=None):
    return ms.Supervisor(probes=probes or FakeProbes(), ledger_dir=tmp / "ledger")

def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="qir12_fi_"))

    # ---- 1 超出进程显存预算 → 启动前拒绝
    sup = fresh_sup(tmp / "c1")
    spec = base_spec(exp_id="T-c1", predicted_device_mib={"input": 3000, "weight": 9000,
                        "output": 3000, "reference": 3000, "temp": 100, "workspace": 256,
                        "runtime": 512})  # ≈18.9GiB ≫ 2GiB 阶段
    ok, gates = sup.preflight(spec)
    check("1 超出阶段预算被拒", not ok and gates["MEMORY_PREFLIGHT_GATE"].startswith("FAIL"),
          gates["MEMORY_PREFLIGHT_GATE"])

    # 绝对上限：即使 12g 阶段，>12GiB 拒绝
    spec12 = base_spec(exp_id="T-c1b", stage="research-12g",
                       predicted_device_mib={"input": 5000, "weight": 5000, "output": 4000,
                                             "reference": 4000, "temp": 500, "workspace": 256,
                                             "runtime": 512})  # ≈19.3GiB > 12GiB 绝对上限
    ok, gates = fresh_sup(tmp / "c1").preflight(spec12)
    check("1b 超出绝对上限被拒（即使 12g 阶段）",
          not ok and gates["MEMORY_PREFLIGHT_GATE"].startswith("FAIL"))

    # ---- 2 Workspace 超限 → 启动前拒绝
    sup = fresh_sup(tmp / "c2")
    ok, gates = sup.preflight(base_spec(exp_id="T-c2",
                          predicted_device_mib={"input": 64, "weight": 128, "output": 64,
                                                "reference": 64, "temp": 32, "workspace": 4096,
                                                "runtime": 512}))
    check("2 Workspace>512MiB 被拒", not ok and "FAIL" in gates["WORKSPACE_BOUND_GATE"],
          gates["WORKSPACE_BOUND_GATE"])

    # ---- 3 未知内存上界 → 拒绝执行
    sup = fresh_sup(tmp / "c3")
    ok, gates = sup.preflight(base_spec(exp_id="T-c3",
                          predicted_device_mib={"input": 64, "weight": 128, "output": 64,
                                                "reference": 64, "temp": 32, "runtime": 512}))  # 缺 workspace 键
    check("3 未知 Workspace 上界被拒", not ok and "unknown" in gates["WORKSPACE_BOUND_GATE"],
          gates["WORKSPACE_BOUND_GATE"])

    # ---- 4 设备剩余显存不足 → 停止调度
    sup = fresh_sup(tmp / "c4", probes=FakeProbes(free_mib=7000))  # free-low
    ok, gates = sup.preflight(base_spec(exp_id="T-c4"))
    check("4 设备剩余显存不足被拒（free=7GiB，需留 6GiB+headroom）",
          not ok and gates["MEMORY_PREFLIGHT_GATE"].startswith("FAIL"),
          gates["MEMORY_PREFLIGHT_GATE"])

    # ---- 5 宿主机内存不足 → 停止调度
    sup = fresh_sup(tmp / "c5", probes=FakeProbes(host_gib=1.0))
    ok, gates = sup.preflight(base_spec(exp_id="T-c5"))
    check("5 宿主机内存不足被拒", not ok and gates["HOST_MEMORY_GATE"].startswith("FAIL"),
          gates["HOST_MEMORY_GATE"])

    # ---- 6 Attention 不安全回退 → 拒绝执行
    sup = fresh_sup(tmp / "c6")
    # 6a 未声明 backend
    ok, gates = sup.preflight(base_spec(exp_id="T-c6a", attention={"involved": True}))
    check("6a Attention 未声明 backend 被拒",
          not ok and "FAIL" in gates["UNSAFE_ATTENTION_FALLBACK_GATE"])
    # 6b 物化完整 score matrix（RLG2752: 32 heads × 16512×18428 × FP32 ≈ 37GiB）
    spec6b = base_spec(exp_id="T-c6b", attention={"involved": True, "backend": "math_fallback",
                       "materializes_score_matrix": True, "score_matrix_mib": 37165})
    ok, gates = sup.preflight(spec6b)
    check("6b 物化完整 Score Matrix 被拒（REJECT_UNSAFE_FALLBACK）",
          not ok and gates["UNSAFE_ATTENTION_FALLBACK_GATE"].startswith("REJECT_UNSAFE_FALLBACK"),
          gates["UNSAFE_ATTENTION_FALLBACK_GATE"])
    # 6c 上界未知
    ok, gates = sup.preflight(base_spec(exp_id="T-c6c",
          attention={"involved": True, "backend": "unknown_kernel"}))
    check("6c Attention 内存上界未知被拒",
          not ok and "unknown" in gates["UNSAFE_ATTENTION_FALLBACK_GATE"] or
          "bound_unknown" in gates["UNSAFE_ATTENTION_FALLBACK_GATE"],
          gates["UNSAFE_ATTENTION_FALLBACK_GATE"])

    # ---- 7 Worker 超时 → 分类记录 + 停止队列（通过 fail("DRIVER_TIMEOUT"/超时类）触发熔断路径验证）
    sup = fresh_sup(tmp / "c7")
    sup.fail("T-c7", "CRASH", "simulated worker timeout SIGTERM")   # 非 stop 类，不熔断
    check("7a 非停止类失败不熔断", sup.breaker_tripped() is None)
    sup.fail("T-c7b", "DRIVER_TIMEOUT", "simulated")
    check("7b 停止类失败触发熔断", sup.breaker_tripped() is not None)
    ok, gates = sup.preflight(base_spec(exp_id="T-c7c"))
    check("7c 熔断后调度被停止", not ok and gates["CIRCUIT_BREAKER_GATE"].startswith("FAIL"))

    # ---- 8 Heartbeat 丢失 → 触发熔断（预检层拒绝）
    sup = fresh_sup(tmp / "c8")
    hb = sup.hb_file; hb.parent.mkdir(parents=True, exist_ok=True)
    hb.touch(); import os; os.utime(hb, (time.time() - 120, time.time() - 120))  # 120s 前
    ok, gates = sup.preflight(base_spec(exp_id="T-c8"))
    check("8 陈旧心跳被检出并拒绝", not ok and "stale" in gates["HEARTBEAT_GATE"],
          gates["HEARTBEAT_GATE"])
    hb.unlink()

    # ---- 9 模拟 GPU 错误 → 禁止后续 GPU 任务
    sup = fresh_sup(tmp / "c9")
    sup.fail("T-c9", "GPU_ERROR", "hipErrorIllegalAddress simulated")
    br = sup.breaker_tripped()
    check("9 GPU 错误熔断且带原因", br is not None and "GPU_ERROR" in br["reason"])
    ok, gates = sup.preflight(base_spec(exp_id="T-c9b"))
    check("9b GPU 错误后预检全部拒绝", not ok)

    # ---- 10 模拟进程异常退出 → 保留完整证据
    sup = fresh_sup(tmp / "c10")
    sup.begin(base_spec(exp_id="T-c10", stage="research-2g"))
    sup.fail("T-c10", "CRASH", "segfault rc=139\nstderr tail preserved")
    reg = (tmp / "c10/ledger/experiment_registry.jsonl").read_text()
    led = (tmp / "c10/ledger/MEMORY_BUDGET_LEDGER.jsonl").read_text()
    check("10 异常退出保留 begin 记录 + fail 记录",
          "EXP_BEGIN" in reg and '"T-c10"' in reg and "EXP_FAIL" in led and "segfault" in led)

    # ---- 11 重启后恢复任务 → 不自动重试失败负载
    sup = fresh_sup(tmp / "c11")
    sup.fail("T-c11", "OOM", "simulated oom before restart")
    # 模拟重启：新建 Supervisor（同账本目录）
    sup2 = ms.Supervisor(probes=FakeProbes(), ledger_dir=tmp / "c11/ledger")
    ok, gates = sup2.preflight(base_spec(exp_id="T-c11"))
    check("11 重启后不自动重试（熔断持续，需人工 --authorize 复位）",
          not ok and gates["CIRCUIT_BREAKER_GATE"].startswith("FAIL"))
    ok2 = sup2.reset_breaker("test-authorization")
    ok3, _ = sup2.preflight(base_spec(exp_id="T-c11b"))
    check("11b 人工授权复位后恢复调度", ok2 and ok3)

    # ---- 附加：大驻留+VAE 组合禁令（S00.1 教训）
    sup = fresh_sup(tmp / "c12")
    spec = base_spec(exp_id="T-c12", vae_decode=True,
                     predicted_device_mib={"input": 3000, "weight": 6000, "output": 3000,
                                           "reference": 3000, "temp": 500, "workspace": 256,
                                           "runtime": 512})
    ok, gates = sup.preflight(spec)
    check("附加 大驻留(≥8GiB)+VAE 解码组合被拒", not ok and "FAIL" in gates.get("LOAD_BOUNDARY_GATE", ""),
          gates.get("LOAD_BOUNDARY_GATE", "MISSING"))

    # ---- 附加：正常实验通过（确保门禁不误杀）
    sup = fresh_sup(tmp / "c13")
    ok, gates = sup.preflight(base_spec(exp_id="T-c13", attention={"involved": True,
                              "backend": "flash_tiled", "materializes_score_matrix": False}))
    check("附加 正常小实验 + 有界 attention 通过", ok, json.dumps(gates))

    print(f"\n=== S01.5 故障注入：{PASS_CNT} PASS / {FAIL_CNT} FAIL ===")
    return 0 if FAIL_CNT == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
