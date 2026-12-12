#!/usr/bin/env python3
"""QIR-BF16-1.2 单 GPU Worker：隔离进程执行 + 心跳 + 超时 + 优雅终止 + VRAM 恢复。

规则（SAFETY_POLICY v2）：
- 环境配方强制注入（HSA_ENABLE_DXG_DETECTION=1 / ROCPROFILER_REGISTER_ENABLED=0）。
- 心跳：每 5s touch 心跳文件；监督器判定 >60s 陈旧即熔断。
- 超时：SIGTERM → 等待 worker_graceful_termination_s → 仍存活则 ESCALATE（绝不 SIGKILL）。
- 结束后：vramwait（free ≥ 23000 MiB / ≤120s），失败记 HOST_VRAM_STUCK 告警。
- 错误分类（stderr 模式）：OOM / GPU_ERROR / DEVICE_LOST / DRIVER_TIMEOUT → 触发熔断。
- 每次运行写 result JSON（含 rc、耗时、stderr 尾部、VRAM 前后）。

用法：gpu_worker.py --exp E0007 --job job.sh [--timeout-min 20]
"""
from __future__ import annotations
import argparse, json, os, re, signal, subprocess, sys, threading, time, datetime as dt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memory_supervisor import Supervisor, Probes, now_iso, EXIT_PASS

VENV_PY = Path.home() / "qir/bf16/venv/bin/python"

ERROR_PATTERNS = [
    (re.compile(r"hipErrorOutOfMemory|out of memory|OOM", re.I), "OOM"),
    # E0012 教训：'CUDA error: device kernel image is invalid' 是 hipErrorInvalidImage
    # （软件级 kernel 镜像问题），旧正则 'CUDA error: device' 前缀误匹配成 DEVICE_LOST
    # 并触发熔断误跳闸。DEVICE_LOST 只匹配显式 device-lost 语义（2026-12-12 修复）。
    (re.compile(r"hipErrorDeviceLost|device[- ]lost|CUDA error: device lost|CUDA error: device-side assert", re.I), "DEVICE_LOST"),
    (re.compile(r"driver timeout|TDR|watchdog", re.I), "DRIVER_TIMEOUT"),
    (re.compile(r"hipErrorIllegalAddress|illegal memory access|hipErrorInvalidImage", re.I), "GPU_ERROR"),
    (re.compile(r"hipError[a-zA-Z]+|CUDA error", re.I), "GPU_ERROR"),
]

def classify(stderr_tail: str, rc: int) -> tuple[str, str] | None:
    for pat, klass in ERROR_PATTERNS:
        m = pat.search(stderr_tail)
        if m:
            return klass, m.group(0)
    if rc in (137,):
        return ("OOM", "rc=137 host OOM-kill")
    if rc in (139, 134):
        return ("GPU_ERROR", f"rc={rc} segfault/abort")
    return None

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--job", required=True, help="executable job script (bash or .py)")
    ap.add_argument("--timeout-min", type=float, default=None)
    ap.add_argument("--result-out", default=None)
    a = ap.parse_args()

    sup = Supervisor()
    pol = sup.policy
    hb_file = sup.hb_file
    hb_stop = threading.Event()

    def heartbeat():
        while not hb_stop.wait(pol["execution"]["heartbeat_interval_s"]):
            try:
                os.utime(hb_file, None)
            except OSError:
                hb_file.touch()

    # 环境配方（关键：缺 ROCPROFILER_REGISTER_ENABLED=0 会段错误，S00.2 实测）
    env = dict(os.environ)
    env.update({k: str(v) for k, v in pol["env_recipe"].items()})

    job = a.job
    if job.endswith(".py"):
        cmd = [str(VENV_PY), job]
    else:
        cmd = ["bash", job]

    timeout_min = a.timeout_min or pol["load"]["max_single_experiment_wall_min"]
    timeout_s = timeout_min * 60

    t0 = time.time()
    free_before = None
    try:
        free_before = Probes().device_free_mib()
    except RuntimeError:
        pass

    atomic_note = lambda ev, **kw: None  # ledger 由监督器负责；worker 只写 result

    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, start_new_session=True)
    hbt = threading.Thread(target=heartbeat, daemon=True); hbt.start()

    rc: int | None = None
    action = "completed"
    try:
        so, se = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        action = "timeout_sigterm"
        proc.terminate()  # SIGTERM（进程组）
        try:
            so, se = proc.communicate(timeout=pol["execution"]["worker_graceful_termination_s"])
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            # 绝不 SIGKILL 高占用进程：上报人工处置
            action = "ESCALATE_ALIVE_AFTER_GRACE"
            so, se = proc.communicate()  # 阻塞等待人工处置后退出（操作者另窗 kill）
            rc = proc.returncode
    else:
        rc = proc.returncode
    hb_stop.set()

    wall_s = time.time() - t0
    err_tail = (se or "")[-4000:]

    # 结束后 VRAM 恢复等待
    recovered = sup.vramwait()

    result = {"exp": a.exp, "action": action, "rc": rc, "wall_s": round(wall_s, 1),
              "vram_free_before_mib": free_before,
              "vram_recovered": recovered,
              "stdout_tail": (so or "")[-2000:], "stderr_tail": err_tail[-1500:]}
    if a.result_out:
        with open(a.result_out, "w") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False, indent=1))

    # 失败分类（ESCALATE 与错误类经监督器记录/熔断；成功不动作）
    if action != "completed" or (rc not in (0, None)):
        klass = action if action.startswith("ESCALATE") else (
            (classify(err_tail, rc or -1) or (f"CRASH", f"rc={rc}"))[0])
        detail = action if action != "completed" else (err_tail or f"rc={rc}")[:500]
        sup.fail(a.exp, klass if isinstance(klass, str) else klass, str(detail))

    # 心跳文件清除（表示无运行中 worker）
    try:
        hb_file.unlink()
    except OSError:
        pass
    return EXIT_PASS if (action == "completed" and rc == 0) else 11

if __name__ == "__main__":
    sys.exit(main())
