#!/usr/bin/env python3
"""QIR-BF16-1.2 Memory Safety Supervisor.

强制前置门禁（任务书 §8）：显存预算预检、Workspace 上界、宿主内存、
单 Worker 锁、Attention 不安全回退拒绝、心跳、熔断、账本原子持久化。

设计约束：
- 本模块自身 CPU-only；GPU 探针通过外部工具子进程获取（free_vram via DXG）。
- 一切状态落盘（ext4 账本 + /mnt/c 镜像），WSL 重启后可恢复且不自动重试。
- 永不对高显存占用进程 SIGKILL：超时 → SIGTERM → 等待 → 上报人工。
- 探针可注入（Probes 类），供 S01.5 CPU-only 故障注入测试。

用法：
  python3 memory_supervisor.py preflight  --spec exp.json
  python3 memory_supervisor.py begin      --exp E0007 --spec exp.json
  python3 memory_supervisor.py complete   --exp E0007 --result result.json
  python3 memory_supervisor.py fail       --exp E0007 --class OOM --detail "..."
  python3 memory_supervisor.py breaker    [--status|--trip REASON|--reset --authorize "理由"]
  python3 memory_supervisor.py vramwait   [--threshold 23000 --timeout 120]
"""
from __future__ import annotations
import argparse, datetime as dt, fcntl, hashlib, json, os, re, subprocess, sys, time
from dataclasses import dataclass, field, asdict
from pathlib import Path

REPO = Path("/mnt/c/Users/Rocm/Desktop/Meng/repo")
HERE = Path(__file__).resolve().parent
DEFAULT_LEDGER = Path.home() / "qir/bf16_12/ledger"
POLICY_PATH = HERE / "SAFETY_POLICY.yaml"
MIRROR = REPO / "deliverables/QIR-BF16-1.2/evidence_index/memory_ledger.jsonl"

EXIT_PASS, EXIT_REJECT, EXIT_ERROR = 0, 10, 20

# ---------------------------------------------------------------- utilities
def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="milliseconds")

def load_policy() -> dict:
    import yaml  # venv 有 6.0.4
    with open(POLICY_PATH) as f:
        return yaml.safe_load(f)

def atomic_append_jsonl(path: Path, obj: dict, mirror: Path | None = None) -> None:
    """原子追加：O_APPEND 单行 + fsync；镜像尽力而为。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line); f.flush(); os.fsync(f.fileno())
    if mirror is not None:
        try:
            mirror.parent.mkdir(parents=True, exist_ok=True)
            with open(mirror, "a", encoding="utf-8") as f:
                f.write(line); f.flush()
        except OSError:
            pass

# ---------------------------------------------------------------- probes
class Probes:
    """环境探针。子类覆盖方法即可注入故障（S01.5）。"""
    def _free_vram_out(self) -> str:
        env = dict(os.environ)
        env.setdefault("HSA_ENABLE_DXG_DETECTION", "1")
        return subprocess.run([str(Path.home()/"qir/w01/free_vram")],
                              capture_output=True, text=True, timeout=30, env=env).stdout

    def device_free_mib(self) -> int:
        out = self._free_vram_out()
        m = re.search(r"free (\d+) MiB of (\d+)", out)
        if not m:
            raise RuntimeError(f"free_vram parse fail: {out!r}")
        return int(m.group(1))

    def device_total_mib(self) -> int:
        out = self._free_vram_out()
        m = re.search(r"of (\d+)", out)
        return int(m.group(1)) if m else 24536

    def host_available_gib(self) -> float:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemAvailable"):
                    return int(ln.split()[1]) / 1_048_576
        raise RuntimeError("meminfo parse fail")

    def windows_commit_available_gib(self) -> float | None:
        """可用时检查；不可用返回 None（降级，不阻断）。"""
        try:
            out = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1GB"],
                capture_output=True, text=True, timeout=30).stdout.strip()
            return float(out) if out else None
        except Exception:
            return None

    def gpu_identity(self) -> str:
        return "RX7900XTX/gfx1100/24536MiB"

    def source_commit(self) -> str:
        try:
            return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                  capture_output=True, text=True, timeout=15).stdout.strip()
        except Exception:
            return "unknown"

    def env_hash(self) -> str:
        policy = load_policy()
        env = policy["research_safety"]["env_recipe"]
        h = hashlib.sha256(json.dumps(env, sort_keys=True).encode())
        return h.hexdigest()[:12]

# ---------------------------------------------------------------- experiment spec
@dataclass
class ExpSpec:
    exp_id: str
    stage: str                      # smoke | research-2g | research-4g | research-8g | research-12g
    fixture: str                    # D1/D2/D3 + 描述
    kernel_variant: str
    predicted_device_mib: dict      # {input, weight, output, reference, temp, workspace, runtime}
    predicted_host_gib: float
    attention: dict = field(default_factory=lambda: {"involved": False})
    vae_decode: bool = False
    full_load_expected: bool = False
    expected_wall_min: float = 5.0

    def predicted_total_mib(self, margin_fraction: float) -> float:
        core = sum(self.predicted_device_mib.values())
        return core * (1.0 + margin_fraction)

def load_spec(path: str) -> ExpSpec:
    with open(path) as f:
        d = json.load(f)
    return ExpSpec(**d)

# ---------------------------------------------------------------- supervisor
class Supervisor:
    def __init__(self, probes: Probes | None = None, ledger_dir: Path | None = None,
                 policy: dict | None = None):
        self.p = probes or Probes()
        self.policy = (policy or load_policy())["research_safety"]
        self.ledger_dir = ledger_dir or DEFAULT_LEDGER
        self.ledger = self.ledger_dir / "MEMORY_BUDGET_LEDGER.jsonl"
        self.breaker_file = self.ledger_dir / "breaker.json"
        self.lock_file = self.ledger_dir / "gpu_worker.lock"
        self.hb_file = self.ledger_dir / "worker_heartbeat"
        self.registry = self.ledger_dir / "experiment_registry.jsonl"
        # FINAL/F00 修复：镜像只跟随真实账本目录。此前测试用临时账本目录仍写模块级 MIRROR，
        # 导致 80 行合成故障注入记录（T-c1..T-c13 等）污染 evidence_index/memory_ledger.jsonl。
        self.mirror = MIRROR if self.ledger_dir.resolve() == DEFAULT_LEDGER.resolve() else None

    # ---- breaker
    def breaker_tripped(self) -> dict | None:
        try:
            with open(self.breaker_file) as f:
                d = json.load(f)
            return d if d.get("tripped") else None
        except (OSError, json.JSONDecodeError):
            return None

    def trip_breaker(self, reason: str, exp: str = "-") -> None:
        atomic_append_jsonl(self.ledger, {"ts": now_iso(), "ev": "BREAKER_TRIP",
                                          "reason": reason, "exp": exp}, self.mirror)
        self.breaker_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.breaker_file.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump({"tripped": True, "reason": reason, "exp": exp, "ts": now_iso()}, f)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, self.breaker_file)

    def reset_breaker(self, authorization: str) -> bool:
        if self.breaker_tripped():
            atomic_append_jsonl(self.ledger, {"ts": now_iso(), "ev": "BREAKER_RESET",
                                              "authorization": authorization}, self.mirror)
        try:
            self.breaker_file.unlink()
            return True
        except OSError:
            return False

    # ---- single worker lock (flock)
    def acquire_worker_lock(self, nonblocking: bool = True) -> "IO | None":
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        f = open(self.lock_file, "a+")
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
            f.seek(0); f.truncate()
            f.write(f"{os.getpid()} {now_iso()}\n"); f.flush()
            return f
        except OSError:
            f.close()
            return None

    # ---- heartbeat
    def heartbeat_stale(self) -> bool:
        try:
            age = time.time() - self.hb_file.stat().st_mtime
            return age > self.policy["execution"]["heartbeat_staleness_s"]
        except OSError:
            return False  # 无心跳文件 = 无运行中 worker

    # ---- gates
    def preflight(self, spec: ExpSpec) -> tuple[bool, dict]:
        gates: dict[str, str] = {}
        pol = self.policy

        # CIRCUIT_BREAKER_GATE
        br = self.breaker_tripped()
        gates["CIRCUIT_BREAKER_GATE"] = f"FAIL:{br['reason']}" if br else "PASS"

        # SINGLE_WORKER_GATE（锁被持且非陈旧心跳 → 拒绝）
        lock = self.acquire_worker_lock()
        if lock is None:
            hb = "stale" if self.heartbeat_stale() else "live"
            gates["SINGLE_WORKER_GATE"] = f"FAIL:lock_held({hb})"
        else:
            gates["SINGLE_WORKER_GATE"] = "PASS"

        # HEARTBEAT_GATE（上一 worker 心跳丢失且未正常终结）
        if self.heartbeat_stale():
            gates["HEARTBEAT_GATE"] = "FAIL:stale_heartbeat"
        else:
            gates["HEARTBEAT_GATE"] = "PASS"

        # EVIDENCE_PERSISTENCE_GATE
        try:
            atomic_append_jsonl(self.ledger, {"ts": now_iso(), "ev": "PERSISTENCE_PROBE",
                                              "exp": spec.exp_id}, self.mirror)
            gates["EVIDENCE_PERSISTENCE_GATE"] = "PASS"
        except OSError as e:
            gates["EVIDENCE_PERSISTENCE_GATE"] = f"FAIL:{e}"

        # WORKSPACE_BOUND_GATE
        ws = spec.predicted_device_mib.get("workspace", 0)
        if ws < 0 or "workspace" not in spec.predicted_device_mib:
            gates["WORKSPACE_BOUND_GATE"] = "FAIL:unknown_workspace_bound"
        elif ws > pol["memory"]["max_workspace_mib"]:
            gates["WORKSPACE_BOUND_GATE"] = f"FAIL:{ws}MiB>{pol['memory']['max_workspace_mib']}MiB"
        else:
            gates["WORKSPACE_BOUND_GATE"] = f"PASS:{ws}MiB"

        # MEMORY_PREFLIGHT_GATE —— 取最严限制
        stages = {"smoke": pol["memory"]["initial_smoke_budget_mib"] / 1024,
                  **{f"research-{s}g": s for s in pol["memory"]["allowed_research_stages_gib"]}}
        if spec.stage not in stages:
            gates["MEMORY_PREFLIGHT_GATE"] = f"FAIL:unknown_stage:{spec.stage}"
        else:
            stage_budget_gib = stages[spec.stage]
            pred_mib = spec.predicted_total_mib(pol["memory"]["safety_margin_fraction"])
            # §S00.2：smoke 阶段 256MiB 限的是增量（Runtime 开销另行入账）；
            # research 阶段预算为进程总量（含 runtime）。
            runtime_mib = spec.predicted_device_mib.get("runtime", 0)
            mf = pol["memory"]["safety_margin_fraction"]
            pred_stage_mib = ((sum(spec.predicted_device_mib.values()) - runtime_mib) * (1 + mf)
                              if spec.stage == "smoke" else pred_mib)
            try:
                dev_free_mib = self.p.device_free_mib()
            except (RuntimeError, subprocess.TimeoutExpired, OSError) as e:
                # §8.4：无法观察 GPU 状态 → 停止调度（拒绝），不崩溃
                gates["MEMORY_PREFLIGHT_GATE"] = f"FAIL:device_probe_error:{str(e)[:80]}"
                dev_free_mib = None
            limit_by_stage = stage_budget_gib * 1024
            if dev_free_mib is not None:
                limit_by_device = (dev_free_mib
                                   - pol["memory"]["min_device_free_after_allocation_gib"] * 1024)
                limit_by_headroom = dev_free_mib - pol["memory"]["min_headroom_before_run_gib"] * 1024
                # 总量（含 runtime）只受设备/headroom 约束；阶段增量另判
                lim = min(limit_by_device, limit_by_headroom)
                ok = pred_stage_mib <= limit_by_stage and pred_mib <= lim
                gates["MEMORY_PREFLIGHT_GATE"] = (
                    f"{'PASS' if ok else 'FAIL'}:pred_stage={pred_stage_mib:.0f}MiB"
                    f" pred_total={pred_mib:.0f}MiB lim_stage={limit_by_stage:.0f}"
                    f" lim_dev={limit_by_device:.0f} lim_head={limit_by_headroom:.0f} free={dev_free_mib}")
            else:
                lim = limit_by_stage  # 探针已失败时 gates 已标 FAIL；此处仅保持字符串完整
                gates["MEMORY_PREFLIGHT_GATE"] += f";lim_stage={limit_by_stage:.0f}"

        # 大驻留 + VAE 解码组合禁令（S00.1）
        if pol["load"]["ban_vae_decode_with_large_residency"] and spec.vae_decode:
            total_gib = spec.predicted_total_mib(0) / 1024
            if total_gib >= pol["load"]["large_residency_threshold_gib"]:
                gates["LOAD_BOUNDARY_GATE"] = (
                    f"FAIL:vae_decode_with_{total_gib:.1f}GiB_residency"
                    f">={pol['load']['large_residency_threshold_gib']}GiB")
            else:
                gates["LOAD_BOUNDARY_GATE"] = f"PASS:vae_decode_small_residency({total_gib:.1f}GiB)"
        else:
            gates["LOAD_BOUNDARY_GATE"] = "PASS:not_applicable"

        # UNSAFE_ATTENTION_FALLBACK_GATE
        att = spec.attention
        if att.get("involved"):
            backend = att.get("backend", "")
            materializes = att.get("materializes_score_matrix")
            if pol["attention"]["require_declared_backend"] and not backend:
                gates["UNSAFE_ATTENTION_FALLBACK_GATE"] = "FAIL:backend_not_declared"
            elif materializes is None:
                gates["UNSAFE_ATTENTION_FALLBACK_GATE"] = "FAIL:memory_bound_unknown"
            elif materializes:
                score_mib = att.get("score_matrix_mib", 10**9)
                if score_mib > pol["attention"]["materialized_score_bound_mib"]:
                    gates["UNSAFE_ATTENTION_FALLBACK_GATE"] = (
                        f"REJECT_UNSAFE_FALLBACK:score={score_mib}MiB")
                else:
                    gates["UNSAFE_ATTENTION_FALLBACK_GATE"] = f"PASS:bounded_score({score_mib}MiB)"
            else:
                gates["UNSAFE_ATTENTION_FALLBACK_GATE"] = f"PASS:tiled_backend={backend}"
        else:
            gates["UNSAFE_ATTENTION_FALLBACK_GATE"] = "PASS:not_involved"

        # HOST_MEMORY_GATE
        host_avail = self.p.host_available_gib()
        host_need = spec.predicted_host_gib + 2.0
        commit = self.p.windows_commit_available_gib()
        host_ok = host_avail >= host_need and (commit is None or commit >= host_need)
        gates["HOST_MEMORY_GATE"] = (f"{'PASS' if host_ok else 'FAIL'}:host={host_avail:.1f}"
                                     f"GiB need={host_need:.1f}GiB"
                                     + (f" win_commit={commit:.1f}GiB" if commit else " win_commit=NA"))

        passed = all(not v.startswith(("FAIL", "REJECT")) for v in gates.values())
        return passed, gates

    # ---- lifecycle
    def begin(self, spec: ExpSpec) -> dict:
        try:
            dev_free = self.p.device_free_mib()
        except Exception:
            dev_free = -1
        rec = {"ts": now_iso(), "ev": "EXP_BEGIN", "exp": spec.exp_id,
               "stage": spec.stage, "fixture": spec.fixture,
               "kernel_variant": spec.kernel_variant,
               "source_commit": self.p.source_commit(),
               "gpu_identity": self.p.gpu_identity(),
               "env_hash": self.p.env_hash(),
               "predicted_device_mib": spec.predicted_device_mib,
               "predicted_total_with_margin_mib": round(spec.predicted_total_mib(
                   self.policy["memory"]["safety_margin_fraction"]), 1),
               "device_free_mib": dev_free,
               "host_available_gib": round(self.p.host_available_gib(), 2)}
        atomic_append_jsonl(self.registry, rec, self.mirror)
        self.hb_file.parent.mkdir(parents=True, exist_ok=True)
        self.hb_file.touch()
        return rec

    def complete(self, exp: str, result: dict) -> None:
        atomic_append_jsonl(self.ledger, {"ts": now_iso(), "ev": "EXP_COMPLETE",
                                          "exp": exp, **result}, self.mirror)

    def fail(self, exp: str, klass: str, detail: str) -> None:
        atomic_append_jsonl(self.ledger, {"ts": now_iso(), "ev": "EXP_FAIL", "exp": exp,
                                          "class": klass, "detail": detail[:2000]}, self.mirror)
        stop_classes = {"OOM", "GPU_ERROR", "DEVICE_LOST", "DRIVER_TIMEOUT", "HEARTBEAT_LOSS"}
        if klass in stop_classes:
            self.trip_breaker(f"stop_queue_on:{klass}", exp)

    # ---- VRAM recovery wait（大进程退出后）
    def vramwait(self, threshold: int | None = None, timeout: int | None = None) -> bool:
        pol = self.policy["memory"]
        thr = threshold or pol["vram_recovery_threshold_mib"]
        tmo = timeout or pol["vram_recovery_timeout_s"]
        t0 = time.time()
        while time.time() - t0 < tmo:
            try:
                if self.p.device_free_mib() >= thr:
                    return True
            except RuntimeError:
                pass
            time.sleep(5)
        return False

# ---------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("preflight"); sp.add_argument("--spec", required=True)
    sb = sub.add_parser("begin"); sb.add_argument("--exp", required=True); sb.add_argument("--spec", required=True)
    sc = sub.add_parser("complete"); sc.add_argument("--exp", required=True); sc.add_argument("--result", default="{}")
    sf = sub.add_parser("fail"); sf.add_argument("--exp", required=True); sf.add_argument("--class", dest="klass", required=True); sf.add_argument("--detail", default="")
    sr = sub.add_parser("breaker"); sr.add_argument("--status", action="store_true"); sr.add_argument("--trip", metavar="REASON"); sr.add_argument("--reset", action="store_true"); sr.add_argument("--authorize", default="")
    sv = sub.add_parser("vramwait"); sv.add_argument("--threshold", type=int); sv.add_argument("--timeout", type=int)
    a = ap.parse_args(argv)
    sup = Supervisor()

    if a.cmd == "preflight":
        spec = load_spec(a.spec)
        ok, gates = sup.preflight(spec)
        print(json.dumps({"exp": spec.exp_id, "pass": ok, "gates": gates}, indent=1))
        atomic_append_jsonl(sup.ledger, {"ts": now_iso(), "ev": "PREFLIGHT",
                                         "exp": spec.exp_id, "pass": ok, "gates": gates}, sup.mirror)
        return EXIT_PASS if ok else EXIT_REJECT

    if a.cmd == "begin":
        spec = load_spec(a.spec)
        if spec.exp_id != a.exp:
            print("exp id mismatch", file=sys.stderr); return EXIT_ERROR
        print(json.dumps(sup.begin(spec), indent=1)); return EXIT_PASS

    if a.cmd == "complete":
        sup.complete(a.exp, json.loads(a.result)); print("OK"); return EXIT_PASS

    if a.cmd == "fail":
        sup.fail(a.exp, a.klass, a.detail); print("RECORDED"); return EXIT_PASS

    if a.cmd == "breaker":
        if a.trip:
            sup.trip_breaker(a.trip); print("TRIPPED")
        elif a.reset:
            if not a.authorize:
                print("reset requires --authorize '理由'", file=sys.stderr); return EXIT_ERROR
            print("RESET" if sup.reset_breaker(a.authorize) else "NOT_TRIPPED")
        else:
            br = sup.breaker_tripped()
            print(json.dumps(br, ensure_ascii=False) if br else '{"tripped": false}')
        return EXIT_PASS

    if a.cmd == "vramwait":
        ok = sup.vramwait(a.threshold, a.timeout)
        print("RECOVERED" if ok else "TIMEOUT"); return EXIT_PASS if ok else EXIT_REJECT

if __name__ == "__main__":
    sys.exit(main())
