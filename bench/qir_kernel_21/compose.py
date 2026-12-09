"""Four-arm (A/B/C/D) composition runner for QIR-KERNEL-2.1.

Each arm runs in a fresh ComfyUI process so the process-level TunableOp state
cannot leak across arms.  Every generation is paired on model weights, frozen
conditioning, prompt, seed, sampler, scheduler, steps and resolution.

A stock        : QIR21_EXACT_GEMM=off QIR21_VAE_CONV2D=off
B gemm only    : on / off
C vae only     : off / on
D combined     : on / on
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bench import comfyui_client  # noqa: E402

COMFY = Path(os.environ.get("QIR21_COMFY_DIR", "/work/qir21/ComfyUI"))
VENV_PY = Path(os.environ.get("QIR21_PYTHON", "/opt/work/venv/bin/python"))
MODELS = {
    "unet": "qwen_image_2.1_bf16.safetensors",
    "clip": "qwen3vl_8b_bf16.safetensors",
    "vae": "qwen_image_2.1_vae_bf16.safetensors",
}
ARM_ENV = {
    "A": {"QIR21_EXACT_GEMM": "off", "QIR21_VAE_CONV2D": "off"},
    "B": {"QIR21_EXACT_GEMM": "on", "QIR21_VAE_CONV2D": "off"},
    "C": {"QIR21_EXACT_GEMM": "off", "QIR21_VAE_CONV2D": "on"},
    "D": {"QIR21_EXACT_GEMM": "on", "QIR21_VAE_CONV2D": "on"},
}
ARM_LABEL = {
    "A": "baseline",
    "B": "gemm_only",
    "C": "vae_only",
    "D": "combined",
}


def log(msg: str) -> None:
    print(f"[compose] {msg}", flush=True)


class VramSampler(threading.Thread):
    """Samples sysfs VRAM for the HIP device's verified PCI BDF."""

    def __init__(self, interval: float = 0.02):
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_evt = threading.Event()
        self.path: Path | None = None
        self.bdf: str | None = None
        self.samples: list[tuple[float, int]] = []
        self.peak: int | None = None
        self._resolve()

    def _resolve(self) -> None:
        try:
            lib = ctypes.CDLL("libamdhip64.so")
            q = lib.hipDeviceGetPCIBusId
            q.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
            q.restype = ctypes.c_int
            buf = ctypes.create_string_buffer(64)
            if q(buf, len(buf), 0) != 0:
                return
            self.bdf = buf.value.decode("ascii").lower()
        except Exception:  # noqa: BLE001
            return
        pat = re.compile(r"/card[0-9]+/device$")
        for d in sorted(Path("/sys/class/drm").glob("card*/device")):
            if not pat.search(str(d)):
                continue
            try:
                real = os.path.realpath(d)
                if self.bdf in real:
                    p = d / "mem_info_vram_used"
                    if p.exists():
                        self.path = p
                        return
            except OSError:
                pass

    def run(self) -> None:
        if self.path is None:
            return
        t0 = time.perf_counter()
        while not self.stop_evt.is_set():
            try:
                v = int(self.path.read_text().strip())
                self.samples.append((round(time.perf_counter() - t0, 4), v))
                self.peak = v if self.peak is None else max(self.peak, v)
            except Exception:  # noqa: BLE001
                pass
            self.stop_evt.wait(self.interval)

    def stop(self) -> None:
        self.stop_evt.set()
        self.join(timeout=2)


class Server:
    def __init__(self, port: int, log_path: Path, env: dict):
        self.port = port
        self.log_path = log_path
        self.env = env
        self.proc: subprocess.Popen | None = None
        self.boot_s: float | None = None

    def start(self, timeout_s: int = 900) -> None:
        probe = subprocess.run(
            ["bash", "-lc", f"ss -tln | grep -c ':{self.port} ' || true"],
            capture_output=True,
            text=True,
        )
        if probe.stdout.strip() not in ("0", ""):
            raise RuntimeError(f"port {self.port} already bound")
        env = dict(os.environ)
        for k in (
            "PYTORCH_TUNABLEOP_ENABLED",
            "PYTORCH_TUNABLEOP_TUNING",
            "PYTORCH_TUNABLEOP_FILENAME",
            "PYTORCH_TUNABLEOP_RECORD_UNTUNED",
            "QIR21_EXACT_GEMM",
            "QIR21_VAE_CONV2D",
            "QIR21_VAE_RECEIPT",
            "QIR_TRACE_DIR",
            "QIR_GEMM_CAPTURE_DIR",
            "QIR_PEAK_PATH",
        ):
            env.pop(k, None)
        env.update(self.env)
        # Server owns this fresh subprocess; retire on failed activation.
        env["QIR21_DEDICATED_WORKER"] = "1"
        cmd = [
            str(VENV_PY),
            str(COMFY / "main.py"),
            "--listen",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--extra-model-paths-config",
            str(COMFY / "extra_model_paths.yaml"),
        ]
        with open(self.log_path, "w") as logf:
            self.proc = subprocess.Popen(
                cmd,
                stdout=logf,
                stderr=subprocess.STDOUT,
                cwd=str(COMFY),
                env=env,
                start_new_session=True,
            )
        t0 = time.perf_counter()
        deadline = t0 + timeout_s
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                tail = self.log_path.read_text(errors="replace").splitlines()[-40:]
                raise RuntimeError("ComfyUI died during boot:\n" + "\n".join(tail))
            try:
                import requests

                stats = requests.get(f"http://127.0.0.1:{self.port}/system_stats", timeout=3)
                if stats.status_code == 200:
                    text = self.log_path.read_text(errors="replace")
                    if "Starting server" in text:
                        self.boot_s = time.perf_counter() - t0
                        return
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1.0)
        raise TimeoutError("ComfyUI did not become healthy")

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            self.proc.terminate()
        try:
            self.proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                self.proc.kill()
            self.proc.wait(timeout=10)
        time.sleep(0.5)


def build_workflow(args, seed: int, latent_out: str | None, peak_path: str | None,
                   vae_float_path: str | None = None) -> dict:
    import json as _json

    prompts = _json.loads((REPO / "bench" / "prompts.json").read_text())
    pmap = {p["id"]: p for p in prompts["prompts"]}
    p = pmap[args.prompt]
    from bench.comfyui_client import build_workflow as build

    wf = build(
        unet=args.unet,
        clip=args.clip,
        vae=args.vae,
        prompt=p["prompt"],
        negative=p["negative_prompt"],
        width=args.width,
        height=args.height,
        steps=args.steps,
        seed=seed,
        sampler=args.sampler,
        scheduler=args.scheduler,
        cfg=args.cfg,
    )
    for node in wf.values():
        if node["class_type"] == "CLIPTextEncode":
            node["class_type"] = "QIRCondLoader"
            node["inputs"] = {"cond_path": args.cond_path}
        if node["class_type"] == "EmptyLatentImage" and getattr(args, "latent_path", ""):
            node["class_type"] = "QIRLatentLoader"
            node["inputs"] = {"latent_path": args.latent_path}
    if vae_float_path:
        dec = next(nid for nid, n in wf.items() if n["class_type"] == "VAEDecode")
        cap = f"vaefloat_{uuid.uuid4().hex[:8]}"
        wf[cap] = {
            "class_type": "QIRVAEDecodeSave",
            "inputs": {"samples": wf[dec]["inputs"]["samples"],
                       "vae": wf[dec]["inputs"]["vae"], "path": vae_float_path},
        }
        for node in wf.values():
            if node["class_type"] == "SaveImage":
                node["inputs"]["images"] = [cap, 0]
    if latent_out:
        ks = next(nid for nid, n in wf.items() if n["class_type"] == "KSampler")
        wf[f"latsave_{uuid.uuid4().hex[:8]}"] = {
            "class_type": "QIRLatentSave",
            "inputs": {"samples": [ks, 0], "path": latent_out},
        }
    if peak_path:
        dec = next(nid for nid, n in wf.items() if n["class_type"] == "VAEDecode")
        wf[f"peak_{uuid.uuid4().hex[:8]}"] = {
            "class_type": "QIRPeakStats",
            "inputs": {"images": [dec, 0]},
        }
    return wf


def pixel_sha(png: bytes) -> tuple[str, str]:
    try:
        import io

        from PIL import Image

        im = Image.open(io.BytesIO(png))
        mode = im.mode
        im = im.convert("RGBA")
        return hashlib.sha256(im.tobytes()).hexdigest(), mode
    except Exception:  # noqa: BLE001
        return "", ""


def run_generation(args, port: int, seed: int, out_dir: Path, tag: str, latent_out, peak_path,
                   vae_float_path=None):
    wf = build_workflow(args, seed, str(latent_out) if latent_out else None, peak_path,
                        str(vae_float_path) if vae_float_path else None)
    import requests

    requests.get(
        f"http://127.0.0.1:{port}/object_info/QIRCondLoader", timeout=10
    ).raise_for_status()
    mon = VramSampler()
    mon.start()
    rm = comfyui_client.RunMonitor(f"http://127.0.0.1:{port}")
    rm.start()
    t0 = time.perf_counter()
    try:
        pid = comfyui_client.post_prompt(f"http://127.0.0.1:{port}", wf, client_id=rm.client_id)
        hist = comfyui_client.wait_for_result(
            f"http://127.0.0.1:{port}", pid, timeout_s=args.timeout
        )
        wall = time.perf_counter() - t0
        png = comfyui_client.fetch_image(f"http://127.0.0.1:{port}", hist)
    finally:
        rm.stop()
        mon.stop()
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{tag}.png"
    p.write_bytes(png)
    s = rm.summarize(wf)
    peak = None
    if peak_path and Path(peak_path).exists():
        rows = [json.loads(line) for line in Path(peak_path).read_text().splitlines() if line]
        if rows:
            peak = rows[-1]
            Path(peak_path).unlink()
    pixel_hash, pixel_mode = pixel_sha(png)
    rec = {
        "arm": tag,
        "seed": seed,
        "wall_s": round(wall, 4),
        "image": str(p),
        "image_sha256": hashlib.sha256(png).hexdigest(),
        "pixel_sha256": pixel_hash,
        "pixel_mode": pixel_mode,
        "ksampler_s": s.get("ksampler_s"),
        "vae_decode_s": s.get("vae_decode_s"),
        "text_encode_s": s.get("text_encode_s"),
        "step_times_s": s.get("step_times_s"),
        "node_timings_s": s.get("node_timings_s"),
        "vram_sampled_peak_bytes": mon.peak,
        "vram_sampled_peak_mb": round(mon.peak / 2**20, 1) if mon.peak else None,
        "vram_pci_bdf": mon.bdf,
        "vram_counter": str(mon.path) if mon.path else None,
        "vram_sampling_interval_s": 0.02,
        "torch_peak": peak,
        "monitor_error": s.get("monitor_error"),
    }
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", default="p1-zh-scene")
    ap.add_argument("--cond-path", default="/work/qir21/cond/p1-zh-scene.pt")
    ap.add_argument("--unet", default=MODELS["unet"])
    ap.add_argument("--clip", default=MODELS["clip"])
    ap.add_argument("--vae", default=MODELS["vae"])
    ap.add_argument("--sampler", default="euler")
    ap.add_argument("--scheduler", default="simple")
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--arms", default="A,B,C,D")
    ap.add_argument("--order", default="")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--port", type=int, default=8400)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--save-latent", action="store_true")
    ap.add_argument("--latent-path", default="")
    ap.add_argument("--vae-float-dir", default="")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--extra-env", action="append", default=[])
    args = ap.parse_args()

    out = Path(args.out) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    order = [a.strip().upper() for a in args.order.split(",") if a.strip()] or arms
    missing = [a for a in order if a not in arms]
    if missing:
        raise SystemExit(f"order refers to arms not in --arms: {missing}")
    extra_env = {}
    for kv in args.extra_env:
        k, _, v = kv.partition("=")
        extra_env[k] = v
    records = []
    meta = {
        "tag": args.tag,
        "args": vars(args),
        "comfy_commit": subprocess.run(
            ["git", "-C", str(COMFY), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "arms": {},
    }
    for arm in order:
        env = dict(ARM_ENV[arm])
        env.update(extra_env)
        arm_dir = out / ARM_LABEL[arm]
        arm_dir.mkdir(parents=True, exist_ok=True)
        receipt = arm_dir / "vae_dispatch_receipts.jsonl"
        if env.get("QIR21_VAE_CONV2D") == "on":
            env.setdefault("QIR21_VAE_RECEIPT", str(receipt))
        if args.trace:
            trace_dir = arm_dir / "trace"
            trace_dir.mkdir(parents=True, exist_ok=True)
            env["QIR_TRACE_DIR"] = str(trace_dir)
        peak_path = arm_dir / "peak.jsonl"
        env["QIR_PEAK_PATH"] = str(peak_path)
        server = Server(args.port, arm_dir / "server.log", env)
        log(f"arm {arm} ({ARM_LABEL[arm]}) start port={args.port} env={env}")
        server.start()
        meta["arms"][arm] = {"env": env, "boot_s": round(server.boot_s or 0, 2)}
        try:
            for w in range(args.warmup):
                rec = run_generation(
                    args,
                    args.port,
                    args.seed + 1_000_003 + w,
                    arm_dir,
                    f"{ARM_LABEL[arm]}_warm{w}",
                    None,
                    str(peak_path),
                    None,
                )
                rec["phase"] = "warmup"
                records.append(rec)
                log(f"warmup arm={arm} wall={rec['wall_s']}s ks={rec['ksampler_s']}s")
            for r in range(args.rounds):
                seed = args.seed + r
                latent_out = None
                if args.save_latent:
                    latent_out = arm_dir / f"latent_{ARM_LABEL[arm]}_r{r}.pt"
                vae_float = (arm_dir / f"vae_float_{ARM_LABEL[arm]}_r{r}.pt"
                             if getattr(args, "vae_float_dir", "") else None)
                rec = run_generation(
                    args,
                    args.port,
                    seed,
                    arm_dir,
                    f"{ARM_LABEL[arm]}_r{r}",
                    latent_out,
                    str(peak_path),
                    vae_float,
                )
                rec["phase"] = "timed"
                rec["round"] = r
                records.append(rec)
                log(
                    f"timed arm={arm} r={r} seed={seed} wall={rec['wall_s']}s "
                    f"ks={rec['ksampler_s']}s vae={rec['vae_decode_s']}s "
                    f"peak={rec['vram_sampled_peak_mb']}MB"
                )
        finally:
            server.stop()
    with open(out / "records.jsonl", "w") as f:
        for rec in records:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    print("COMPOSE_DONE", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
