# ruff: noqa: E402
import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True)
ap.add_argument("--rounds", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, "/opt/work/closure/repo/integrations/comfyui")
from qir12_lab.guards import vram_counter_path

counter = (
    vram_counter_path("0000:23:00.0") or "/sys/bus/pci/devices/0000:23:00.0/mem_info_vram_used"
)


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.stop = False
        self.samples = []

    def run(self):
        while not self.stop:
            try:
                v = int(open(counter).read().strip())
                self.peak = max(self.peak, v)
                self.samples.append((time.time(), v))
            except Exception:
                pass
            time.sleep(0.02)


CONF = {
    "M00": dict(vae_mode="standard", residency="keep", env={}),
    "M01": dict(
        vae_mode="standard", residency="keep", env={"QIR_GEMM11": "1", "QIR_FUSE_QKV": "1"}
    ),
    "M02": dict(
        vae_mode="lab", residency="exclusive", env={"QIR_GEMM11": "1", "QIR_FUSE_QKV": "1"}
    ),
    "M03": dict(
        vae_mode="lab",
        residency="exclusive",
        env={"QIR_GEMM11": "1", "QIR_FUSE_QKV": "1", "QIR12_VAE_STAGE_EMPTY": "1"},
    ),
    "M04": dict(
        vae_mode="lab",
        residency="exclusive",
        env={
            "QIR_GEMM11": "1",
            "QIR_FUSE_QKV": "1",
            "QIR12_VAE_CONV2D": "1",
            "QIR12_ALLOW_UNQUALIFIED": "1",
        },
    ),
    "M05": dict(
        vae_mode="lab",
        residency="exclusive",
        env={
            "QIR_GEMM11": "1",
            "QIR_FUSE_QKV": "1",
            "QIR12_VAE_STAGE_EMPTY": "1",
            "QIR12_VAE_CONV2D": "1",
            "QIR12_ALLOW_UNQUALIFIED": "1",
        },
    ),
    "M06": dict(
        vae_mode="lab",
        residency="exclusive",
        env={
            "QIR_GEMM11": "1",
            "QIR_FUSE_QKV": "0",
            "QIR12_VAE_STAGE_EMPTY": "1",
            "QIR12_VAE_CONV2D": "1",
            "QIR12_ALLOW_UNQUALIFIED": "1",
        },
    ),
}
arm = a.arm
cfg = CONF[arm]
out = f"/opt/work/qir12/artifacts/closure_f03/{arm}"
os.makedirs(out, exist_ok=True)
labdir = f"{out}/lab"
os.makedirs(labdir, exist_ok=True)
env = dict(os.environ)
env.update(cfg["env"])
env["QIR12_LAB_DIR"] = labdir
env["HIP_VISIBLE_DEVICES"] = "0"
cmd = [
    "/opt/work/closure/repo/.venv-linux-lab/bin/python",
    "bench/qir_kernel_lab/run12.py",
    "--mode",
    "gen",
    "--width",
    "2048",
    "--height",
    "2048",
    "--steps",
    "8",
    "--seed",
    "42",
    "--prompt",
    "p1-zh-scene",
    "--cond-path",
    "/opt/work/qir12/cond/p1-zh-scene.pt",
    "--vae-mode",
    cfg["vae_mode"],
    "--residency",
    cfg["residency"],
    "--out",
    out,
    "--tag",
    arm,
    "--port",
    str(8200 + int(arm[1:])),
    "--rounds",
    str(a.rounds),
]
for k, v in cfg["env"].items():
    cmd += ["--env", f"{k}={v}"]
sam = Sampler()
sam.start()
t0 = time.time()
r = subprocess.run(
    cmd, cwd="/opt/work/closure/repo", env=env, capture_output=True, text=True, timeout=900
)
sam.stop = True
sam.join()
wall = time.time() - t0
open(f"{out}/run.log", "w").write(r.stdout + "\n--- STDERR ---\n" + r.stderr)
recs = []
for f in glob.glob(labdir + "/vae_*.json"):
    recs.append(json.load(open(f)))
recs.sort(key=lambda x: x.get("decode_gpu_ms", 0))
summary = {
    "arm": arm,
    "config": cfg,
    "wall_s": wall,
    "rc": r.returncode,
    "counter": counter,
    "full_pipeline_sampled_peak_bytes": sam.peak,
    "n_samples": len(sam.samples),
    "full_pipeline_sampled_peak_gib": sam.peak / 2**30 if sam.peak else None,
    "qir_records": recs,
    "stdout_tail": r.stdout[-2000:],
    "stderr_tail": r.stderr[-2000:],
}
json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)
print(
    json.dumps(
        {k: summary[k] for k in ["arm", "rc", "wall_s", "full_pipeline_sampled_peak_gib"]}, indent=1
    )
)
for q in recs:
    print(
        " decode",
        q.get("tag"),
        q.get("residency"),
        q.get("peak_vram_mb"),
        q.get("torch_peak_alloc_bytes", 0) / 2**30,
        q.get("decode_gpu_ms"),
        q.get("image_sha256"),
    )
