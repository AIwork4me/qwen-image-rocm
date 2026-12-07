"""X10 exploratory pilot: 4/6/8-step, same frozen cond/seed, QIR-SAFE kernel."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cond", required=True)
    a = ap.parse_args()
    import subprocess

    for steps in (4, 6, 8):
        cmd = [
            sys.executable,
            "-m",
            "bench.qir_kernel_lab.run_ab",
            "--width",
            "1024",
            "--height",
            "1024",
            "--steps",
            str(steps),
            "--seeds",
            "1337",
            "--prompt",
            "p1-zh-scene",
            "--cond-path",
            a.cond,
            "--rounds",
            "1",
            "--order",
            "base",
            "--labels",
            "base=QIR_GEMM11=1",
            "--out",
            a.out,
            "--tag",
            f"steps{steps}",
        ]
        subprocess.run(cmd, check=True)
