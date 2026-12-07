"""QIR-KERNEL-1.1 one-command entry points."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(prog="python -m bench.qir_kernel_lab.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("capability")
    p.add_argument("--out")
    p = sub.add_parser("bench-gemm")
    p.add_argument("--shape", default="gate_up")
    p.add_argument("--cfg", type=int, default=3)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--out")
    p = sub.add_parser("autotune")
    p.add_argument("--shape", default="gate_up")
    p.add_argument("--out")
    p = sub.add_parser("numerical")
    p.add_argument("--cfg", type=int, default=3)
    p.add_argument("--out")
    p = sub.add_parser("ab")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p = sub.add_parser("matrix")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p = sub.add_parser("soak")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p = sub.add_parser("recompute")
    p.add_argument("--out", default=str(ROOT / "bench/results/qir-kernel-1.1"))
    p = sub.add_parser("resume")
    p.add_argument("--out")
    p = sub.add_parser("build")
    p.add_argument("--out")
    args = ap.parse_args()

    if args.cmd == "build":
        out = Path(args.out or (ROOT / "kernels/rdna3/libqirgemm.so"))
        subprocess.run(
            [
                "/opt/rocm/bin/hipcc",
                "-O3",
                "-std=c++17",
                "--offload-arch=gfx1100",
                "-shared",
                "-fPIC",
                "-o",
                str(out),
                str(ROOT / "kernels/rdna3/qir_gemm.hip"),
                "-Wno-unused-function",
                "-Wno-unused-result",
            ],
            check=True,
        )
        print(json.dumps({"built": str(out)}))
        return
    from bench.qir_kernel_lab import lab

    lib = lab.load_lib()
    if args.cmd == "capability":
        out = lab.capability(lib)
    elif args.cmd == "bench-gemm":
        shapes = {
            "gate_up": (4096, 24576, 4096),
            "down": (4096, 4096, 12288),
            "square": (4096, 4096, 4096),
            "gate_up_2048": (16384, 24576, 4096),
        }
        m, n, k = shapes[args.shape]
        out = lab.bench(lib, args.cfg, m, n, k, args.iters)
    elif args.cmd == "autotune":
        out = lab.autotune(lib, args.shape, [1, 3, 20, 22, 23, 27, 28])
    elif args.cmd == "numerical":
        out = {
            "candidate": lab.verify(lib, args.cfg),
            "mutants": [lab.verify(lib, c, repeats=5) for c in (40, 41, 42, 43)],
        }
    elif args.cmd == "ab":
        sys.argv = ["run_ab"] + args.rest
        from bench.qir_kernel_lab import run_ab as mod

        mod.main()
        return
    elif args.cmd == "matrix":
        from bench.qir_kernel_lab import matrix as mod

        sys.argv = ["matrix"] + args.rest
        mod.main()
        return
    elif args.cmd == "soak":
        from bench.qir_kernel_lab import soak11 as mod

        sys.argv = ["soak11"] + args.rest
        mod.main()
        return
    elif args.cmd == "recompute":
        out = recompute(Path(args.out))
    elif args.cmd == "resume":
        out = resume(Path(args.out) if args.out else ROOT / "campaign/qir-kernel-1.1")
    else:
        raise SystemExit(2)
    txt = json.dumps(out, indent=1)
    if getattr(args, "out", None):
        target = Path(args.out)
        if target.is_dir():
            target = target / "recompute.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(txt)
    print(txt)


def recompute(root: Path):
    """Recompute medians/TOPS from raw AB records, never from scoreboards."""
    rows = []
    for rec in sorted(root.glob("ab/*/record.json")):
        data = json.loads(rec.read_text())
        for arm, a in data.get("arms", {}).items():
            steps = [
                x["step_times_s"][-1]
                for x in a.get("rounds", [])
                if x.get("step_times_s") and x.get("round", 0) > 0
            ]
            dit = [
                x["ksampler_s"]
                for x in a.get("rounds", [])
                if x.get("ksampler_s") and x.get("round", 0) > 0
            ]
            if steps:
                rows.append(
                    {
                        "record": str(rec.relative_to(root)),
                        "arm": arm,
                        "n": len(steps),
                        "cached_step_median_ms": 1000 * sorted(steps)[len(steps) // 2],
                        "dit_median_s": sorted(dit)[len(dit) // 2] if dit else None,
                    }
                )
    return {"source": "raw record.json", "rows": rows}


def resume(camp: Path):
    st = json.loads((camp / "MISSION_STATE.json").read_text())
    return {
        "state": st,
        "next": [k for k, v in st.items() if isinstance(v, str) and v == "IN_PROGRESS"],
    }


if __name__ == "__main__":
    main()
