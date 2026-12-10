#!/usr/bin/env python3
"""A/B operator benchmark on the target host (stock baseline only).

There is no admitted candidate in this package, so the tool measures the stock
path and states explicitly that the numbers do not qualify any optimization.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qir_xtx import guard  # noqa: E402

DEFAULT_SHAPES = [(4096, 4096, 4096), (8160, 4096, 4096), (12288, 4096, 4096),
                  (16384, 4096, 4096)]


def evt(torch, fn, n, warm):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    start.record()
    for _ in range(n):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / n


def main() -> int:
    parser = argparse.ArgumentParser(description="QIR-XTX stock baseline benchmark")
    parser.add_argument("--shapes", default=None, help="MxNxK,MxNxK")
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warm", type=int, default=10)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    try:
        import torch
    except Exception as exc:
        print(json.dumps({"schema": "qir-xtx-bench-ab/2", "status": "GPU_UNAVAILABLE",
                          "error": f"torch import failed: {exc}"}, indent=1))
        return 4
    if not torch.cuda.is_available():
        print(json.dumps({"schema": "qir-xtx-bench-ab/2", "status": "GPU_UNAVAILABLE",
                          "error": "torch reports no HIP device"}, indent=1))
        return 4

    shapes = (DEFAULT_SHAPES if not args.shapes
              else [tuple(int(x) for x in item.split("x")) for item in args.shapes.split(",")])
    rows = []
    for (m, n, k) in shapes:
        left = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        right = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)

        def step(left=left, right=right, out=out):
            torch.mm(left, right.t(), out=out)

        milliseconds = evt(torch, step, args.iters, args.warm)
        rows.append({"M": m, "N": n, "K": k, "stock_ms": round(milliseconds, 4),
                     "tflops": round(2 * m * n * k / (milliseconds / 1000) / 1e12, 2)})
        del left, right, out
        torch.cuda.empty_cache()

    output = {
        "schema": "qir-xtx-bench-ab/2",
        "status": "BASELINE_ONLY",
        "gpu": guard.gpu_identity(),
        "rows": rows,
        "candidate": "none",
        "qualified": False,
        "claim": "STOCK_BASELINE_NOT_A_QUALIFICATION",
        "note": ("These timings characterise the stock path. No signature in this package "
                 "has an admitted solution, so no speed-up is claimed."),
    }
    text = json.dumps(output, indent=1, default=str)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
