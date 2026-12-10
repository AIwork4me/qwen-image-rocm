"""R05 attention backend capability probe for ROCm 10.2 (Windows Native / WSL2).

Each shape/backend runs isolated; results are raw JSONL evidence.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

PY = sys.executable

BACKENDS = ["MATH", "FLASH", "EFFICIENT", "CUDNN", "DEFAULT"]
SHAPES = [
    ("minimal", 128, 4, 64),
    ("s4096", 4096, 32, 128),
    ("s8160", 8160, 32, 128),
    ("s12288", 12288, 32, 128),
    ("s16384", 16384, 32, 128),
    ("s16512", 16512, 32, 128),
]


def run_case(shape_name, s, h, d, backend):
    import torch
    import torch.nn.functional as F

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    q = torch.randn(1, h, s, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    torch.cuda.synchronize()
    rec = {
        "shape": shape_name,
        "S": s,
        "H": h,
        "D": d,
        "backend_requested": backend,
        "dtype": "bfloat16",
        "device": torch.cuda.get_device_name(0),
    }
    try:
        if backend == "DEFAULT":
            ctx = _nullcontext()
        else:
            sb = torch.nn.attention.SDPBackend
            mapping = {"MATH": sb.MATH, "FLASH": sb.FLASH_ATTENTION, "EFFICIENT": sb.EFFICIENT_ATTENTION}
            enum = mapping.get(backend) or getattr(sb, backend + "_ATTENTION", None)
            ctx = torch.nn.attention.sdpa_kernel([enum])
        with ctx:
            t0 = time.perf_counter()
            out = F.scaled_dot_product_attention(q, k, v)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        rec.update(
            {
                "status": "EXECUTED",
                "ms": round(dt * 1e3, 4),
                "finite": bool(torch.isfinite(out).all().item()),
                "numel": int(out.numel()),
                "out_sha256": hashlib.sha256(out.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
                "peak_alloc_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            }
        )
    except Exception as exc:
        rec.update({"status": "FAILED", "error": (type(exc).__name__ + ": " + str(exc))[:600]})
    finally:
        del q, k, v
        torch.cuda.empty_cache()
    return rec


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--single", default=None, help="shape,backend")
    ap.add_argument("--shapes", default=",".join(s[0] for s in SHAPES))
    ap.add_argument("--backends", default=",".join(BACKENDS))
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    if args.single:
        name, backend = args.single.split(",")
        s = {x[0]: x for x in SHAPES}[name]
        print(json.dumps(run_case(s[0], s[1], s[2], s[3], backend), default=str))
        return

    records = []
    for name in args.shapes.split(","):
        s = {x[0]: x for x in SHAPES}[name]
        for backend in args.backends.split(","):
            cmd = [PY, os.path.abspath(__file__), "--single", "%s,%s" % (name, backend)]
            t0 = time.time()
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
                line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "{}"
                rec = json.loads(line)
                if not rec:
                    rec = {
                        "shape": name,
                        "S": s[1],
                        "backend_requested": backend,
                        "status": "FAILED",
                        "error": (p.stderr or "")[-400:],
                    }
            except subprocess.TimeoutExpired:
                rec = {"shape": name, "S": s[1], "backend_requested": backend, "status": "TIMEOUT"}
            except Exception as exc:
                rec = {
                    "shape": name,
                    "S": s[1],
                    "backend_requested": backend,
                    "status": "ERROR",
                    "error": str(exc)[:300],
                }
            rec["wall_s"] = round(time.time() - t0, 2)
            records.append(rec)
            print(
                "%-8s %-10s %-12s %s" % (name, backend, rec.get("status"), rec.get("ms", rec.get("error", ""))[:90]),
                flush=True,
            )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, default=str) + "\n")
    print("WROTE %s (%d records)" % (args.out, len(records)))


if __name__ == "__main__":
    main()
