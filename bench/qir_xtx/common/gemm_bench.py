"""R08 BF16 GEMM qualification benchmark for a single ROCm 10.2 environment.

Measures the 18 core model shapes with warmup + repeated timed batches, GPU
events and synchronized wall clock, and records exact output identity.
"""

import argparse
import hashlib
import json
import statistics
import time

M_LIST = [4096, 6912, 8160, 12288, 16384, 16512]
ROLES = [("attention_projection", 4096, 4096), ("gate_up", 24576, 4096), ("down", 4096, 12288)]


def shapes():
    out = []
    for m in M_LIST:
        for role, n, k in ROLES:
            out.append({"m": m, "n": n, "k": k, "role": role})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-shapes", type=int, default=0)
    ap.add_argument("--label", default="stock")
    args = ap.parse_args()

    import torch

    dtype = getattr(torch, args.dtype)
    dev = torch.cuda.get_device_name(0)
    recs = []
    todo = shapes()
    if args.max_shapes:
        todo = todo[: args.max_shapes]

    for i, s in enumerate(todo):
        m, n, k = s["m"], s["n"], s["k"]
        rec = {
            "shape_index": i + 1,
            "M": m,
            "N": n,
            "K": k,
            "role": s["role"],
            "dtype": args.dtype,
            "device": dev,
            "label": args.label,
            "torch": torch.__version__,
            "hip": torch.version.hip,
        }
        try:
            a = torch.randn(m, k, device="cuda", dtype=dtype)
            b = torch.randn(k, n, device="cuda", dtype=dtype)
            # warmup (also pays any first-call algorithm selection / JIT)
            t_warm0 = time.time()
            for _ in range(args.warmup):
                c = a @ b
            torch.cuda.synchronize()
            rec["warmup_s"] = round(time.time() - t_warm0, 3)
            rec["out_sha256"] = hashlib.sha256(c.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            rec["finite"] = bool(torch.isfinite(c).all().item())
            rec["numel"] = int(c.numel())

            batch_ms = []
            for _ in range(args.batches):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                t0 = time.perf_counter()
                for _ in range(args.iters):
                    c = a @ b
                torch.cuda.synchronize()
                end.record()
                wall = time.perf_counter() - t0
                batch_ms.append(start.elapsed_time(end))
                rec.setdefault("wall_ms", []).append(round(wall * 1e3, 3))
            rec["batch_ms"] = [round(x, 3) for x in batch_ms]
            med = statistics.median(batch_ms) / args.iters
            rec["median_ms"] = round(med, 4)
            rec["tflops"] = round(2 * m * n * k / (med / 1e3) / 1e12, 2)
            if len(batch_ms) > 1:
                rec["cv_percent"] = round(statistics.pstdev(batch_ms) / statistics.mean(batch_ms) * 100, 2)
            rec["status"] = "EXECUTED"
            del a, b, c
            torch.cuda.empty_cache()
        except Exception as exc:
            rec["status"] = "FAILED"
            rec["error"] = (type(exc).__name__ + ": " + str(exc))[:500]
        recs.append(rec)
        print(
            "%2d M=%-6d N=%-6d K=%-6d %-22s %s %s TFLOPS warm=%.1fs"
            % (i + 1, m, n, k, s["role"], rec["status"], rec.get("tflops", "-"), rec.get("warmup_s", 0)),
            flush=True,
        )
        with open(args.out, "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, default=str) + "\n")
    print("WROTE", args.out, len(recs))


if __name__ == "__main__":
    main()
