"""R08 native GEMM qualification on ROCm 10.2 (stock-first, failure-tolerant).

Per shape this records, independently:
  A. platform stock BF16 matmul (torch) - performance + output identity
  B. stock with hipBLASLt preferred backend - performance + raw-byte vs A
  C. explicit rocBLAS gemm_ex T - real return code (BF16 may be rc=2 not_implemented)
  D. CPU FP64 oracle residual for smaller shapes
No single failure aborts the shape or the run.
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

M_LIST = [4096, 6912, 8160, 12288, 16384, 16512]
ROLES = [("attention_projection", 4096, 4096), ("gate_up", 24576, 4096), ("down", 4096, 12288)]
PRIORITY = [
    (8160, 4096, 4096),
    (12288, 4096, 4096),
    (16384, 4096, 4096),
    (16384, 24576, 4096),
    (16384, 4096, 12288),
    (4096, 4096, 4096),
]


def rocblas_dll():
    import site

    cands = []
    for sp in list(site.getsitepackages()):
        cands.append(os.path.join(sp, "_rocm_sdk_libraries", "bin", "rocblas.dll"))
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shapes", default="priority", choices=["priority", "all", "one"])
    ap.add_argument("--m", type=int, default=4096)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--warm", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--oracle-max-m", type=int, default=8192)
    args = ap.parse_args()

    import torch

    from gemm_core import compare, summarize

    def bench(fn):
        for _ in range(args.warm):
            fn()
        torch.cuda.synchronize()
        raw = []
        for _ in range(args.batches):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(args.iters):
                fn()
            e.record()
            torch.cuda.synchronize()
            raw.append(s.elapsed_time(e) / args.iters)
        return summarize(raw), [round(x, 4) for x in raw]

    if args.shapes == "all":
        todo = [(m, n, k, role) for m in M_LIST for role, n, k in ROLES]
    elif args.shapes == "one":
        todo = [(args.m, args.n, args.k, "custom")]
    else:
        todo = [(m, n, k, "priority") for m, n, k in PRIORITY]

    dll = rocblas_dll()
    rb = None
    rb_error = None
    try:
        from gemm_core import Rocblas

        rb = Rocblas(dll) if dll else None
    except Exception as exc:
        rb_error = "%s: %s" % (type(exc).__name__, exc)

    recs = []
    for m, n, k, role in todo:
        rec = {
            "M": m,
            "N": n,
            "K": k,
            "role": role,
            "dtype": "bfloat16",
            "torch": torch.__version__,
            "hip": torch.version.hip,
            "rocm_sdk": "10.2.0",
            "platform": "windows_native",
            "rocblas_dll": dll,
            "details": {},
        }
        flops = 2 * m * n * k
        try:
            torch.manual_seed(1234)
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)

            t0 = time.time()
            y_stock = x @ w.t()
            torch.cuda.synchronize()
            rec["details"]["stock_first_call_s"] = round(time.time() - t0, 3)
            xa, wa = x, w
            st_sum, st_raw = bench(lambda: xa @ wa.t())
            rec["stock"] = {
                "status": "EXECUTED",
                "median_ms": st_sum["median_ms"],
                "batches_ms": st_raw,
                "tflops": round(flops / (st_sum["median_ms"] / 1e3) / 1e12, 2),
                "cv": st_sum["cv"],
            }

            # B: prefer hipBLASLt (may be unsupported on Windows)
            try:
                prev = torch.backends.cuda.preferred_blas_library()
                torch.backends.cuda.preferred_blas_library("hipblaslt")
                y_lt = x @ w.t()
                torch.cuda.synchronize()
                cmp_lt = compare(y_stock, y_lt)
                xb, wb = x, w
                lt_sum, lt_raw = bench(lambda: xb @ wb.t())
                rec["hipblaslt_preferred"] = {
                    "status": "EXECUTED",
                    "previous": str(prev),
                    "median_ms": lt_sum["median_ms"],
                    "batches_ms": lt_raw,
                    "tflops": round(flops / (lt_sum["median_ms"] / 1e3) / 1e12, 2),
                    "raw_bytes_equal_to_stock": cmp_lt["raw_bytes_equal"],
                    "differing_elements": cmp_lt["differing_elements"],
                    "max_abs_err": cmp_lt["max_abs_err"],
                }
                torch.backends.cuda.preferred_blas_library(prev)
                del y_lt
            except Exception as exc:
                rec["hipblaslt_preferred"] = {
                    "status": "FAILED",
                    "error": "%s: %s" % (type(exc).__name__, str(exc)[:300]),
                }

            if m <= args.oracle_max_m:
                y64 = x.to(torch.float64) @ w.to(torch.float64).t()
                rec["details"]["oracle"] = {"max_abs_err_stock": (y_stock.to(torch.float64) - y64).abs().max().item()}

            # C: explicit rocBLAS
            if rb is None:
                rec["rocblas_explicit"] = {"status": "UNAVAILABLE", "error": rb_error}
            else:
                try:
                    y_rb = rb.gemm(x, w, transa="T")
                    torch.cuda.synchronize()
                    cmp_rb = compare(y_stock, y_rb)
                    xc, wc = x, w
                    rb_sum, rb_raw = bench(lambda: rb.gemm(xc, wc, transa="T", out=y_rb))
                    rec["rocblas_explicit"] = {
                        "status": "EXECUTED",
                        "median_ms": rb_sum["median_ms"],
                        "batches_ms": rb_raw,
                        "tflops": round(flops / (rb_sum["median_ms"] / 1e3) / 1e12, 2),
                        "raw_bytes_equal_to_stock": cmp_rb["raw_bytes_equal"],
                        "differing_elements": cmp_rb["differing_elements"],
                        "max_abs_err": cmp_rb["max_abs_err"],
                    }
                    del y_rb
                except RuntimeError as exc:
                    msg = str(exc)
                    rc = None
                    if "rc=" in msg:
                        rc = int(msg.split("rc=")[1].split()[0])
                    rec["rocblas_explicit"] = {
                        "status": "FAILED_NOT_IMPLEMENTED" if rc == 2 else "FAILED",
                        "rocblas_rc": rc,
                        "error": msg[:300],
                    }
            rec["status"] = "EXECUTED"
            del x, w, y_stock
            torch.cuda.empty_cache()
        except Exception as exc:
            rec["status"] = "FAILED"
            rec["error"] = (type(exc).__name__ + ": " + str(exc))[:500]
        recs.append(rec)
        print(
            "M=%-6d N=%-6d K=%-6d stock=%-7s TF rb=%s"
            % (m, n, k, rec.get("stock", {}).get("tflops", "-"), (rec.get("rocblas_explicit") or {}).get("status")),
            flush=True,
        )
        with open(args.out, "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, default=str) + "\n")
    if rb is not None:
        rb.close()
    print("WROTE", args.out, len(recs))


if __name__ == "__main__":
    main()
