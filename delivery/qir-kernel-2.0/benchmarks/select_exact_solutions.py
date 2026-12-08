#!/usr/bin/env python3
"""Quality-constrained rocBLAS solution selector (QIR-2.0).

For each real Qwen-Image 2.1 BF16 Linear shape:
  1. compute the stock PyTorch result C0;
  2. enumerate rocBLAS explicit solutions (rocblas_gemm_ex_get_solutions);
  3. run every solution on the SAME tensors and test torch.equal against C0;
  4. benchmark the bitwise survivors + stock with HIP events;
  5. select the fastest bitwise survivor.

Output JSONL is the raw algorithm-competition ledger; the chosen solution IDs
are the only values that may enter the product TunableOp CSV.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
from pathlib import Path

import torch

LIB_CANDIDATES = ("librocblas.so.5", "librocblas.so")
OP_N, OP_T = 111, 112
DT_F32, DT_BF16 = 151, 168


class Rocblas:
    def __init__(self):
        self.lib = None
        for name in LIB_CANDIDATES:
            try:
                self.lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if self.lib is None:
            raise RuntimeError("rocBLAS not found")
        L = self.lib
        L.rocblas_create_handle.restype = ctypes.c_int
        L.rocblas_create_handle.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        L.rocblas_destroy_handle.restype = ctypes.c_int
        L.rocblas_destroy_handle.argtypes = [ctypes.c_void_p]
        L.rocblas_set_stream.restype = ctypes.c_int
        L.rocblas_set_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.rocblas_gemm_ex.restype = ctypes.c_int
        L.rocblas_gemm_ex_get_solutions.restype = ctypes.c_int
        L.rocblas_get_version_string.restype = ctypes.c_int
        L.rocblas_get_version_string.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        buf = ctypes.create_string_buffer(256)
        L.rocblas_get_version_string(buf, len(buf))
        self.version = buf.value.decode()

    def __enter__(self):
        self.h = ctypes.c_void_p()
        if self.lib.rocblas_create_handle(ctypes.byref(self.h)) != 0:
            raise RuntimeError("rocblas_create_handle failed")
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        if self.lib.rocblas_set_stream(self.h, stream) != 0:
            raise RuntimeError("rocblas_set_stream failed")
        self.alpha = ctypes.c_float(1.0)
        self.beta = ctypes.c_float(0.0)
        return self

    def __exit__(self, *exc):
        self.lib.rocblas_destroy_handle(self.h)

    def call(self, w, x, c, m, n, k, sol, algo=1):
        rm, rn, rk = n, m, k  # C'[n,m] = W[n,k] * X[m,k]^T in column-major
        return self.lib.rocblas_gemm_ex(
            self.h,
            OP_T,
            OP_N,
            rm,
            rn,
            rk,
            ctypes.byref(self.alpha),
            ctypes.c_void_p(w.data_ptr()),
            DT_BF16,
            rk,
            ctypes.c_void_p(x.data_ptr()),
            DT_BF16,
            rk,
            ctypes.byref(self.beta),
            ctypes.c_void_p(c.data_ptr()),
            DT_BF16,
            rm,
            ctypes.c_void_p(c.data_ptr()),
            DT_BF16,
            rm,
            DT_F32,
            algo,
            sol,
            0,
        )

    def solutions(self, w, x, c, m, n, k):
        lst = ctypes.c_int(0)
        rm, rn, rk = n, m, k
        rc = self.lib.rocblas_gemm_ex_get_solutions(
            self.h,
            OP_T,
            OP_N,
            rm,
            rn,
            rk,
            ctypes.byref(self.alpha),
            ctypes.c_void_p(w.data_ptr()),
            DT_BF16,
            rk,
            ctypes.c_void_p(x.data_ptr()),
            DT_BF16,
            rk,
            ctypes.byref(self.beta),
            ctypes.c_void_p(c.data_ptr()),
            DT_BF16,
            rm,
            ctypes.c_void_p(c.data_ptr()),
            DT_BF16,
            rm,
            DT_F32,
            0,
            0,
            None,
            ctypes.byref(lst),
        )
        if rc != 0:
            raise RuntimeError(f"get_solutions size rc={rc}")
        arr = (ctypes.c_int * lst.value)()
        rc = self.lib.rocblas_gemm_ex_get_solutions(
            self.h,
            OP_T,
            OP_N,
            rm,
            rn,
            rk,
            ctypes.byref(self.alpha),
            ctypes.c_void_p(w.data_ptr()),
            DT_BF16,
            rk,
            ctypes.c_void_p(x.data_ptr()),
            DT_BF16,
            rk,
            ctypes.byref(self.beta),
            ctypes.c_void_p(c.data_ptr()),
            DT_BF16,
            rm,
            ctypes.c_void_p(c.data_ptr()),
            DT_BF16,
            rm,
            DT_F32,
            0,
            0,
            arr,
            ctypes.byref(lst),
        )
        if rc != 0:
            raise RuntimeError(f"get_solutions rc={rc}")
        return list(arr)


def _time(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    evs = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(iters)]
    for e0, e1 in evs:
        e0.record()
        fn()
        e1.record()
    torch.cuda.synchronize()
    return statistics.median(e0.elapsed_time(e1) for e0, e1 in evs)


def run_shape(rb: Rocblas, key: str, tokens: int, w, out_rows: int, k: int, iters: int):
    gen = torch.Generator(device="cuda").manual_seed(1234)
    x = torch.randn((tokens, k), device="cuda", dtype=torch.float32, generator=gen)
    x = x.to(torch.bfloat16).contiguous()
    c0 = torch.mm(x, w.t()).contiguous()
    c = torch.empty_like(c0)
    default_ms = _time(lambda: torch.mm(x, w.t(), out=c0))
    rows = []
    for sol in rb.solutions(w, x, c, tokens, out_rows, k):
        c.zero_()
        torch.cuda.synchronize()
        rc = rb.call(w, x, c, tokens, out_rows, k, sol)
        if rc != 0:
            rows.append({"sol": int(sol), "status": int(rc)})
            continue
        eq = bool(torch.equal(c, c0))
        md = 0.0 if eq else (c.float() - c0.float()).abs().max().item()
        ms = _time(lambda: rb.call(w, x, c, tokens, out_rows, k, sol), warmup=3, iters=iters)
        rows.append(
            {
                "tunable_key": key,
                "tokens": tokens,
                "weight_rows": out_rows,
                "k": k,
                "sol": int(sol),
                "bitwise": eq,
                "max_abs": md,
                "ms": ms,
                "tflops": 2 * tokens * out_rows * k / (ms * 1e-3) / 1e12,
            }
        )
    survivors = [r for r in rows if r.get("bitwise")]
    survivors.sort(key=lambda r: r["ms"])
    best = survivors[0] if survivors else None
    return {
        "key": key,
        "tokens": tokens,
        "weight_rows": out_rows,
        "k": k,
        "solutions": len(rows),
        "default_ms": default_ms,
        "best_bitwise": best,
        "stock_bitwise_survivors": len(survivors),
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--weights", default="/opt/work/models/diffusion_models/qwen_image_2.1_bf16.safetensors"
    )
    ap.add_argument("--tokens", default="4096,6912,8160,12288,16512")
    ap.add_argument("--roles", default="qkv,gate_up,down")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from safetensors import safe_open

    role_map = {
        "qkv": ("transformer_blocks.0.attn.to_q.weight", 4096, 4096),
        "gate_up": ("transformer_blocks.0.img_mlp.gate_up.weight", 24576, 4096),
        "down": ("transformer_blocks.0.img_mlp.out.weight", 4096, 12288),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with Rocblas() as rb, safe_open(a.weights, framework="pt", device="cpu") as f:
        for role in a.roles.split(","):
            wkey, n, k = role_map[role]
            w = f.get_tensor(wkey).to("cuda", torch.bfloat16).contiguous()
            for tok in (int(t) for t in a.tokens.split(",")):
                key = f"{n}x{tok}x{k}"
                print(f"[qir20] sweep role={role} key={key} solutions=...", flush=True)
                res = run_shape(rb, key, tok, w, n, k, a.iters)
                best = res["best_bitwise"]
                print(
                    f"[qir20] {key} default={res['default_ms']:.3f}ms "
                    f"best_bitwise={None if best is None else (best['sol'], round(best['ms'], 3))} "
                    f"survivors={res['stock_bitwise_survivors']}",
                    flush=True,
                )
                results.append(res)
            del w
            torch.cuda.empty_cache()
    with out.open("w") as fh:
        for res in results:
            for row in res["rows"]:
                fh.write(json.dumps({"role_key": res["key"], **row}) + "\n")
    summary = {
        "rocblas": rb.version,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "device": torch.cuda.get_device_name(0),
        "gfx": torch.cuda.get_device_properties(0).gcnArchName,
        "selection": [],
    }
    for res in results:
        best = res["best_bitwise"]
        summary["selection"].append(
            {
                "key": res["key"],
                "default_ms": res["default_ms"],
                "solution": None if best is None else best["sol"],
                "best_ms": None if best is None else best["ms"],
                "speedup_pct": None
                if best is None
                else round(100 * (1 - best["ms"] / res["default_ms"]), 3),
            }
        )
    (out.with_suffix(".summary.json")).write_text(json.dumps(summary, indent=2))
    print(f"wrote {out} and {out.with_suffix('.summary.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
