
#!/usr/bin/env python3
"""A/B operator benchmark on the target host. Stock vs table candidate."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qir_xtx import guard

DEFAULT_SHAPES = [(4096,4096,4096),(8160,4096,4096),(12288,4096,4096),(16384,4096,4096)]

def evt(t, fn, n, warm):
    for _ in range(warm): fn()
    t.cuda.synchronize()
    s = t.cuda.Event(True); e = t.cuda.Event(True); s.record()
    for _ in range(n): fn()
    e.record(); t.cuda.synchronize()
    return s.elapsed_time(e) / n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=None, help="MxNxK,MxNxK")
    ap.add_argument("--iters", type=int, default=30); ap.add_argument("--warm", type=int, default=10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch
    shapes = DEFAULT_SHAPES if not a.shapes else [tuple(int(x) for x in s.split("x")) for s in a.shapes.split(",")]
    rows = []
    for (M,N,K) in shapes:
        x = torch.randn(M,K,device="cuda",dtype=torch.bfloat16)
        w = torch.randn(N,K,device="cuda",dtype=torch.bfloat16)
        y = torch.empty(M,N,device="cuda",dtype=torch.bfloat16)
        def step(x=x, w=w, y=y):
            torch.mm(x, w.t(), out=y)
        ms = evt(torch, step, a.iters, a.warm)
        rows.append({"M":M,"N":N,"K":K,"stock_ms":round(ms,4),"tflops":round(2*M*N*K/(ms/1000)/1e12,2)})
        del x,w,y; torch.cuda.empty_cache()
    out = {"schema":"qir-xtx-bench-ab/1","gpu":guard.gpu_identity(),"rows":rows,
           "candidate":"none (no qualified solution table on this host)"}
    if a.out: Path(a.out).write_text(json.dumps(out,indent=1),encoding="utf-8")
    print(json.dumps(out,indent=1)); return 0

if __name__ == "__main__":
    raise SystemExit(main())
