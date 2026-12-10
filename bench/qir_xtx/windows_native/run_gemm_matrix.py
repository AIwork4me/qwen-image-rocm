
import sys, os, json, time, argparse, pathlib
import torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
import gemm_core as G

SHAPES = [(4096,4096,4096),(4096,24576,4096),(4096,4096,12288),
          (6912,4096,4096),(6912,24576,4096),(6912,4096,12288),
          (8160,4096,4096),(8160,24576,4096),(8160,4096,12288),
          (12288,4096,4096),(12288,24576,4096),(12288,4096,12288),
          (16384,4096,4096),(16384,24576,4096),(16384,4096,12288),
          (16512,4096,4096),(16512,24576,4096),(16512,4096,12288)]

ROLES = ["attention_projection","gate_up","down"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warm", type=int, default=10)
    ap.add_argument("--mnk", default=None, help="single shape MxNxK for smoke test")
    args = ap.parse_args()
    out = pathlib.Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    shapes = SHAPES
    if args.mnk:
        m,n,k = [int(v) for v in args.mnk.split("x")]; shapes=[(m,n,k)]
    recs = []
    torch.manual_seed(20261210)
    for si,(M,N,K) in enumerate(shapes):
        role = ROLES[si % 3]
        x = torch.randn(M,K,device=dev,dtype=torch.bfloat16)
        w = torch.randn(N,K,device=dev,dtype=torch.bfloat16)
        wt = w.t().contiguous()
        yA = torch.empty(M,N,device=dev,dtype=torch.bfloat16)
        yB = torch.empty(M,N,device=dev,dtype=torch.bfloat16)
        def armA(): torch.mm(x, w.t(), out=yA)
        def armB(): torch.mm(x, wt, out=yB)
        armA(); armB(); torch.cuda.synchronize()
        cmp = G.compare(yA, yB)
        tA = [G.event_time(armA, n=args.iters, warm=1) for _ in range(3)] if False else None
        # three independent batches, alternating order (ABBA)
        a_samples, b_samples = [], []
        for rep in range(3):
            if rep % 2 == 0:
                a_samples.append(G.event_time(armA, n=args.iters, warm=args.warm))
                b_samples.append(G.event_time(armB, n=args.iters, warm=args.warm))
            else:
                b_samples.append(G.event_time(armB, n=args.iters, warm=args.warm))
                a_samples.append(G.event_time(armA, n=args.iters, warm=args.warm))
        flops = 2*M*N*K
        rec = {"schema":"qir-xtx-gemm/1","shape":{"M":M,"N":N,"K":K},"role":role,
               "platform":"windows_native","rocm":"7.14.1","torch":torch.__version__,
               "arm_A":"torch_mm_TN_hipblaslt_stock","arm_B":"torch_mm_NN_pretransposed",
               "A_batches_ms":a_samples,"B_batches_ms":b_samples,
               "A_median_ms":sorted(a_samples)[1],"B_median_ms":sorted(b_samples)[1],
               "A_tflops":flops/(sorted(a_samples)[1]/1000)/1e12,
               "B_tflops":flops/(sorted(b_samples)[1]/1000)/1e12,
               "speedup_B_vs_A":sorted(a_samples)[1]/sorted(b_samples)[1],
               "cmp_TN_vs_NN":cmp,
               "sha256_TN":G.tensor_sha256(yA),"sha256_NN":G.tensor_sha256(yB),
               "max_mem_alloc_bytes":torch.cuda.max_memory_allocated(),
               "sampled_at":time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        recs.append(rec)
        with open(out,"a",encoding="utf-8") as f: f.write(json.dumps(rec)+"\n")
        print(json.dumps({k:rec[k] for k in ["shape","role","A_median_ms","B_median_ms","A_tflops","speedup_B_vs_A"]} |
                         {"raw_equal":cmp["raw_bytes_equal"],"max_abs":cmp["max_abs_err"]}), flush=True)
        del x,w,wt,yA,yB; torch.cuda.empty_cache()
    print("DONE", len(recs))
if __name__ == "__main__": main()
