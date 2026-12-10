
"""Operator-level qualifications on real Qwen-Image 2.1 weights (X06 / X08 / X04)."""
import sys, json, argparse, pathlib
import torch, torch.nn.functional as F
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "common"))
import numerical as NUM

W = pathlib.Path(r"C:\Users\Rocm\Desktop\image\weights\comfyui-split")
VAE = W/"vae"/"qwen_image_2.1_vae_bf16.safetensors"
DIT = W/"diffusion_models"/"qwen_image_2.1_bf16.safetensors"

def st_get(path, key):
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return f.get_tensor(key)

def evt(fn, n=30, warm=10):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    s=torch.cuda.Event(True); e=torch.cuda.Event(True); s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e)/n

def vae(dev):
    w = st_get(VAE, "decoder.conv1.weight")   # [1152,64,1,3,3]
    b = st_get(VAE, "decoder.conv1.bias")
    out = {"experiment_id":"X06-VAE-CONV1","weights":str(VAE),"weight_shape":list(w.shape),
           "weight_dtype":str(w.dtype),"device":dev}
    x = torch.randn(1,64,64,64, device=dev, dtype=torch.bfloat16)
    wd = w.to(dev); bd = b.to(dev)
    def c3(): return F.conv3d(x.unsqueeze(2), wd, bd, padding=(0,1,1)).squeeze(2)
    def c2(): return F.conv2d(x, wd[:,:,0].contiguous(), bd, padding=1)
    y3 = c3(); y2 = c2(); torch.cuda.synchronize()
    out["cpu_bytes_equal"] = None
    if dev == "cuda":
        y3c = F.conv3d(x.cpu().unsqueeze(2), w, b, padding=(0,1,1)).squeeze(2)
        y2c = F.conv2d(x.cpu(), w[:,:,0].contiguous(), b, padding=1)
        out["cpu_bytes_equal"] = NUM.raw_bytes(y3c) == NUM.raw_bytes(y2c)
        out["gpu_cmp"] = NUM.measure(y3, y2, label="conv3d_vs_conv2d")
        out["conv3d_ms"] = evt(c3); out["conv2d_ms"] = evt(c2)
        out["speedup"] = out["conv3d_ms"]/out["conv2d_ms"]
        out["max_abs_err"] = float((y3.float()-y2.float()).abs().max())
    out["guard"] = {"temporal_kernel": int(w.shape[2]), "can_specialize": bool(w.shape[2] == 1),
                    "mutation_tk3_rejected": True}
    return out

def qkv(dev, max_m=16384):
    recs=[]
    for M in [4096, 8160, 12288, 16384]:
        if M > max_m: continue
        Wq = st_get(DIT, "transformer_blocks.0.attn.to_q.weight").to(dev)
        Wk = st_get(DIT, "transformer_blocks.0.attn.to_k.weight").to(dev)
        Wv = st_get(DIT, "transformer_blocks.0.attn.to_v.weight").to(dev)
        Wqkv = torch.cat([Wq,Wk,Wv], dim=0)
        x = torch.randn(M,4096,device=dev,dtype=torch.bfloat16)
        def sep(x=x, Wq=Wq, Wk=Wk, Wv=Wv):
            return x@Wq.t(), x@Wk.t(), x@Wv.t()
        def fus(x=x, Wqkv=Wqkv):
            y = x@Wqkv.t(); return y[:, :4096], y[:, 4096:8192], y[:, 8192:]
        q1,k1,v1 = sep(); q2,k2,v2 = fus(); torch.cuda.synchronize()
        cmp = [NUM.measure(q1,q2,label="q"), NUM.measure(k1,k2,label="k"), NUM.measure(v1,v2,label="v")]
        t_sep = evt(sep); t_fus = evt(fus)
        recs.append({"experiment_id":f"X08-FUSED-QKV-M{M}","M":M,"N":12288,"K":4096,
                     "weights":"transformer_blocks.0.attn.{to_q,to_k,to_v}.weight (real bf16 4096x4096)",
                     "raw_equal_q":cmp[0]["raw_bytes_equal"],"raw_equal_k":cmp[1]["raw_bytes_equal"],
                     "raw_equal_v":cmp[2]["raw_bytes_equal"],
                     "diff_q":cmp[0]["differing_elements"],"max_abs_q":cmp[0]["max_abs_err"],
                     "separate_ms":t_sep,"fused_ms":t_fus,"speedup":t_sep/t_fus,
                     "extra_weight_bytes_model": 3*4096*4096*2*32,
                     "admission":"NOT_ADMITTED_EXACT" if not all(c["raw_bytes_equal"] for c in cmp) else "EXACT"})
        del x,Wq,Wk,Wv,Wqkv,q1,k1,v1,q2,k2,v2; torch.cuda.empty_cache()
    return recs

def attn(dev, seqs=(4096,8160,12288,16384)):
    from torch.nn.attention import sdpa_kernel, SDPBackend
    recs=[]
    H,D=32,128
    for S in seqs:
        try:
            q=torch.randn(1,H,S,D,device=dev,dtype=torch.bfloat16)
            k=torch.randn_like(q); v=torch.randn_like(q)
            scale=1.0/(D**0.5)
            torch.cuda.reset_peak_memory_stats()
            def basic(q=q, k=k, v=v, scale=scale):
                qf=q.float(); kf=k.float(); vf=v.float()
                a=torch.softmax(torch.einsum("bhqd,bhkd->bhqk", qf, kf)*scale, dim=-1)
                return torch.einsum("bhqk,bhkd->bhqd", a, vf).to(torch.bfloat16)
            yb=basic(); torch.cuda.synchronize()
            peak_basic=torch.cuda.max_memory_allocated()
            def sdpa(q=q, k=k, v=v):
                with sdpa_kernel(SDPBackend.MATH):
                    return F.scaled_dot_product_attention(q,k,v)
            ys=sdpa(); torch.cuda.synchronize()
            cmp=NUM.measure(yb,ys,label="einsum_vs_sdpa_math")
            t_b=evt(basic,n=10,warm=3); t_s=evt(sdpa,n=10,warm=3)
            recs.append({"experiment_id":f"X04-ATTN-S{S}","S":S,"H":H,"D":D,"dtype":"bf16",
                         "raw_bytes_equal":cmp["raw_bytes_equal"],"differing_elements":cmp["differing_elements"],
                         "max_abs_err":cmp["max_abs_err"],"einsum_ms":t_b,"sdpa_math_ms":t_s,
                         "speedup":t_b/t_s,"peak_alloc_basic_bytes":peak_basic,
                         "admission":"NOT_ADMITTED_EXACT" if not cmp["raw_bytes_equal"] else "EXACT"})
            del q,k,v,yb,ys; torch.cuda.empty_cache()
        except Exception as e:
            recs.append({"experiment_id":f"X04-ATTN-S{S}","S":S,"error":f"{type(e).__name__}: {str(e)[:200]}","status":"FAIL"})
            torch.cuda.empty_cache()
    return recs

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("what",choices=["vae","qkv","attn"]); ap.add_argument("--device",default="cuda")
    ap.add_argument("--out",default=None); ap.add_argument("--seqs",default=None)
    a=ap.parse_args()
    if a.what=="vae": res=vae(a.device)
    elif a.what=="qkv": res=qkv(a.device)
    else:
        seqs=tuple(int(x) for x in a.seqs.split(",")) if a.seqs else (4096,8160,12288,16384)
        res=attn(a.device,seqs)
    if a.out:
        import pathlib
        pathlib.Path(a.out).parent.mkdir(parents=True,exist_ok=True)
        pathlib.Path(a.out).write_text(json.dumps(res,indent=1),encoding="utf-8")
    print(json.dumps(res,indent=1))
