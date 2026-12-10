
import torch, json, time
from torch.profiler import profile, ProfilerActivity
dev="cuda"
out={"schema":"qir-xtx-x00-caps2/1"}
# C03 corrected: wall-clock with explicit sync
res={}
for mb in (64,256):
    n=mb*1024*1024
    hp=torch.empty(n,dtype=torch.uint8,pin_memory=True); hp2=torch.empty(n,dtype=torch.uint8)
    d=torch.empty(n,dtype=torch.uint8,device=dev); h2=torch.empty(n,dtype=torch.uint8,pin_memory=True)
    def wall(fn,n=5):
        fn(); torch.cuda.synchronize(); t0=time.perf_counter()
        for _ in range(n): fn()
        torch.cuda.synchronize(); return (time.perf_counter()-t0)/n*1000
    def h2d_pin(d=d, hp=hp): d.copy_(hp, non_blocking=True)
    def d2h_pin(h2=h2, d=d): h2.copy_(d, non_blocking=True)
    def h2d_page(d=d, hp2=hp2): d.copy_(hp2, non_blocking=False)
    def d2h_page(hp2=hp2, d=d): hp2.copy_(d, non_blocking=False)
    r={"pinned_h2d_ms":wall(h2d_pin),
       "pinned_d2h_ms":wall(d2h_pin),
       "pageable_h2d_ms":wall(h2d_page),
       "pageable_d2h_ms":wall(d2h_page)}
    for k in list(r): r[k.replace("_ms","_GBs")]=round(mb/1024/(r[k]/1000),2)
    res[f"{mb}MiB"]=r
    del hp,hp2,d,h2; torch.cuda.empty_cache()
out["C03_h2d_d2h"]=res
# C17 profiler with use_cpu
a=torch.randn(4096,4096,device=dev,dtype=torch.bfloat16); b=torch.randn(4096,4096,device=dev,dtype=torch.bfloat16)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(5): a@b.t()
    torch.cuda.synchronize()
ev=[]
for e in prof.key_averages():
    if e.device_time_total>0:
        ev.append({"key":e.key[:150],"count":e.count,"cuda_time_us":round(e.device_time_total,1)})
ev=sorted(ev,key=lambda x:-x["cuda_time_us"])[:10]
out["C17_kernel_events"]=ev
print(json.dumps(out,indent=1)[:4000])
