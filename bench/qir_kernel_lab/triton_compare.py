"""B06: comfy_kitchen HIP vs Triton INT8 linear on real Qwen shapes."""

import json
import statistics
import sys

import comfy_kitchen as ck
import torch
from comfy_kitchen.registry import registry

shapes = [("square", 4096, 4096, 4096), ("gate_up", 4096, 24576, 4096), ("down", 4096, 4096, 12288)]
out = []
for name, m, n, k in shapes:
    g = torch.Generator(device="cuda").manual_seed(5)
    a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    w = torch.randint(-128, 127, (n, k), dtype=torch.int8, device="cuda", generator=g)
    sb = torch.rand(n, device="cuda", generator=g) * 0.02 + 1e-3
    res = {}
    for backend in ["hip", "triton"]:
        try:
            with registry.use_backend(backend):
                for _ in range(3):
                    y = ck.int8_linear(
                        a, w, sb, None, torch.bfloat16, convrot=True, convrot_groupsize=256
                    )
                torch.cuda.synchronize()
                evs = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(10)]
                for x, z in evs:
                    x.record()
                    y = ck.int8_linear(
                        a, w, sb, None, torch.bfloat16, convrot=True, convrot_groupsize=256
                    )
                    z.record()
                torch.cuda.synchronize()
                ms = statistics.median(x.elapsed_time(z) for x, z in evs)
                res[backend] = {"ms": ms, "tops": 2 * m * n * k / (ms / 1000) / 1e12, "out": y}
        except Exception as e:
            res[backend] = {"error": repr(e)}
    rec = {"shape": name, "m": m, "n": n, "k": k}
    for b in ["hip", "triton"]:
        if "ms" in res.get(b, {}):
            rec[f"{b}_ms"] = round(res[b]["ms"], 4)
            rec[f"{b}_tops"] = round(res[b]["tops"], 2)
        else:
            rec[f"{b}_error"] = res.get(b, {}).get("error", "missing")
    if "out" in res.get("hip", {}) and "out" in res.get("triton", {}):
        rec["max_abs_diff"] = float(
            (res["hip"]["out"].float() - res["triton"]["out"].float()).abs().max()
        )
    print(json.dumps(rec), flush=True)
    out.append({k: v for k, v in rec.items()})
    del a, w, sb
    torch.cuda.empty_cache()
json.dump(
    out,
    open(sys.argv[1] if len(sys.argv) > 1 else "/opt/work/qir11/results/triton_compare.json", "w"),
    indent=1,
)
