#!/usr/bin/env python3
"""S00 GPU 健康冒烟 — torch 电池（S00.2 项 1-4 + 7）。增量显存 ≤256MiB。"""
import json, sys, time
import torch

R = {"schema": "qir-bf16-1.2/s00-smoke-torch/1"}
fails = []

def record(name, ok, **kw):
    R[name] = {"status": "PASS" if ok else "FAIL", **kw}
    if not ok:
        fails.append(name)
    print(json.dumps({name: R[name]}, default=str))

free0 = torch.cuda.mem_get_info()[0] / 2**20
R["vram_free_before_mib"] = round(free0)

# 1) 低显存 HIP Allocation/Free
try:
    blocks = []
    for _ in range(8):
        blocks.append(torch.empty(32 * 2**20 // 2, dtype=torch.bfloat16, device="cuda"))  # 32MiB each
    del blocks
    torch.cuda.synchronize()
    ok = True
except Exception as e:
    ok = False; record("alloc_free", ok, err=str(e))
else:
    record("alloc_free", ok, total_increment_mib=256)

# 2) 小型 BF16 Elementwise（数值验证：逐步 BF16 舍入参考——单次 FP32 舍入参考
#    与逐算子 BF16 舍入存在合法双重舍入差异，不构成 GPU 错误）
try:
    x = torch.linspace(-4, 4, 1 << 20, dtype=torch.float32, device="cuda").to(torch.bfloat16)
    y = (x * 1.25 + 0.5)
    step1 = (x.float() * 1.25).to(torch.bfloat16)      # 算子 1 舍入点
    step2 = (step1.float() + 0.5).to(torch.bfloat16)   # 算子 2 舍入点
    mism = (y != step2).sum().item()
    record("bf16_elementwise", mism == 0, mismatch=mism)
except Exception as e:
    record("bf16_elementwise", False, err=str(e))

# 3) 小型 BF16 GEMM（对 CPU 参考）
try:
    torch.manual_seed(7)
    a32 = torch.randn(512, 512); b32 = torch.randn(512, 512)
    ref = (a32.to(torch.bfloat16).float() @ b32.to(torch.bfloat16).float())
    c = (a32.to(torch.bfloat16).cuda() @ b32.to(torch.bfloat16).cuda()).float().cpu()
    rel = ((c - ref).norm() / ref.norm()).item()
    record("bf16_gemm_512", rel < 5e-2, rel_l2=rel, max_abs=float((c - ref).abs().max()))
except Exception as e:
    record("bf16_gemm_512", False, err=str(e))

# 4) HIP Event 计时验证
try:
    a = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda")
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(10):
        a @ b
    e.record(); torch.cuda.synchronize()
    ms_ = s.elapsed_time(e) / 10
    tf = 2 * 2048**3 / (ms_ / 1e3) / 1e12
    record("hip_event_timing", 0 < ms_ < 1e4, mean_ms=round(ms_, 4), tflops=round(tf, 2))
except Exception as e:
    record("hip_event_timing", False, err=str(e))

# 7) 重复小型 GPU 请求（稳定性：32 次交替 alloc/compute/free）
try:
    bad = 0
    for i in range(32):
        t = torch.full((4096,), i, dtype=torch.bfloat16, device="cuda")
        if (t.float().sum().item() != i * 4096):
            bad += 1
        del t
    torch.cuda.synchronize()
    record("repeat_small_requests", bad == 0, iterations=32, bad=bad)
except Exception as e:
    record("repeat_small_requests", False, err=str(e))

free1 = torch.cuda.mem_get_info()[0] / 2**20
R["vram_free_after_mib"] = round(free1)
R["summary"] = "PASS" if not fails else f"FAIL:{fails}"
print(json.dumps(R, indent=1))
sys.exit(0 if not fails else 1)
