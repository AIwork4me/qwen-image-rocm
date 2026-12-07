"""Custom Triton GEMM exploration for gfx1100 (K03).

Computes C[M,N] = A[M,K] @ B[N,K]^T with row-major BF16 (FP32 accumulate) or
INT8 (INT32 accumulate). This is a correctness-checked research kernel; it is
not integrated into ComfyUI unless it beats the measured library ceiling.

Run: python kernels/rdna3/triton_gemm.py --dtype bf16 --m 4096 --n 4096 --k 4096
"""

from __future__ import annotations

import argparse
import statistics

import torch
import triton
import triton.language as tl


@triton.jit
def _matmul_kernel(A, B, C,
                   M, N, K,
                   sam, sak, sbn, sbk, scm, scn,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   GROUP_M: tl.constexpr, IS_INT8: tl.constexpr):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = (pid_m * BM + tl.arange(0, BM))
    offs_n = (pid_n * BN + tl.arange(0, BN))
    offs_k = tl.arange(0, BK)
    a_ptrs = A + offs_m[:, None] * sam + offs_k[None, :] * sak
    b_ptrs = B + offs_n[:, None] * sbn + offs_k[None, :] * sbk

    acc = tl.zeros((BM, BN), dtype=tl.int32 if IS_INT8 else tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs, mask=offs_k[None, :] < K - k * BK, other=0)
        b = tl.load(b_ptrs, mask=offs_k[None, :] < K - k * BK, other=0)
        acc += tl.dot(a, tl.trans(b))
        a_ptrs += BK * sak
        b_ptrs += BK * sbk

    c_ptrs = C + offs_m[:, None] * scm + offs_n[None, :] * scn
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=mask)


def launch(a, b, dtype, BM, BN, BK, warps, stages, group=8):
    M, K = a.shape
    N = b.shape[0]
    c = torch.empty((M, N), device=a.device,
                    dtype=torch.bfloat16 if dtype == "bf16" else torch.int32)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _matmul_kernel[grid](
        a, b, c, M, N, K,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BM=BM, BN=BN, BK=BK, GROUP_M=group, IS_INT8=(dtype == "int8"),
        num_warps=warps, num_stages=stages,
    )
    return c


def timed(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(iters):
        s = torch.cuda.Event(True)
        e = torch.cuda.Event(True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e))
    vals.sort()
    return statistics.median(vals), vals[int(0.95 * len(vals)) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["bf16", "int8"], default="bf16")
    ap.add_argument("--m", type=int, default=4096)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--k", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()
    M, N, K = args.m, args.n, args.k
    torch.manual_seed(0)
    if args.dtype == "bf16":
        a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * .1
        b = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * .1
        ref = a @ b.T
    else:
        a = torch.randint(-8, 8, (M, K), device="cuda", dtype=torch.int8)
        b = torch.randint(-8, 8, (N, K), device="cuda", dtype=torch.int8)
        ref = torch._int_mm(a, b.T)
    flops = 2 * M * N * K
    print(f"gfx={torch.cuda.get_device_properties(0).gcnArchName} {args.dtype} {M}x{N}x{K}")
    baseline_ms, _ = timed(lambda: (a @ b.T) if args.dtype == "bf16" else torch._int_mm(a, b.T),
                           warmup=5, iters=args.iters)
    print(f"torch baseline: {baseline_ms:.3f} ms {flops/baseline_ms/1e9:.1f} T(FL)OPS")
    configs = [
        (128, 128, 32, 8, 3), (128, 128, 64, 8, 3), (128, 64, 64, 4, 3),
        (64, 128, 64, 4, 3), (64, 64, 64, 4, 4), (128, 256, 64, 8, 3),
        (256, 128, 64, 8, 3), (128, 128, 128, 8, 2),
    ]
    best = None
    for cfg in configs:
        BM, BN, BK, w, st = cfg
        try:
            c = launch(a, b, args.dtype, BM, BN, BK, w, st)
            if args.dtype == "bf16":
                err = (c.float() - ref.float()).abs().max().item()
                ok = err < 0.5
            else:
                ok = torch.equal(c, ref)
                err = 0.0 if ok else 1.0
            if not ok:
                print(f"cfg {cfg} WRONG err={err}")
                continue
            ms, p95 = timed(lambda: launch(a, b, args.dtype, BM, BN, BK, w, st),
                            warmup=5, iters=args.iters)
            tf = flops / ms / 1e9
            print(f"cfg {cfg}: {ms:.3f} ms p95={p95:.3f} {tf:.1f} T(FL)OPS")
            if best is None or ms < best[1]:
                best = (cfg, ms, tf)
        except Exception as exc:  # noqa: BLE001
            print(f"cfg {cfg} ERROR {repr(exc)[:180]}")
    if best:
        print(f"BEST {best[0]} {best[1]:.3f} ms {best[2]:.1f} T(FL)OPS "
              f"vs torch {baseline_ms:.3f} ms "
              f"speedup={baseline_ms/best[1]:.2f}x")


if __name__ == "__main__":
    main()
