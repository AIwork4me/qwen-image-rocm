
"""Portable GEMM qualification core (platform-independent).

Math contract: Y[m,n] = sum_k X[m,k] * W[n,k]   (torch: Y = X @ W.T)
rocBLAS is column-major, so the equivalent call uses
  m=N, n=M, k=K, transa=T (A=W viewed as KxN), transb=N (B=X viewed as KxM),
  C=Y viewed as NxM column-major, lda=ldb=ldc=K/N as appropriate.
"""
import ctypes, hashlib, json, time
from dataclasses import dataclass, asdict

DATATYPE = {"f16": 150, "f32": 151, "f64": 152, "bf16": 160}
OP = {"none": 111, "transpose": 112}

@dataclass(frozen=True)
class GemmShape:
    M: int; N: int; K: int
    def key(self): return f"{self.M}x{self.N}x{self.K}"

def sha256_bytes(b): return hashlib.sha256(b).hexdigest()

def tensor_sha256(t):
    import torch
    a = t.detach().contiguous().view(torch.uint8).cpu().numpy()
    return sha256_bytes(a.tobytes())

def compare(a, b):
    """Raw-byte and value comparison between two bf16 tensors."""
    import torch
    def info(t):
        u = t.detach().contiguous().view(torch.uint8).cpu().numpy()
        return sha256_bytes(u.tobytes()), u.tobytes()
    ha, ba = info(a); hb, bb = info(b)
    diff_bytes = sum(1 for x, y in zip(ba, bb) if x != y)
    af = a.float(); bf = b.float()
    d = (af - bf).abs()
    ndiff = int((d > 0).sum().item())
    return {
        "sha256_a": ha, "sha256_b": hb, "raw_bytes_equal": ba == bb,
        "differing_bytes": diff_bytes, "n_elements": a.numel(),
        "differing_elements": ndiff,
        "max_abs_err": float(d.max().item()) if a.numel() else 0.0,
        "rmse": float(torch.sqrt((d * d).mean()).item()) if a.numel() else 0.0,
        "finite_a": bool(torch.isfinite(a).all()), "finite_b": bool(torch.isfinite(b).all()),
        "max_abs_a": float(af.abs().max().item()) if a.numel() else 0.0,
    }

class Rocblas:
    """Minimal rocBLAS gemm_ex binding (BF16 in, FP32 accumulate, BF16 out)."""
    def __init__(self, dll_path):
        self.lib = ctypes.WinDLL(dll_path) if "\\\\" in dll_path or ":" in dll_path else ctypes.CDLL(dll_path)
        L = self.lib
        L.rocblas_create_handle.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        L.rocblas_create_handle.restype = ctypes.c_int
        L.rocblas_destroy_handle.argtypes = [ctypes.c_void_p]
        L.rocblas_destroy_handle.restype = ctypes.c_int
        L.rocblas_set_stream.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.rocblas_set_stream.restype = ctypes.c_int
        L.rocblas_gemm_ex.restype = ctypes.c_int
        self.handle = ctypes.c_void_p()
        rc = L.rocblas_create_handle(ctypes.byref(self.handle))
        if rc != 0:
            raise RuntimeError(f"rocblas_create_handle rc={rc}")

    def close(self):
        if self.handle:
            self.lib.rocblas_destroy_handle(self.handle)
            self.handle = None

    def gemm(self, x, w, out=None, transa="T", transb="N", algo=0, solution_index=0, stream=None):
        """x:(M,K) row-major, w:(N,K) row-major or (K,N) if transa='N'. Returns out (M,N)."""
        import torch
        M, K = x.shape
        N = w.shape[0] if transa == "T" else w.shape[1]
        if out is None:
            out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        alpha = ctypes.c_float(1.0); beta = ctypes.c_float(0.0)
        lda = K; ldb = K; ldc = N
        if stream is not None:
            self.lib.rocblas_set_stream(self.handle, ctypes.c_void_p(stream))
        rc = self.lib.rocblas_gemm_ex(
            self.handle,
            OP["transpose"] if transa == "T" else OP["none"],
            OP["transpose"] if transb == "T" else OP["none"],
            ctypes.c_int(N), ctypes.c_int(M), ctypes.c_int(K),
            ctypes.byref(alpha),
            ctypes.c_void_p(w.data_ptr()), ctypes.c_int(DATATYPE["bf16"]), ctypes.c_int(lda),
            ctypes.c_void_p(x.data_ptr()), ctypes.c_int(DATATYPE["bf16"]), ctypes.c_int(ldb),
            ctypes.byref(beta),
            ctypes.c_void_p(out.data_ptr()), ctypes.c_int(DATATYPE["bf16"]), ctypes.c_int(ldc),
            ctypes.c_void_p(out.data_ptr()), ctypes.c_int(DATATYPE["bf16"]), ctypes.c_int(ldc),
            ctypes.c_int(DATATYPE["f32"]), ctypes.c_int(algo), ctypes.c_int(solution_index), ctypes.c_uint32(0))
        if rc != 0:
            raise RuntimeError(f"rocblas_gemm_ex rc={rc} shape={M}x{N}x{K} transa={transa} sol={solution_index}")
        return out

def cpu_oracle(x, w, out_dtype="float64"):
    import torch
    return (x.to(torch.float64) @ w.to(torch.float64).t())

def event_time(fn, n=30, warm=10):
    import torch
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / n

def summarize(samples):
    import statistics as st
    return {"n": len(samples), "median_ms": st.median(samples), "min_ms": min(samples),
            "max_ms": max(samples), "mean_ms": st.mean(samples),
            "cv": (st.pstdev(samples) / st.mean(samples)) if len(samples) > 1 and st.mean(samples) else None}
