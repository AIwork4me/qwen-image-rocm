"""QIR numerical qualification: tensor hashes, dtype-aware error metrics, traces.

A trace directory contains t{idx:04d}_s{sigma:.6f}.pt files written by the
qir_fusion custom node. Each record has x (pre-update latent), context
(text conditioning), timestep (sigma), out (model noise prediction).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

DTYPE_CODE = {
    torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16",
    torch.int8: "int8", torch.uint8: "u8",
}


def tensor_digest(t: torch.Tensor) -> str:
    t = t.detach().contiguous().cpu()
    h = hashlib.sha256()
    h.update(str(tuple(t.shape)).encode())
    h.update(str(t.dtype).encode())
    h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def ordered_ints(t: torch.Tensor) -> torch.Tensor:
    """Map IEEE float bits (fp16/bf16/fp32) to a monotone integer ordering."""
    t = t.detach().cpu()
    if t.dtype == torch.bfloat16:
        u = t.view(torch.int16).to(torch.int32) & 0xFFFF
        bits = 16
    elif t.dtype == torch.float16:
        u = t.view(torch.int16).to(torch.int32) & 0xFFFF
        bits = 16
    elif t.dtype == torch.float32:
        u = t.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        bits = 32
    else:
        raise TypeError(f"ulp not defined for {t.dtype}")
    sign = (u >> (bits - 1)) & 1
    mask = (1 << bits) - 1
    return torch.where(sign.bool(), mask - u, u | (1 << (bits - 1)))


def ulp_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    if a.dtype != b.dtype or a.shape != b.shape:
        return {"ulp_defined": False, "reason": "dtype/shape mismatch"}
    if not a.dtype.is_floating_point:
        return {"ulp_defined": False, "reason": "non-float"}
    oa, ob = ordered_ints(a), ordered_ints(b)
    d = (oa - ob).abs().to(torch.float64)
    d = d[torch.isfinite(a.detach().cpu().float()) & torch.isfinite(b.detach().cpu().float())]
    if d.numel() == 0:
        return {"ulp_defined": False, "reason": "no finite values"}
    q = torch.quantile(d, torch.tensor([0.5, 0.9, 0.99, 0.999], dtype=torch.float64))
    return {
        "ulp_defined": True,
        "ulp_max": int(d.max().item()),
        "ulp_mean": float(d.mean().item()),
        "ulp_p50": int(q[0].item()), "ulp_p90": int(q[1].item()),
        "ulp_p99": int(q[2].item()), "ulp_p999": int(q[3].item()),
        "ulp_exact_frac": float((d == 0).float().mean().item()),
    }


def compare_tensors(a: torch.Tensor, b: torch.Tensor, label: str = "") -> dict:
    a = a.detach().cpu()
    b = b.detach().cpu()
    out = {"label": label, "shape_a": list(a.shape), "shape_b": list(b.shape),
           "dtype_a": DTYPE_CODE.get(a.dtype, str(a.dtype)),
           "dtype_b": DTYPE_CODE.get(b.dtype, str(b.dtype)),
           "sha256_a": tensor_digest(a), "sha256_b": tensor_digest(b)}
    out["bitwise_equal"] = out["sha256_a"] == out["sha256_b"]
    if a.shape != b.shape or a.dtype != b.dtype:
        out["comparable"] = False
        return out
    out["comparable"] = True
    af = a.float()
    bf = b.float()
    finite = torch.isfinite(af) & torch.isfinite(bf)
    out["nan_a"] = int(torch.isnan(af).sum().item())
    out["nan_b"] = int(torch.isnan(bf).sum().item())
    out["inf_a"] = int(torch.isinf(af).sum().item())
    out["inf_b"] = int(torch.isinf(bf).sum().item())
    d = (af - bf).abs()
    out["max_abs"] = float(d[finite].max().item()) if finite.any() else None
    out["mean_abs"] = float(d[finite].mean().item()) if finite.any() else None
    out["rmse"] = (
        float(torch.sqrt(((af - bf)[finite] ** 2).mean()).item()) if finite.any() else None
    )
    denom = bf[finite].abs()
    out["max_rel"] = float((d[finite] / (denom + 1e-12)).max().item()) if finite.any() else None
    if finite.any() and af[finite].numel() > 1:
        x = af[finite].flatten()
        y = bf[finite].flatten()
        out["cosine"] = float(torch.nn.functional.cosine_similarity(x, y, dim=0).item())
    if a.dtype.is_floating_point:
        out.update(ulp_stats(a, b))
    return out


def load_trace(d: str | Path) -> list[dict]:
    recs = []
    for p in sorted(Path(d).glob("t*.pt")):
        rec = torch.load(p, map_location="cpu", weights_only=False)
        rec["file"] = p.name
        recs.append(rec)
    return recs


def segment_sequences(recs: list[dict]) -> list[list[dict]]:
    """Split ordered model calls into sampling sequences at sigma increases."""
    seqs = []
    cur = []
    for r in recs:
        if cur and r["timestep"] > cur[-1]["timestep"] + 1e-6:
            seqs.append(cur)
            cur = []
        cur.append(r)
    if cur:
        seqs.append(cur)
    return seqs


def compare_traces(dir_a, dir_b, out_json, block_trace=False) -> dict:
    a = load_trace(dir_a)
    b = load_trace(dir_b)
    sa = segment_sequences(a)
    sb = segment_sequences(b)
    result = {"dir_a": str(dir_a), "dir_b": str(dir_b),
              "calls_a": len(a), "calls_b": len(b),
              "sequences_a": [len(s) for s in sa],
              "sequences_b": [len(s) for s in sb],
              "sequence_diffs": []}
    for si, (x, y) in enumerate(zip(sa, sb)):
        if len(x) != len(y):
            result["sequence_diffs"].append({"sequence": si, "status": "length_mismatch",
                                            "len_a": len(x), "len_b": len(y)})
            continue
        steps = []
        for k, (r1, r2) in enumerate(zip(x, y)):
            steps.append({
                "step": k,
                "sigma_a": r1["timestep"], "sigma_b": r2["timestep"],
                "input": compare_tensors(r1["x"], r2["x"], f"s{k}.x"),
                "context": compare_tensors(r1["context"], r2["context"], f"s{k}.context"),
                "output": compare_tensors(r1["out"], r2["out"], f"s{k}.out"),
            })
        result["sequence_diffs"].append({"sequence": si, "status": "compared", "steps": steps})
    if block_trace:
        import glob
        blocks = []
        for p in sorted(glob.glob(str(Path(dir_a) / "block_*.pt"))):
            q = Path(dir_b) / Path(p).name
            if not q.exists():
                continue
            ra = torch.load(p, map_location="cpu", weights_only=False)
            rb = torch.load(q, map_location="cpu", weights_only=False)
            blocks.append({"file": Path(p).name,
                           "out": compare_tensors(ra["out"], rb["out"], Path(p).name)})
        result["block_diffs"] = blocks
    Path(out_json).write_text(json.dumps(result, indent=2))
    return result
