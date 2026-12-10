
"""Strict numerical qualification for QIR-XTX-1.0.

EXACT is defined as raw-byte equality of the encoded tensor plus shape/dtype
identity. Value-level statistics are recorded but never promote a candidate.
"""
import hashlib
import torch

class QualificationError(Exception):
    def __init__(self, message, report=None):
        super().__init__(message)
        self.report = report

def raw_bytes(t):
    if not isinstance(t, torch.Tensor): raise QualificationError("not a tensor")
    return t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()

def sha256(t): return hashlib.sha256(raw_bytes(t)).hexdigest()

def _finite_ok(t):
    return bool(torch.isfinite(t).all()) if t.is_floating_point() else True

def compare(reference, candidate, *, dtype=None, shape=None, require_exact=True,
            allow_nan=False, label="candidate"):
    """Compare candidate against reference. Raises QualificationError on contract violation."""
    rep = {"label": label, "reference_sha256": None, "candidate_sha256": None,
           "raw_bytes_equal": False, "shape_equal": False, "dtype_equal": False,
           "finite_reference": None, "finite_candidate": None,
           "differing_elements": None, "max_abs_err": None, "rmse": None,
           "nan_count": None, "inf_count": None, "admission": None}
    if not isinstance(reference, torch.Tensor) or not isinstance(candidate, torch.Tensor):
        raise QualificationError("both operands must be tensors")
    if shape is not None and tuple(candidate.shape) != tuple(shape):
        raise QualificationError(f"{label}: shape {tuple(candidate.shape)} != contract {tuple(shape)}")
    if dtype is not None and candidate.dtype != dtype:
        raise QualificationError(f"{label}: dtype {candidate.dtype} != contract {dtype}")
    rep["shape_equal"] = tuple(reference.shape) == tuple(candidate.shape)
    rep["dtype_equal"] = reference.dtype == candidate.dtype
    if not rep["shape_equal"]: raise QualificationError(f"{label}: shape mismatch {reference.shape} vs {candidate.shape}")
    if not rep["dtype_equal"]: raise QualificationError(f"{label}: dtype mismatch {reference.dtype} vs {candidate.dtype}")
    rep["finite_reference"] = _finite_ok(reference); rep["finite_candidate"] = _finite_ok(candidate)
    rep["nan_count"] = int(torch.isnan(candidate).sum()) if candidate.is_floating_point() else 0
    rep["inf_count"] = int(torch.isinf(candidate).sum()) if candidate.is_floating_point() else 0
    if not rep["finite_candidate"] and not allow_nan:
        raise QualificationError(f"{label}: non-finite output (nan={rep['nan_count']}, inf={rep['inf_count']})")
    a = reference.float(); b = candidate.float()
    d = (a - b).abs()
    rep["differing_elements"] = int((d > 0).sum())
    rep["max_abs_err"] = float(d.max()) if d.numel() else 0.0
    rep["rmse"] = float(torch.sqrt((d * d).mean())) if d.numel() else 0.0
    rb, cb = raw_bytes(reference), raw_bytes(candidate)
    rep["raw_bytes_equal"] = rb == cb
    rep["reference_sha256"] = hashlib.sha256(rb).hexdigest()
    rep["candidate_sha256"] = hashlib.sha256(cb).hexdigest()
    if require_exact and not rep["raw_bytes_equal"]:
        rep["admission"] = "NOT_ADMITTED_EXACT"
        raise QualificationError(
            f"{label}: not byte-identical (differing_elements={rep['differing_elements']}, max_abs_err={rep['max_abs_err']})",
            report=rep)
    elif require_exact:
        rep["admission"] = "EXACT"
    else:
        rep["admission"] = "VALUE_EQUAL" if rep["max_abs_err"] == 0 else "VALUE_CLOSE"
    return rep

def measure(reference, candidate, **kw):
    """Never raises on mismatch; returns the full report (for negative-result evidence)."""
    kw["require_exact"] = False
    return compare(reference, candidate, **kw)

def detach_cpu(t): return t.detach().to("cpu")
