"""Explicit VRAM guards for QIR-KERNEL-2.0.

These guards deliberately do not implement tiling or quantization.  They only
make memory assumptions visible and fail closed when a configuration was never
qualified for the visible device.
"""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass


@dataclass
class MemoryReport:
    total_bytes: int
    free_bytes: int
    allocated_bytes: int
    reserved_bytes: int
    device_name: str
    gfx: str


def report() -> MemoryReport:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("no HIP GPU visible")
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    return MemoryReport(
        total_bytes=int(total),
        free_bytes=int(free),
        allocated_bytes=int(torch.cuda.memory_allocated(0)),
        reserved_bytes=int(torch.cuda.memory_reserved(0)),
        device_name=torch.cuda.get_device_name(0),
        gfx=str(getattr(props, "gcnArchName", "")),
    )


def is_24gb_class() -> bool:
    r = report()
    return 22_000_000_000 <= r.total_bytes <= 28_000_000_000


def require_free(bytes_required: int, margin: float = 0.05) -> None:
    r = report()
    need = int(bytes_required * (1.0 + margin))
    if r.free_bytes < need:
        raise MemoryError(
            f"QIR20 memory guard: free={r.free_bytes / 2**30:.2f}GiB "
            f"required={need / 2**30:.2f}GiB device={r.device_name}"
        )


def oom_retry(fn, retries: int = 1, cleanup=None):
    """Retry exactly ``retries`` times and surface the first failure in the log."""
    import torch

    failures = []
    for attempt in range(retries + 1):
        try:
            return fn()
        except torch.OutOfMemoryError as exc:
            failures.append(str(exc))
            if attempt >= retries:
                raise
            print(f"[qir20] OOM attempt={attempt + 1}/{retries + 1}; retrying", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            if cleanup is not None:
                cleanup()
    raise RuntimeError(json.dumps({"failures": failures}))
