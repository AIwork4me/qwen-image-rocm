#!/usr/bin/env python3
"""Low-interference HIP Event profiler and operator microbenchmark for QIR-2.0.

Design rules
------------
* Events are pre-allocated from a pool; no allocation happens inside a timed
  region.
* Recording never synchronizes.  ``finish()`` synchronizes once and computes
  all intervals out of band.
* Inclusive and exclusive times are kept separate; exclusive time subtracts
  direct child intervals only on the same stream (no cross-stream guessing).
* GPU Event time is not CPU wall time.  The profiler reports both where
  relevant and records unattributed gaps.

CLI
---
  python hip_event_profiler.py selftest
  python hip_event_profiler.py gemm --shapes configs/qualified_shapes.json \
      --out evidence/GEMM_MICROBENCH_W7900.jsonl --warmup 10 --iters 30
  python hip_event_profiler.py attention --out evidence/ATTENTION_MICROBENCH.jsonl

The output JSONL follows the QIR-2.0 ledger schema; unavailable fields are
``null`` with a ``measurement_status`` that says why.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch


# ---------------------------------------------------------------------------
# Event pool and hierarchical recorder
# ---------------------------------------------------------------------------
class EventPool:
    def __init__(self, size: int = 4096):
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(size)]
        self.cursor = 0

    def take(self) -> torch.cuda.Event:
        if self.cursor >= len(self.events):
            raise RuntimeError("event pool exhausted; increase pool size")
        ev = self.events[self.cursor]
        self.cursor += 1
        return ev


@dataclass
class Interval:
    name: str
    level: int
    parent: int | None
    start: torch.cuda.Event
    end: torch.cuda.Event
    stream_id: int
    meta: dict = field(default_factory=dict)
    inclusive_ms: float | None = None
    exclusive_ms: float | None = None


class HierarchicalProfiler:
    """Records nested stage / step / block / operator intervals."""

    def __init__(self, pool_size: int = 8192, record_cpu: bool = False):
        self.pool = EventPool(pool_size)
        self.record_cpu = record_cpu
        self.intervals: list[Interval] = []
        self._stack: list[int] = []
        self._last_end: torch.cuda.Event | None = None
        self.cpu_ranges: list[tuple[str, float, float]] = []

    def range(self, name: str, level: int = 0, **meta):
        return _Range(self, name, level, meta)

    def _begin(self, name: str, level: int, meta: dict) -> int:
        if not torch.cuda.is_available():
            raise RuntimeError("HIP events require a GPU")
        stream_id = torch.cuda.current_stream().cuda_stream
        start = self.pool.take()
        end = self.pool.take()
        start.record()
        idx = len(self.intervals)
        self.intervals.append(
            Interval(
                name,
                level,
                self._stack[-1] if self._stack else None,
                start,
                end,
                stream_id,
                dict(meta),
            )
        )
        self._stack.append(idx)
        if self.record_cpu:
            self.cpu_ranges.append((name, time.perf_counter(), 0.0))
        return idx

    def _end(self, idx: int) -> None:
        ev = self.intervals[idx]
        ev.end.record()
        self._last_end = ev.end
        if self.record_cpu and self.cpu_ranges:
            name, t0, _ = self.cpu_ranges[-1]
            self.cpu_ranges[-1] = (name, t0, time.perf_counter())
        assert self._stack and self._stack[-1] == idx
        self._stack.pop()

    def finish(self) -> list[dict]:
        if self._last_end is not None:
            self._last_end.synchronize()
        else:
            torch.cuda.synchronize()
        for ev in self.intervals:
            ev.inclusive_ms = ev.start.elapsed_time(ev.end)
        children: dict[int, list[int]] = {}
        for i, ev in enumerate(self.intervals):
            if ev.parent is not None:
                children.setdefault(ev.parent, []).append(i)
        for i, ev in enumerate(self.intervals):
            child_ms = sum(
                self.intervals[c].inclusive_ms or 0.0
                for c in children.get(i, [])
                if self.intervals[c].stream_id == ev.stream_id
            )
            ev.exclusive_ms = max(0.0, (ev.inclusive_ms or 0.0) - child_ms)
        return [self._row(i, ev) for i, ev in enumerate(self.intervals)]

    def _row(self, idx: int, ev: Interval) -> dict:
        return {
            "record_index": idx,
            "operator_name": ev.name,
            "level": ev.level,
            "parent_index": ev.parent,
            "stream_id": f"0x{ev.stream_id:x}",
            "inclusive_ms": round(ev.inclusive_ms or 0.0, 6),
            "exclusive_ms": round(ev.exclusive_ms or 0.0, 6),
            "measurement_status": "GPU_EVENT",
            **ev.meta,
        }


class _Range:
    def __init__(self, profiler: HierarchicalProfiler, name: str, level: int, meta: dict):
        self.profiler = profiler
        self.name = name
        self.level = level
        self.meta = meta
        self.idx: int | None = None

    def __enter__(self):
        self.idx = self.profiler._begin(self.name, self.level, self.meta)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.profiler._end(self.idx)
        return False


# ---------------------------------------------------------------------------
# Single-call microbenchmark
# ---------------------------------------------------------------------------
def bench_call(
    fn: Callable[[], object],
    warmup: int = 10,
    iters: int = 30,
    stream: torch.cuda.Stream | None = None,
) -> dict:
    """Median / p95 HIP Event latency of one callable, pre-allocated events."""
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    stream = stream or torch.cuda.current_stream()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(iters)]
    for e0, e1 in events:
        e0.record(stream)
        fn()
        e1.record(stream)
    torch.cuda.synchronize()
    times = sorted(e0.elapsed_time(e1) for e0, e1 in events)
    return {
        "samples": len(times),
        "median_ms": statistics.median(times),
        "mean_ms": statistics.fmean(times),
        "p05_ms": times[max(0, int(0.05 * len(times)) - 1)],
        "p95_ms": times[min(len(times) - 1, int(0.95 * len(times)))],
        "min_ms": times[0],
        "max_ms": times[-1],
        "raw_ms": times,
    }


def _platform_row() -> dict:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.hardware_detection import detect_platform, fingerprint

    p = detect_platform()
    return {
        "hardware_id": f"{p['gfx']}/{p['vram_bytes']}",
        "software_stack_id": f"{p['torch']}/{p['hip']}/{p['rocblas']}",
        "platform_fingerprint": fingerprint(p),
        "gfx": p["gfx"],
        "vram_bytes": p["vram_bytes"],
    }


# ---------------------------------------------------------------------------
# GEMM microbenchmark: stock PyTorch vs shipped exact lookup table
# ---------------------------------------------------------------------------
def gemm_microbench(
    shapes_json: Path,
    out_jsonl: Path,
    warmup: int,
    iters: int,
    weight_path: str,
    arm: str = "stock",
    tunable_csv: Path | None = None,
) -> None:
    from safetensors import safe_open

    if arm not in ("stock", "exact"):
        raise ValueError("arm must be stock or exact")
    shapes = json.loads(shapes_json.read_text())["shapes"]
    plat = _platform_row()
    cases = []
    with safe_open(weight_path, framework="pt", device="cpu") as f:
        for key, spec in shapes.items():
            mr, nr, k = (int(x) for x in key.split("x"))
            tokens = nr  # TunableOp key: weight_rows x activation_tokens x K
            role = spec["role"]
            if "gate" in role:
                real_key = "transformer_blocks.0.img_mlp.gate_up.weight"
            elif "down" in role:
                real_key = "transformer_blocks.0.img_mlp.out.weight"
            else:
                real_key = "transformer_blocks.0.attn.to_q.weight"
            w = f.get_tensor(real_key).to("cuda", torch.bfloat16).contiguous()
            assert tuple(w.shape) == (mr, k), (
                f"{key}: weight {tuple(w.shape)} != expected {(mr, k)} for role {role}"
            )
            gen = torch.Generator(device="cuda").manual_seed(1234)
            x = torch.randn((tokens, k), device="cuda", dtype=torch.float32, generator=gen)
            x = x.to(torch.bfloat16).contiguous()
            ref = torch.mm(x, w.t()).clone()
            cases.append((key, spec, x, w, ref))

    if arm == "exact":
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from src.gemm_dispatch import enable_exact_gemm

        st = enable_exact_gemm(mode="on")
        if not st.enabled:
            raise RuntimeError(f"exact dispatch not enabled: {st.reason}")

    rows = []
    for key, spec, x, w, ref in cases:
        y = torch.empty_like(ref)
        fn = lambda: torch.mm(x, w.t(), out=y)  # noqa: E731
        stats = bench_call(fn, warmup, iters)
        exact = bool(torch.equal(y, ref))
        max_abs = (y.float() - ref.float()).abs().max().item()
        rows.append(
            {
                "operator_name": "gemm_exact_candidate",
                "gemm_m": x.shape[0],
                "gemm_n": w.shape[0],
                "gemm_k": x.shape[1],
                "tunable_key": key,
                "dtype": "bfloat16",
                "arm": arm,
                "solution": spec["solution"] if arm == "exact" else "Default",
                "bitwise_vs_stock": exact,
                "max_abs_vs_stock": max_abs,
                **{k2: v2 for k2, v2 in stats.items() if k2 != "raw_ms"},
                **plat,
                "measurement_status": "GPU_EVENT",
            }
        )
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {out_jsonl} ({len(rows)} rows arm={arm})")


# ---------------------------------------------------------------------------
# SDPA attention microbenchmark (layout / backend arms)
# ---------------------------------------------------------------------------
def attention_microbench(out_jsonl: Path, warmup: int, iters: int) -> None:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    plat = _platform_row()
    rows = []
    cases = [
        ("1024_cached", 4096, 4148),
        ("1536x1152_cached", 6912, 6964),
        ("1920x1088_cached", 8160, 8212),
        ("12288_cached", 12288, 12340),
        ("16512_cached", 16512, 16564),
    ]
    heads, dim = 32, 128
    for tag, nq, nkv in cases:
        q_c = torch.randn((1, nq, heads, dim), device="cuda", dtype=torch.bfloat16)
        k_c = torch.randn((1, nkv, heads, dim), device="cuda", dtype=torch.bfloat16)
        v_c = torch.randn((1, nkv, heads, dim), device="cuda", dtype=torch.bfloat16)
        arms = {
            "baseline_BNHD_strided": (
                q_c.transpose(1, 2),
                k_c.transpose(1, 2),
                v_c.transpose(1, 2),
            ),
            "contiguous_BHND": (
                q_c.transpose(1, 2).contiguous(),
                k_c.transpose(1, 2).contiguous(),
                v_c.transpose(1, 2).contiguous(),
            ),
            "contiguous_KV_only": (
                q_c.transpose(1, 2),
                k_c.transpose(1, 2).contiguous(),
                v_c.transpose(1, 2).contiguous(),
            ),
        }
        for arm, (q, k, v) in arms.items():
            backends = [
                ("priority_flash_first", None),
                ("flash", SDPBackend.FLASH_ATTENTION),
                ("efficient", SDPBackend.EFFICIENT_ATTENTION),
            ]
            if nq <= 8192:  # math materializes N^2 per head; skip large cases (OOM)
                backends.append(("math", SDPBackend.MATH))
            for backend_name, backend in backends:
                if backend is None:
                    call = lambda q=q, k=k, v=v: torch.nn.functional.scaled_dot_product_attention(  # noqa: E731
                        q, k, v, dropout_p=0.0, is_causal=False
                    )
                else:

                    def call(q=q, k=k, v=v, backend=backend):
                        with sdpa_kernel(backend):
                            return torch.nn.functional.scaled_dot_product_attention(
                                q, k, v, dropout_p=0.0, is_causal=False
                            )

                try:
                    stats = bench_call(call, warmup, iters)
                except Exception as exc:  # noqa: BLE001
                    rows.append(
                        {
                            "case": tag,
                            "arm": arm,
                            "backend": backend_name,
                            "measurement_status": f"UNAVAILABLE: {exc}",
                            **plat,
                        }
                    )
                    continue
                rows.append(
                    {
                        "case": tag,
                        "q_length": nq,
                        "kv_length": nkv,
                        "arm": arm,
                        "backend": backend_name,
                        **{k2: v2 for k2, v2 in stats.items() if k2 != "raw_ms"},
                        **plat,
                        "measurement_status": "GPU_EVENT",
                    }
                )
                del call
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {out_jsonl} ({len(rows)} rows)")


def selftest() -> int:
    if not torch.cuda.is_available():
        print("FAIL: no GPU")
        return 2
    p = _platform_row()
    print(json.dumps(p, indent=2))
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    stats = bench_call(lambda: torch.mm(x, w.t()), warmup=3, iters=8)
    print(json.dumps({k: v for k, v in stats.items() if k != "raw_ms"}, indent=2))
    prof = HierarchicalProfiler(record_cpu=True)
    with prof.range("outer", level=0):
        with prof.range("inner", level=1):
            torch.mm(x, w.t())
    rows = prof.finish()
    print(json.dumps(rows, indent=2))
    ok = all(r["inclusive_ms"] > 0 for r in rows)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    pkg = Path(__file__).resolve().parents[1]
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    g = sub.add_parser("gemm")
    g.add_argument("--shapes", default=str(pkg / "configs" / "qualified_shapes.json"))
    g.add_argument("--out", default=str(pkg / "evidence" / "GEMM_MICROBENCH_W7900.jsonl"))
    g.add_argument("--warmup", type=int, default=10)
    g.add_argument("--iters", type=int, default=30)
    g.add_argument(
        "--weights", default="/opt/work/models/diffusion_models/qwen_image_2.1_bf16.safetensors"
    )
    g.add_argument("--tunable-csv", default=None)
    g.add_argument("--arm", choices=["stock", "exact"], default="stock")
    a = sub.add_parser("attention")
    a.add_argument("--out", default=str(pkg / "evidence" / "ATTENTION_MICROBENCH.jsonl"))
    a.add_argument("--warmup", type=int, default=5)
    a.add_argument("--iters", type=int, default=15)
    args = ap.parse_args()
    if args.cmd == "selftest":
        return selftest()
    if args.cmd == "gemm":
        gemm_microbench(
            Path(args.shapes),
            Path(args.out),
            args.warmup,
            args.iters,
            args.weights,
            args.arm,
            Path(args.tunable_csv) if args.tunable_csv else None,
        )
        return 0
    attention_microbench(Path(args.out), args.warmup, args.iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
