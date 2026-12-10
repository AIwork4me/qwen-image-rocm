"""Memory status decomposition (R01.6).

The scaffold used to mark ``memory_profile = PASS`` whenever
``vram_gib >= 23``.  Physical capacity is not a memory profile: a 24 GiB card
can still spill to shared system memory, and a memory *profile* is a statement
about a specific workload on a specific runtime budget.

Five independent components are therefore kept apart:

======================  =====================================================
hardware_capacity       what the device physically has (capacity only)
runtime_budget          the allocator/GTT budget the runtime was configured with
model_memory_qualification  a full-model measurement with method + evidence
sampled_peak            the peak actually observed by a sampler
workload_result         did the real workload finish, at which resolution/steps
======================  =====================================================

Without a model run the verdict is ``MEMORY_PROFILE_NOT_ESTABLISHED``.
"""

from __future__ import annotations

LAYER = "memory_profile"
SCHEMA = "qir-xtx-memory-status/1"

TARGET_BUDGET_GIB = 22.0
VERDICTS = ("MEMORY_PROFILE_PASS", "MEMORY_PROFILE_FAIL", "MEMORY_PROFILE_NOT_ESTABLISHED")


def hardware_capacity(vram_bytes: int | None, arch: str | None, source: str = "device_properties") -> dict:
    """Physical capacity only.  Never a profile verdict."""
    gib = round(int(vram_bytes) / 2 ** 30, 2) if vram_bytes else None
    return {
        "recorded": bool(vram_bytes),
        "vram_bytes": int(vram_bytes) if vram_bytes else None,
        "vram_gib": gib,
        "arch": arch,
        "source": source,
        "meaning": "hardware capacity only; not a memory profile",
    }


def runtime_budget(budget_gib: float | None, allocator_gib: float | None = None,
                   gtt_gib: float | None = None, source: str = "unconfigured") -> dict:
    return {
        "recorded": budget_gib is not None,
        "budget_gib": budget_gib,
        "allocator_gib": allocator_gib,
        "gtt_gib": gtt_gib,
        "source": source,
    }


def model_memory_qualification(dedicated_peak_gib: float | None, shared_spill_gib: float | None,
                               method: str | None, evidence_path: str | None,
                               model_sha256: str | None = None) -> dict:
    return {
        "recorded": dedicated_peak_gib is not None and method is not None,
        "dedicated_peak_gib": dedicated_peak_gib,
        "shared_spill_gib": shared_spill_gib,
        "method": method,
        "evidence_path": evidence_path,
        "model_sha256": model_sha256,
        "qualified": bool(dedicated_peak_gib is not None and method and evidence_path),
    }


def sampled_peak(peak_gib: float | None, samples: int | None, method: str | None,
                 source: str | None = None) -> dict:
    return {
        "recorded": peak_gib is not None and samples is not None and bool(method),
        "peak_gib": peak_gib,
        "samples": samples,
        "method": method,
        "source": source,
    }


def workload_result(completed: bool | None, resolution: str | None, steps: int | None,
                    wall_seconds: float | None, evidence_path: str | None) -> dict:
    return {
        "recorded": completed is not None,
        "completed": completed,
        "resolution": resolution,
        "steps": steps,
        "wall_seconds": wall_seconds,
        "evidence_path": evidence_path,
    }


def evaluate_memory_status(hardware: dict | None = None, budget: dict | None = None,
                           qualification: dict | None = None, peak: dict | None = None,
                           workload: dict | None = None,
                           target_gib: float = TARGET_BUDGET_GIB,
                           allowed_spill_gib: float = 0.0) -> dict:
    """Return the decomposed memory verdict."""
    checks: list[dict] = []
    reasons: list[dict] = []

    def check(name: str, ok: bool, code: str | None = None, detail: dict | None = None):
        checks.append({"check": name, "ok": bool(ok)})
        if not ok and code:
            reasons.append({"code": code, "detail": detail or {}})

    capacity_recorded = bool(hardware and hardware.get("recorded"))
    check("hardware_capacity_recorded", capacity_recorded, "HARDWARE_CAPACITY_NOT_RECORDED")
    check("runtime_budget_recorded", bool(budget and budget.get("recorded")),
          "RUNTIME_BUDGET_NOT_RECORDED")
    check("model_memory_qualification_recorded", bool(qualification and qualification.get("recorded")),
          "MODEL_MEMORY_QUALIFICATION_NOT_RECORDED")
    check("sampled_peak_recorded", bool(peak and peak.get("recorded")),
          "SAMPLED_PEAK_NOT_RECORDED")
    check("workload_result_recorded", bool(workload and workload.get("recorded")),
          "WORKLOAD_RESULT_NOT_RECORDED")

    if qualification and qualification.get("recorded"):
        check("model_qualified", bool(qualification.get("qualified")),
              "MODEL_NOT_QUALIFIED",
              {"evidence_path": qualification.get("evidence_path")})
        spill = qualification.get("shared_spill_gib")
        check("no_shared_spill", spill is not None and float(spill) <= float(allowed_spill_gib),
              "SHARED_MEMORY_SPILL",
              {"shared_spill_gib": spill, "allowed_gib": allowed_spill_gib})

    if peak and peak.get("recorded") and budget and budget.get("recorded"):
        limit = float(budget.get("budget_gib") or target_gib)
        check("peak_within_budget", float(peak["peak_gib"]) <= limit,
              "PEAK_EXCEEDS_BUDGET",
              {"peak_gib": peak["peak_gib"], "budget_gib": limit})

    if workload and workload.get("recorded"):
        check("workload_completed", bool(workload.get("completed")), "WORKLOAD_NOT_COMPLETED",
              {"resolution": workload.get("resolution"), "steps": workload.get("steps")})

    hard_failures = {r["code"] for r in reasons} - {
        "HARDWARE_CAPACITY_NOT_RECORDED",
        "RUNTIME_BUDGET_NOT_RECORDED",
        "MODEL_MEMORY_QUALIFICATION_NOT_RECORDED",
        "SAMPLED_PEAK_NOT_RECORDED",
        "WORKLOAD_RESULT_NOT_RECORDED",
        "MODEL_NOT_QUALIFIED",
    }
    incomplete = any(not c["ok"] for c in checks)
    if hard_failures:
        verdict = "MEMORY_PROFILE_FAIL"
    elif not incomplete:
        verdict = "MEMORY_PROFILE_PASS"
    else:
        verdict = "MEMORY_PROFILE_NOT_ESTABLISHED"

    return {
        "schema": SCHEMA,
        "verdict": verdict,
        "status": verdict,
        "checks": checks,
        "reasons": reasons,
        "components": {
            "hardware_capacity": hardware,
            "runtime_budget": budget,
            "model_memory_qualification": qualification,
            "sampled_peak": peak,
            "workload_result": workload,
        },
        "target_gib": target_gib,
        "capacity_alone_is_not_a_profile": True,
        "note": (
            "Physical capacity never yields a memory PASS.  A PASS requires a "
            "qualified full-model measurement, a sampled peak within the runtime "
            "budget, no shared-memory spill, and a completed workload."
        ),
    }


def status_from_hardware(vram_bytes: int | None, arch: str | None) -> dict:
    """The honest verdict when the only recorded fact is physical capacity."""
    return evaluate_memory_status(hardware=hardware_capacity(vram_bytes, arch))
