"""Four-layer runtime guards for QIR-KERNEL-2.1.

Layer 1 Platform   - OS, HIP, GPU identity, supported device.
Layer 2 Environment- stack versions, live TunableOp validators, CSV hash.
Layer 3 Operator   - the CSV keys really describe the GEMM they claim.
Layer 4 State      - existing TunableOp state / caches / ownership.

Every check is deterministic and fail-closed.  Expensive checks are executed
once at activation (preflight), not per request; only a cheap state lookup is
on the dispatch hot path.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import runtime_state
from .hardware_detection import detect_platform, match_profile, sha256_file
from .solution_table import (
    SolutionTable,
    parse_table,
    qualified_shape_keys,
)


@dataclass
class GuardResult:
    layer: str
    name: str
    ok: bool
    code: str
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "layer": self.layer,
            "name": self.name,
            "ok": self.ok,
            "code": self.code,
            "detail": self.detail,
        }


@dataclass
class Preflight:
    ok: bool
    results: list[GuardResult]
    platform: dict | None = None
    profile: dict | None = None
    table: SolutionTable | None = None
    snapshot: dict | None = None
    elapsed_s: float = 0.0
    errors: list[str] = field(default_factory=list)

    def blocked_codes(self) -> list[str]:
        return [r.code for r in self.results if not r.ok]

    def to_dict(self, include_table: bool = True) -> dict:
        out = {
            "ok": self.ok,
            "elapsed_s": round(self.elapsed_s, 6),
            "blocked_codes": self.blocked_codes(),
            "errors": list(self.errors),
            "results": [r.to_dict() for r in self.results],
            "snapshot": self.snapshot,
        }
        if include_table and self.table is not None:
            out["table"] = self.table.summary()
        return out


def layer1_platform(profile: dict, platform: dict) -> list[GuardResult]:
    import platform as _p

    out = [
        GuardResult(
            "platform",
            "linux",
            _p.system() == "Linux",
            "OK_LINUX",
            _p.system() if _p.system() != "Linux" else "",
        ),
        GuardResult(
            "platform",
            "hip",
            bool(platform.get("hip")),
            "OK_HIP",
            "" if platform.get("hip") else "torch.version.hip is None",
        ),
        GuardResult(
            "platform",
            "gfx",
            platform.get("gfx") == profile["match"].get("gfx"),
            "OK_GFX",
            f"live={platform.get('gfx')} required={profile['match'].get('gfx')}",
        ),
    ]
    lo, hi = profile["match"].get("vram_bytes_range", [0, 1 << 62])
    vram = int(platform.get("vram_bytes", 0))
    out.append(
        GuardResult(
            "platform",
            "vram",
            lo <= vram <= hi,
            "OK_VRAM",
            f"live={vram} range=[{lo},{hi}]",
        )
    )
    return out


def layer2_environment(profile: dict, platform: dict, table: SolutionTable) -> list[GuardResult]:
    live = platform.get("tunable_validators") or {}
    checks = []
    for key, want in profile.get("csv_validators", {}).items():
        got = live.get(key)
        checks.append(
            GuardResult(
                "environment",
                f"validator:{key}",
                got == str(want),
                f"OK_VALIDATOR_{key}",
                f"live={got} table={want}",
            )
        )
    stack_ok, why = match_profile(platform, profile)
    checks.append(GuardResult("environment", "profile", stack_ok, "OK_PROFILE", why))
    checks.append(
        GuardResult(
            "environment",
            "csv_sha256",
            table.sha256 == profile.get("csv_sha256"),
            "OK_CSV_SHA256",
            f"live={table.sha256}",
        )
    )
    checks.append(
        GuardResult(
            "environment",
            "product_status",
            profile.get("product_status") == "W7900_QUALIFIED_REFERENCE",
            "OK_PRODUCT_STATUS",
            f"status={profile.get('product_status')}",
        )
    )
    conflicts = runtime_state.tunable_env()
    forced_enable = conflicts.get("PYTORCH_TUNABLEOP_ENABLED") == "1"
    forced_tuning = conflicts.get("PYTORCH_TUNABLEOP_TUNING") == "1"
    forced_record = conflicts.get("PYTORCH_TUNABLEOP_RECORD_UNTUNED") == "1"
    external_file = conflicts.get("PYTORCH_TUNABLEOP_FILENAME") not in (None, "")
    checks.append(
        GuardResult(
            "environment",
            "no_forced_tunableop",
            not forced_enable,
            "OK_NO_ENV_FORCE",
            "PYTORCH_TUNABLEOP_ENABLED=1 cannot be overridden by enable(False)",
        )
    )
    checks.append(
        GuardResult(
            "environment",
            "no_forced_tuning",
            not forced_tuning,
            "OK_NO_FORCED_TUNING",
            "PYTORCH_TUNABLEOP_TUNING=1 present",
        )
    )
    checks.append(
        GuardResult(
            "environment",
            "no_record_untuned",
            not forced_record,
            "OK_NO_RECORD_UNTUNED",
            "PYTORCH_TUNABLEOP_RECORD_UNTUNED=1 present",
        )
    )
    checks.append(
        GuardResult(
            "environment",
            "no_external_results_file",
            not external_file,
            "OK_NO_EXTERNAL_FILE",
            "PYTORCH_TUNABLEOP_FILENAME is set",
        )
    )
    return checks


def layer3_operator(
    table: SolutionTable, qualified_shapes_path: Path, profile: dict
) -> list[GuardResult]:
    checks = [
        GuardResult(
            "operator",
            "table_parse",
            table.ok,
            "OK_TABLE_PARSE",
            "; ".join(table.errors[:8]),
        )
    ]
    if not table.ok:
        return checks
    expected = qualified_shape_keys(qualified_shapes_path)
    got = {r.shape_key for r in table.rows}
    checks.append(
        GuardResult(
            "operator",
            "shape_set",
            got == expected,
            "OK_SHAPE_SET",
            f"table_only={sorted(got - expected)} profile_only={sorted(expected - got)}",
        )
    )
    checks.append(
        GuardResult(
            "operator",
            "entry_count",
            len(table.rows) == int(profile.get("csv_entries", 15)),
            "OK_ENTRY_COUNT",
            f"live={len(table.rows)}",
        )
    )
    op_ok = all(r.op == profile.get("csv_op_signature") for r in table.rows)
    checks.append(
        GuardResult(
            "operator",
            "op_signature",
            op_ok,
            "OK_OP_SIGNATURE",
            profile.get("csv_op_signature", ""),
        )
    )
    layout_ok = all(r.lda == r.k and r.ldb == r.k and r.ldc == r.m for r in table.rows)
    checks.append(
        GuardResult(
            "operator",
            "tn_leading_dimensions",
            layout_ok,
            "OK_TN_LAYOUT",
            "requires lda==k, ldb==k, ldc==m",
        )
    )
    explicit = all(r.solution != "Default" for r in table.rows)
    checks.append(
        GuardResult(
            "operator",
            "explicit_solutions",
            explicit,
            "OK_EXPLICIT_SOLUTIONS",
            "Default rows would not be an optimization",
        )
    )
    return checks


def layer4_state(snap: runtime_state.StateSnapshot) -> list[GuardResult]:
    checks = [
        GuardResult(
            "state",
            "tunable_available",
            snap.tunable_available and not snap.errors,
            "OK_TUNABLE_AVAILABLE",
            "; ".join(snap.errors),
        ),
        GuardResult(
            "state",
            "not_enabled_by_other",
            not runtime_state.forced_stock_impossible(snap) and not snap.enabled,
            "OK_PRISTINE_ENABLE_STATE",
            "TunableOp is already enabled or forced by environment",
        ),
        GuardResult(
            "state",
            "no_preexisting_results",
            snap.result_count == 0,
            "OK_NO_PREEXISTING_RESULTS",
            f"results={snap.result_count}",
        ),
        GuardResult(
            "state",
            "no_conflicting_cache_file",
            not snap.cache_conflicts,
            "OK_NO_CACHE_CONFLICT",
            f"files={snap.cache_conflicts}",
        ),
    ]
    return checks


def preflight(
    *,
    profile_path: Path,
    csv_path: Path,
    qualified_shapes_path: Path,
    probe_manager: bool = True,
) -> Preflight:
    t0 = time.perf_counter()
    profile = json.loads(Path(profile_path).read_text())
    results: list[GuardResult] = []
    try:
        platform = detect_platform()
    except Exception as exc:  # noqa: BLE001
        results.append(GuardResult("platform", "detect", False, "PLATFORM_DETECT_FAILED", str(exc)))
        return Preflight(False, results, elapsed_s=time.perf_counter() - t0)
    table = parse_table(
        Path(csv_path),
        expected_sha256=profile.get("csv_sha256"),
        expected_validators=profile.get("csv_validators"),
        expected_op=profile.get("csv_op_signature", "GemmTunableOp_BFloat16_TN"),
        expected_entries=profile.get("csv_entries"),
    )
    results += layer1_platform(profile, platform)
    results += layer2_environment(profile, platform, table)
    results += layer3_operator(table, Path(qualified_shapes_path), profile)
    snap = runtime_state.probe(probe_manager=probe_manager)
    results += layer4_state(snap)
    ok = all(r.ok for r in results)
    return Preflight(
        ok=ok,
        results=results,
        platform=platform,
        profile=profile,
        table=table,
        snapshot=snap.to_dict(),
        elapsed_s=time.perf_counter() - t0,
    )


def cheap_dispatch_guard(snap: runtime_state.StateSnapshot | None = None) -> GuardResult:
    """Hot-path check: TunableOp must still be enabled with tuning off."""
    try:
        import torch.cuda.tunable as tunable

        enabled = bool(tunable.is_enabled())
        tuning = bool(tunable.tuning_is_enabled())
        ok = enabled and not tuning
        return GuardResult(
            "runtime",
            "dispatch_state",
            ok,
            "OK_ACTIVE" if ok else "DISPATCH_STATE_CHANGED",
            f"enabled={enabled} tuning={tuning}",
        )
    except Exception as exc:  # noqa: BLE001
        return GuardResult("runtime", "dispatch_state", False, "DISPATCH_STATE_UNKNOWN", str(exc))


def table_sha256(csv_path: Path) -> str:
    return sha256_file(Path(csv_path))
