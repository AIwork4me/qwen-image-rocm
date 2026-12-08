import json
from pathlib import Path

from src import runtime_guards
from src.hardware_detection import match_profile
from src.runtime_state import StateSnapshot

ROOT = Path(__file__).resolve().parents[1]
PROFILE = json.loads((ROOT / "configs" / "w7900_linux_qir21.json").read_text())


def _snapshot(**kw):
    base = dict(
        tunable_available=True,
        enabled=False,
        tuning_enabled=True,
        filename="",
        results=[],
        env={},
        cache_files=[],
        cache_conflicts=[],
        errors=[],
    )
    base.update(kw)
    return StateSnapshot(**base)


def test_profile_rejects_small_vram_sku():
    good = {
        "gfx": "gfx1100",
        "torch": PROFILE["stack"]["torch"],
        "hip": PROFILE["stack"]["hip"],
        "rocblas": PROFILE["stack"]["rocblas"],
        "vram_bytes": 51_500_000_000,
        "tunable_validators": PROFILE["csv_validators"],
    }
    assert match_profile(good, PROFILE)[0]
    assert not match_profile({**good, "vram_bytes": 25_700_000_000}, PROFILE)[0]
    assert not match_profile({**good, "gfx": "gfx1101"}, PROFILE)[0]


def test_state_guard_blocks_preexisting_results():
    rows = runtime_guards.layer4_state(
        _snapshot(results=[("GemmTunableOp_BFloat16_TN", "tn_1_1_1", "Gemm_Rocblas_1", 1.0)])
    )
    assert not all(r.ok for r in rows)


def test_state_guard_blocks_forced_enable_env():
    rows = runtime_guards.layer4_state(_snapshot(env={"PYTORCH_TUNABLEOP_ENABLED": "1"}))
    assert not all(r.ok for r in rows)


def test_state_guard_blocks_cache_conflict():
    rows = runtime_guards.layer4_state(_snapshot(cache_conflicts=["tunableop_results0.csv"]))
    assert not all(r.ok for r in rows)


def test_clean_state_passes():
    assert all(r.ok for r in runtime_guards.layer4_state(_snapshot()))
