"""R01.7 -- the qualify CLI must exist, validate parameters, refuse without a GPU
and never claim a Linux GPU qualification it did not perform."""

import json
import os
import subprocess
import sys

import pytest

from helpers import ROOT, accepted_evaluation, make_identity, make_signature, signature_row, write_solutions_csv

from qir_xtx import qualify
from qir_xtx.identity import evaluate_identity

SRC = ROOT / "src"


def _run(argv, capsys):
    code = qualify.main(argv)
    captured = capsys.readouterr()
    return code, json.loads(captured.out)


def test_help_exits_zero_and_states_the_scope(capsys):
    with pytest.raises(SystemExit) as exit_info:
        qualify.main(["--help"])
    assert exit_info.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert "does NOT execute a Linux GPU qualification" in text
    assert "10 qualification runtime not implemented" in text


def test_help_works_as_a_module_subprocess():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run([sys.executable, "-m", "qir_xtx.qualify", "--help"],
                               capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert completed.returncode == 0
    assert "qualification planner" in completed.stdout


def test_unknown_profile_is_a_usage_error(capsys):
    code, payload = _run(["--profile", "x"], capsys)
    assert code == qualify.EXIT_USAGE
    assert payload["status"] == "PROFILE_UNKNOWN"
    assert payload["linux_gpu_qualified"] is False


def test_unknown_profile_subprocess_exit_code_is_two():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    completed = subprocess.run([sys.executable, "-m", "qir_xtx.qualify", "--profile", "x"],
                               capture_output=True, text=True, env=env, cwd=str(ROOT))
    assert completed.returncode == 2
    assert '"PROFILE_UNKNOWN"' in completed.stdout


def test_missing_shape_file_is_a_usage_error(tmp_path, capsys):
    code, payload = _run(["--shapes", str(tmp_path / "missing.json")], capsys)
    assert code == qualify.EXIT_USAGE
    assert payload["status"] == "SHAPES_NOT_FOUND"


def test_malformed_shape_file_is_a_usage_error(tmp_path, capsys):
    path = tmp_path / "shapes.json"
    path.write_text('{"shapes": [[1, 2]]}', encoding="utf-8")
    code, payload = _run(["--shapes", str(path)], capsys)
    assert code == qualify.EXIT_USAGE
    assert payload["status"] == "SHAPES_INVALID"


def test_non_positive_shape_is_a_usage_error(tmp_path, capsys):
    path = tmp_path / "shapes.json"
    path.write_text(json.dumps({"shapes": [[0, 2, 3, "role"]]}), encoding="utf-8")
    code, payload = _run(["--shapes", str(path)], capsys)
    assert code == qualify.EXIT_USAGE
    assert payload["status"] == "SHAPES_INVALID"


def test_cpu_device_is_refused(capsys):
    code, payload = _run(["--device", "cpu"], capsys)
    assert code == qualify.EXIT_NO_GPU
    assert payload["status"] == "GPU_UNAVAILABLE"
    assert "requires a HIP device" in payload["detail"]["reason"]
    assert payload["linux_gpu_qualified"] is False


def test_no_gpu_is_refused(monkeypatch, capsys):
    monkeypatch.setattr(qualify, "probe_gpu",
                        lambda: {"available": False, "reason": "synthetic: no device"})
    code, payload = _run([], capsys)
    assert code == qualify.EXIT_NO_GPU
    assert payload["status"] == "GPU_UNAVAILABLE"
    assert payload["detail"]["reason"] == "synthetic: no device"


def test_unestablished_identity_is_refused(monkeypatch, capsys):
    monkeypatch.setattr(qualify, "probe_gpu",
                        lambda: {"available": True, "name": "synthetic", "arch": "gfx1100"})
    monkeypatch.setattr(qualify, "probe_identity",
                        lambda gpu: evaluate_identity(make_identity(rocm_sdk_version=None)))
    code, payload = _run([], capsys)
    assert code == qualify.EXIT_IDENTITY
    assert payload["status"] == "SDK_IDENTITY_NOT_ESTABLISHED"
    assert payload["sdk_identity"]["accepted"] is False


def test_non_target_identity_is_refused(monkeypatch, capsys):
    monkeypatch.setattr(qualify, "probe_gpu",
                        lambda: {"available": True, "name": "synthetic", "arch": "gfx1100"})
    monkeypatch.setattr(qualify, "probe_identity",
                        lambda gpu: evaluate_identity(make_identity(rocm_sdk_version="7.14.1")))
    code, payload = _run([], capsys)
    assert code == qualify.EXIT_IDENTITY
    assert payload["status"] == "SDK_IDENTITY_NOT_ACCEPTED"


def test_no_admitted_solution_is_refused(monkeypatch, capsys):
    monkeypatch.setattr(qualify, "probe_gpu",
                        lambda: {"available": True, "name": "synthetic", "arch": "gfx1100"})
    monkeypatch.setattr(qualify, "probe_identity", lambda gpu: accepted_evaluation())
    code, payload = _run([], capsys)
    assert code == qualify.EXIT_NOT_ADMITTED
    assert payload["status"] == "NO_ADMITTED_SOLUTION"
    assert payload["linux_gpu_qualified"] is False


def test_profile_policy_gate_refuses(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(qualify, "probe_gpu",
                        lambda: {"available": True, "name": "synthetic", "arch": "gfx1100"})
    monkeypatch.setattr(qualify, "probe_identity", lambda gpu: accepted_evaluation())
    monkeypatch.setattr(qualify, "load_profile_registry", lambda: {
        "profiles": {"PERFORMANCE": {"state": "OFF", "admission": "NOT_ADMITTED"}}
    })
    table = write_solutions_csv(tmp_path / "s.csv", [signature_row(make_signature())])
    code, payload = _run(["--profile", "PERFORMANCE", "--solutions", str(table)], capsys)
    assert code == qualify.EXIT_NOT_ADMITTED
    assert payload["status"] == "PROFILE_NOT_ADMITTED"


def test_preconditions_pass_but_qualification_is_not_implemented(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(qualify, "probe_gpu",
                        lambda: {"available": True, "name": "synthetic", "arch": "gfx1100"})
    monkeypatch.setattr(qualify, "probe_identity", lambda gpu: accepted_evaluation())
    monkeypatch.setattr(qualify, "load_profile_registry", lambda: {
        "profiles": {"PERFORMANCE": {"state": "OFF", "admission": "ADMITTED"}}
    })
    table = write_solutions_csv(tmp_path / "s.csv", [signature_row(make_signature())])
    code, payload = _run(["--profile", "PERFORMANCE", "--solutions", str(table)], capsys)
    assert code == qualify.EXIT_NOT_IMPLEMENTED
    assert payload["status"] == "QUALIFICATION_NOT_IMPLEMENTED"
    assert payload["claim"] == "NO_LINUX_GPU_QUALIFICATION_CLAIMED"
    assert payload["linux_gpu_qualified"] is False
    assert payload["detail"]["required_before_exit_0"]


def test_out_file_is_written_on_failure(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(qualify, "probe_gpu",
                        lambda: {"available": False, "reason": "synthetic"})
    out = tmp_path / "result.json"
    code, payload = _run(["--out", str(out)], capsys)
    assert code == qualify.EXIT_NO_GPU
    stored = json.loads(out.read_text(encoding="utf-8"))
    assert stored["status"] == payload["status"] == "GPU_UNAVAILABLE"
    assert stored["linux_gpu_qualified"] is False


def test_every_failure_status_disclaims_qualification(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(qualify, "probe_gpu",
                        lambda: {"available": False, "reason": "synthetic"})
    _, payload = _run([], capsys)
    assert payload["claim"] == "NO_LINUX_GPU_QUALIFICATION_CLAIMED"
    assert payload["product_admission"] == "PRODUCT_ADMISSION_NOT_ESTABLISHED"
    assert payload["exit_code"] == qualify.EXIT_NO_GPU
