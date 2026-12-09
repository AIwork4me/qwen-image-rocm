"""CPU-side assurance tests for the corrected Q30 harness and evaluator."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
Q30 = REPO / "bench" / "qir_kernel_21" / "q30"
sys.path.insert(0, str(Q30))

import numerical_evaluator as ne  # noqa: E402
import q30_descriptor as qd  # noqa: E402

DESCRIPTOR_DIR = Q30 / "tests"


def _spec(M=128, N=256, K=64, mode="tn", workspace_mb=32):
    return qd.ProblemSpec(
        M=M, N=N, K=K, layout=qd.Layout(mode), workspace_bytes=workspace_mb << 20
    )


def test_descriptor_tn_nn_shapes():
    tn = qd.derive(_spec(mode="tn"))
    assert tn.ok
    assert (tn.m, tn.n, tn.k) == (256, 128, 64)
    assert (tn.lda, tn.ldb, tn.ldc) == (64, 64, 256)
    assert tn.transpose_a and not tn.transpose_b
    assert tn.a_bytes == 64 * 256 * 2
    assert tn.b_bytes == 64 * 128 * 2
    assert tn.c_bytes == 256 * 128 * 2
    assert tn.a_max_index == tn.a_elements - 1

    nn = qd.derive(_spec(M=6912, N=24576, K=4096, mode="nn", workspace_mb=512))
    assert nn.ok
    assert (nn.m, nn.n, nn.k) == (24576, 6912, 4096)
    assert (nn.lda, nn.ldb, nn.ldc) == (24576, 4096, 24576)
    assert not nn.transpose_a


@pytest.mark.parametrize(
    "spec,code",
    [
        (_spec(M=0), qd.Code.NON_POSITIVE_DIM),
        (_spec(K=-1), qd.Code.NON_POSITIVE_DIM),
        (_spec(M=2**31), qd.Code.DIM_TOO_LARGE),
        (qd.ProblemSpec(64, 64, 64, qd.Layout.TN, -1), qd.Code.WORKSPACE_NEGATIVE),
        (
            qd.ProblemSpec(64, 64, 64, qd.Layout.TN, (2 << 30) + 1),
            qd.Code.WORKSPACE_TOO_LARGE,
        ),
        (qd.ProblemSpec(64, 64, 64, qd.Layout.TN, dtype="fp16"), qd.Code.UNSUPPORTED_DTYPE),
    ],
)
def test_descriptor_rejections(spec, code):
    d = qd.derive(spec)
    assert not d.ok
    assert d.code == code


def test_descriptor_capacity_and_ldc_mutations():
    d = qd.derive(
        qd.ProblemSpec(6912, 24576, 4096, qd.Layout.TN, c_capacity=6912)
    )
    assert not d.ok
    assert d.code == qd.Code.OUTPUT_STRIDE_EXCEEDS_CAPACITY

    d = qd.derive(qd.ProblemSpec(17, 13, 11, qd.Layout.TN, a_capacity=142))
    assert not d.ok
    assert d.code == qd.Code.INPUT_STRIDE_EXCEEDS_CAPACITY


def test_file_length_contract(tmp_path):
    spec = qd.derive(_spec())
    for name, size in (("a.bin", spec.b_bytes), ("b.bin", spec.a_bytes), ("ref.bin", spec.c_bytes)):
        (tmp_path / name).write_bytes(b"\0" * size)
    _, errors = qd.validate_case(
        mode="tn",
        M=128,
        N=256,
        K=64,
        workspace_mb=32,
        a_path=str(tmp_path / "a.bin"),
        b_path=str(tmp_path / "b.bin"),
        ref_path=str(tmp_path / "ref.bin"),
        check_files=True,
    )
    assert errors == []
    (tmp_path / "a.bin").write_bytes(b"\0" * 2)
    _, errors = qd.validate_case(
        mode="tn",
        M=128,
        N=256,
        K=64,
        workspace_mb=32,
        a_path=str(tmp_path / "a.bin"),
        b_path=str(tmp_path / "b.bin"),
        ref_path=str(tmp_path / "ref.bin"),
        check_files=True,
    )
    assert any(e["code"] == "FILE_SIZE_MISMATCH" for e in errors)


def test_cpu_comparator_mutations_and_faults():
    results = {name: fn() for name, fn in ne.mutation_cases()}
    assert results["identical_bytes"].exact_allowed
    assert not results["single_element_diff"].exact_allowed
    assert results["single_element_diff"].different_element_count == 1
    assert not results["positive_vs_negative_zero"].exact_allowed
    assert not results["nan_payload_diff"].exact_allowed
    assert not results["inf_sign_diff"].exact_allowed
    assert not results["nonfinite_identity_rejected"].exact_allowed
    assert not results["wrong_dtype"].exact_allowed
    assert results["short_candidate_buffer"].execution_status == "COMPARISON_EXECUTION_FAILED"

    for fault in ("alloc", "init", "launch", "sync", "readback", "partial_readback"):
        r = ne.compare_raw_bytes(b"\0\0", b"\0\0", expected_element_count=1, fault=fault)
        assert r.execution_status == "COMPARISON_EXECUTION_FAILED"
        assert r.different_element_count == 0
        assert not r.exact_allowed


def test_cpp_descriptor_host_tests(tmp_path):
    gpp = shutil.which("g++")
    if not gpp:
        pytest.skip("g++ not available")
    binary = tmp_path / "q30_descriptor_test"
    cp = subprocess.run(
        [
            gpp,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            f"-I{Q30}",
            str(DESCRIPTOR_DIR / "test_gemm_descriptor.cpp"),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
    )
    assert cp.returncode == 0, cp.stderr[-2000:]
    run = subprocess.run([str(binary)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "Q30_DESCRIPTOR_HOST_TESTS_PASSED" in run.stdout


def _write_case(root: Path, M=128, N=256, K=64, mode="tn"):
    d = qd.derive(_spec(M=M, N=N, K=K, mode=mode))
    (root / "a.bin").write_bytes(b"\1\0" * (d.b_elements))
    (root / "b.bin").write_bytes(b"\2\0" * (d.a_elements))
    (root / "ref.bin").write_bytes(b"\3\0" * (d.c_elements))
    meta = {
        "M": M,
        "N": N,
        "K": K,
        "layout": mode,
        "files": {
            n: hashlib.sha256((root / n).read_bytes()).hexdigest()
            for n in ("a.bin", "b.bin", "ref.bin")
        },
    }
    (root / "meta.json").write_text(json.dumps(meta))
    return d


def test_safe_runner_preflight_only_cpu(tmp_path):
    case = tmp_path / "case"
    case.mkdir()
    _write_case(case)
    out = tmp_path / "runs"
    cp = subprocess.run(
        [
            sys.executable,
            str(Q30 / "q30_safe_runner.py"),
            "--experiment-id",
            "cpu-preflight",
            "--mode",
            "tn",
            "--M",
            "128",
            "--N",
            "256",
            "--K",
            "64",
            "--workspace-mb",
            "32",
            "--case-dir",
            str(case),
            "--out-dir",
            str(out),
            "--preflight-only",
        ],
        capture_output=True,
        text=True,
    )
    assert cp.returncode == 0, cp.stderr + cp.stdout
    blob = json.loads((out / "cpu-preflight" / "PREFLIGHT.json").read_text())
    assert blob["runner_status"] == "PREFLIGHT_OK"
    assert blob["gpu_dispatched"] is False
    assert blob["inputs_verified"] is True


def test_safe_runner_rejects_tampered_input(tmp_path):
    case = tmp_path / "case"
    case.mkdir()
    _write_case(case)
    (case / "a.bin").write_bytes(b"\xff" * 4)
    cp = subprocess.run(
        [
            sys.executable,
            str(Q30 / "q30_safe_runner.py"),
            "--experiment-id",
            "tampered",
            "--mode",
            "tn",
            "--M",
            "128",
            "--N",
            "256",
            "--K",
            "64",
            "--workspace-mb",
            "32",
            "--case-dir",
            str(case),
            "--out-dir",
            str(tmp_path / "runs"),
            "--preflight-only",
        ],
        capture_output=True,
        text=True,
    )
    assert cp.returncode != 0
    failure = json.loads((tmp_path / "runs" / "tampered" / "FAILURE.json").read_text())
    assert failure["code"] == "INPUT_VERIFICATION_FAILED"


def test_legacy_harness_is_not_executable():
    legacy = Q30 / "hipblaslt_exact_LEGACY_UNSAFE"
    if legacy.exists():
        assert not (legacy.stat().st_mode & 0o111)
