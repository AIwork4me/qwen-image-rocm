# TRANSFER_SCAFFOLD_RCA — QIR-XTX-1.0 Linux delivery scaffold (work package R01)

- **Mission:** QIR-XTX-1.1 / R01 — bounded engineering correction of PR #21
- **Branch:** `mission/qir-xtx-1.0-linux-delivery-r2` (PR #21 head `fedd431`)
- **Date:** 2026-12-10
- **Package version:** `qir-xtx-1.1.0-research-candidate`

## 0. Scope and honesty statement

This RCA covers the *Linux transfer scaffold* only: the guard, activation, health
check, solution registry, memory status, manifest verification and runbook in
`delivery/qir-xtx-1.0/`. It does **not** claim any Linux GPU qualification. No
Linux host was used; no ROCm 10.2 installation was used. Every behavioural claim
below is backed by a CPU-runnable test or a command executed on the Windows
development host (recorded in `DELIVERY_CPU_ACCEPTANCE.json` and
`evidence/R01_PYTEST.txt`).

The scaffold's defects shared one root cause: **a cheap proxy was treated as
evidence of the thing it only hints at.**

| Proxy used before | What it was treated as | What it actually proves |
|---|---|---|
| HIP major version | ROCm SDK major version | the HIP runtime's own version line |
| non-empty CSV table | admitted algorithm | that a row exists |
| `state.json` says ENABLED | optimization is live | that a file was written |
| numerical self-test PASS | kernel/dispatch PASS | that one output matched itself |
| VRAM capacity ≥ 23 GiB | memory profile PASS | that the card has memory |
| M/N/K/dtype match | correct kernel signature | four numbers, not an operator contract |

## 1. Defects and corrections

### R01.1 — SDK identity conflated with HIP

**Observed defect.** `src/qir_xtx/guard.py:44`

```python
"rocm": (t.version.hip or "").split(".")[0] if t.version.hip else None,
```

`src/qir_xtx/guard.py:46-49`

```python
def _rocm_major(hip: str | None) -> str | None:
    if not hip: return None
    parts = hip.split(".")
    return parts[0] if parts else None
```

`src/qir_xtx/guard.py:59-61`

```python
major = _rocm_major(g.get("hip"))
if require_rocm_major and major not in require_rocm_major:
    raise GuardError("compatibility", f"ROCm major {major} not in {require_rocm_major}", g)
```

**Root cause.** The scaffold never read any SDK metadata. It named a HIP version
string "rocm" and compared its major component with the SDK target `10`. Two
failure modes follow directly:

1. a host running SDK 10.2 with a HIP 7.x runtime is rejected (`major == "7"`),
   even though it is exactly the delivery target;
2. a host reporting a HIP string starting with `10` is accepted without any SDK
   inspection at all — the SDK is never identified.

**Correction.** New module `src/qir_xtx/identity.py`:

- `SDKIdentity` record with the eight required, independently evidenced fields:
  `rocm_sdk_version`, `hip_runtime_version`, `torch_build`, `rocblas_version`,
  `hipblaslt_version`, `miopen_version`, `loaded_library_hashes`,
  `platform_identity` (plus `sdk_version_source`, `library_evidence`, `evidence`).
- `probe_sdk_identity()` reads SDK metadata (`.info/version`, distribution
  metadata), HIP metadata (`bin/.hipVersion`, `torch.version.hip`), the torch
  ROCm build tag, per-library versions and sha256 hashes, and platform facts.
- `evaluate_identity()` returns `SDK_IDENTITY_ESTABLISHED` /
  `SDK_IDENTITY_NOT_ESTABLISHED` plus a separate `accepted` flag that requires
  an established identity **and** `rocm_sdk_version` major.minor == `10.2`.
- `sdk_version_source` must be one of the allowed SDK sources. The source values
  `hip_runtime` / `torch_version_hip` / `inferred` are rejected with
  `SDK_VERSION_DERIVED_FROM_HIP`. A matching HIP can therefore never approve an
  SDK.
- `guard.check_hardware(required_sdk="10.2", ...)` now calls
  `evaluate_identity`; it raises `SDK_IDENTITY_NOT_ESTABLISHED` when identity is
  missing and `SDK_VERSION_NOT_TARGET` when it is established but not 10.2.

**Why this cannot simply reject HIP 7.x.** HIP has its own version namespace and
is not compared against the SDK target anywhere. The only HIP check is internal
consistency: the `+rocmX.Y` tag of the torch build must match the HIP runtime
X.Y (`HIP_RUNTIME_TORCH_MISMATCH` otherwise).

**Evidence.**
`tests/test_identity.py::test_sdk_10_2_with_hip_7_is_accepted_not_rejected`,
`::test_matching_hip_does_not_approve_an_unknown_sdk`,
`::test_sdk_version_sourced_from_hip_is_rejected`,
`::test_established_but_non_target_sdk_keeps_profile_disabled`,
`tests/test_guard.py::test_target_sdk_with_hip_7_passes_the_hardware_gate`.

**Residual limitation.** On the Windows development host, `hipBLASLt` and
`MIOpen` do not expose file version resources, so the live probe records their
hashes but not their versions and the strict contract returns
`SDK_IDENTITY_NOT_ESTABLISHED`. This is the intended fail-closed behaviour and
is recorded in `evidence/R01_HEALTH_CHECK.json`; it is why no profile can be
enabled on this host. No Linux host was available to demonstrate an established
10.2 identity with real libraries.

### R01.2 — activation claimed more than it validated

**Observed defect.** `scripts/activate_profile.py:44-52`

```python
table = guard.load_solution_table(Path(a.solutions))
if table["status"] != "LOADED":
    ... return 3
st["state"] = "ENABLED"; st["profile"] = a.profile
...
print(json.dumps({"state": "ENABLED", "profile": a.profile}))
```

`LOADED` only means "at least one CSV row". It does not mean a full GEMM
signature was admitted, it does not mean the SDK was the target, and it does not
mean any runtime applied the table. `ENABLED` is also an undefined state: it
mixed "a row exists", "configuration accepted" and "optimization is live".

Rollback (`scripts/activate_profile.py:30-35`) set `state = OFF` and printed
`{"state": "OFF", "rollback": true}`, which reads as "stock restored" even
though nothing verified the stock library path.

**Correction.** New module `src/qir_xtx/state.py` defines the contract states
`OFF`, `CANDIDATE`, `CONFIG_VALIDATED`, `ACTIVE`, `ACTUAL_DISPATCH_VERIFIED`,
`RESTART_REQUIRED`, `TAINTED`, an explicit transition table, and a claim record
that is **recomputed from the state** on every load (a tampered
`"optimization_live": true` in `state.json` is discarded). `ACTIVE` requires a
runtime implementation; this build has none, so `transition(..., "ACTIVE")`
raises `ACTIVATION_NOT_IMPLEMENTED`. Legacy `"ENABLED"` files load as `TAINTED`
(`LEGACY_ENABLED_NOT_TRUSTED`) and can only be rolled back.

New module `src/qir_xtx/activation.py` separates configuration validation,
identity acceptance, solution admission, profile policy admission and runtime
availability. With an admitted signature table and an accepted identity, the
planner returns `ACTIVATION_NOT_IMPLEMENTED` (exit 10) and writes at most
`CONFIG_VALIDATED` with `optimization_live=false`, `dispatch_verified=false`,
`activation_implemented=false`.

Rollback writes `OFF` and sets `stock_restored=false` unless
`--stock-restore-evidence` names a real artefact; the payload states explicitly
that `OFF` is not proof that the stock path was restored.

**Evidence.** `tests/test_activation.py` (27 tests), in particular
`::test_enable_with_admitted_solution_reports_not_implemented_and_never_active`,
`::test_active_is_unreachable_without_a_runtime`,
`::test_legacy_enabled_state_is_loaded_as_tainted`,
`::test_rollback_sets_off_but_does_not_claim_stock_restored`.

**Residual limitation.** `ACTIVE` and `ACTUAL_DISPATCH_VERIFIED` are declared
but unreachable. They are covered by negative tests only.

### R01.3 — numerical self-test could not fail and implied dispatch

**Observed defect.** `src/qir_xtx/guard.py:121-130`

```python
same = t.equal(y1, y2)
raw = hashlib.sha256(y1.view(t.uint8).cpu().numpy().tobytes()).hexdigest()
finite = bool(t.isfinite(y1).all())
return {"repeatable": bool(same), "finite": finite, "sha256": raw, "shape": list(y1.shape)}
```

`src/qir_xtx/guard.py:146`

```python
r.detail["selftest"] = numerical_selftest(); r.numerical_selftest = "PASS"
```

Problems: the function returns no verdict and the caller hard-codes `PASS`;
`t.equal` is not byte equality; there is no element-count check; there is no
dtype check; `finite` is computed but never enforced; and the numerical layer
and the dispatch layer are conflated by the single word "PASS".

**Correction.** New module `src/qir_xtx/numerics.py`:

- `Capture(raw, shape, dtype, finite, source)` and `compare()` verify shape,
  dtype, byte-length alignment, element count, finiteness (NaN/Inf counted from
  the raw bytes, not trusted from a flag), byte repeatability and sha256
  equality. Signed-zero-only byte changes get their own reason
  (`SIGNED_ZERO_MISMATCH`) instead of being silently absorbed.
- `selftest(run)` executes the operator twice with identical inputs and requires
  byte-identical output.
- every result carries `numerical_pass_implies_dispatch_pass: false` and
  `dispatch_pass: "NOT_VERIFIED"`.

New module `src/qir_xtx/dispatch.py` classifies dispatch receipts and returns
`STOCK_FALLBACK_MASQUERADE` when an optimization is claimed but the observed
backend is stock. `guard.health()` keeps `numerical_selftest` and
`gemm_dispatch` as separate layers.

New module `src/qir_xtx/mutation.py` executes the eight required mutations
against a captured reference and recomputes the real verdicts; the results are
shipped in `HEALTH_CHECK_MUTATION_RESULTS.json` and re-executed by
`tests/test_numerics.py::test_shipped_mutation_results_match_a_live_run`.

**Evidence.** `tests/test_numerics.py` (19 tests),
`tests/test_guard.py::test_numerical_pass_does_not_imply_dispatch_pass`,
`HEALTH_CHECK_MUTATION_RESULTS.json` (8/8 mutations detected).

**Residual limitation.** The real GPU self-test was executed once on the
Windows host (bf16 512×512 matmul) and passed; this is recorded in
`evidence/R01_HEALTH_CHECK.json`. It is a numerical check of one stock operator,
not a qualification.

### R01.4 — manifest verification was not fail-closed

**Observed defect.** `src/qir_xtx/guard.py:64-79`

```python
man = json.loads(manifest_path.read_text(encoding="utf-8"))
bad = []
for rel, meta in man.get("files", {}).items():
    p = manifest_path.parent / rel
    if not p.exists():
        bad.append({"path": rel, "reason": "missing"}); continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if meta.get("sha256") and h != meta["sha256"]:
        bad.append({"path": rel, "reason": "sha256_mismatch"})
```

An empty `files` map verifies with zero violations; a missing `sha256` is
silently skipped; `manifest_path.parent / rel` accepts absolute paths and `..`;
symlinks/reparse points are followed; there is no file-count check and no
evidence section.

**Correction.** New module `src/qir_xtx/manifest.py` implements schema
`qir-xtx-artifact-manifest/2` with `file_count` and an `evidence` section, and
rejects: empty manifest (`MANIFEST_EMPTY`), missing/invalid hash, absolute or
`..` path (`MANIFEST_PATH_TRAVERSAL`), symlink/junction component
(`MANIFEST_SYMLINK_ESCAPE`), count mismatch (`MANIFEST_FILE_COUNT_MISMATCH`),
missing/duplicate/extra file, and evidence mismatch/missing section
(`MANIFEST_EVIDENCE_MISMATCH`, `MANIFEST_EVIDENCE_MISSING`). Duplicate JSON keys
are detected before parsing collapses them.

`ARTIFACT_MANIFEST.json` is regenerated with the v2 schema by
`scripts/regenerate_manifest.py` and verified with
`scripts/verify_manifest.py --scan`.

**Evidence.** `tests/test_manifest.py` (18 tests) covering every rejection code,
including a real Windows junction escape test.

### R01.5 — the solution key ignored the operator contract

**Observed defect.** `src/qir_xtx/guard.py:94-102`

```python
def lookup_solution(table, M, N, K, dtype="bf16"):
    for e in table.get("entries", []):
        if (int(e["M"]) == M and int(e["N"]) == N and int(e["K"]) == K
                and e.get("dtype", "bf16") == dtype):
            return e
```

Two kernels with the same M/N/K/dtype can differ in device, backend, compute
type, accumulation type, transposes, layout, leading dimensions, strides, batch,
bias, epilogue, workspace and library identity. A match on four numbers admits
an algorithm that was never measured for the actual call. `configs/gemm_solutions.csv`
had only `M,N,K,dtype,...`.

**Correction.** New module `src/qir_xtx/solutions.py`:

- `GemmSignature` with the full field set; the registry key is the sha256 of the
  canonical signature, not a listing of four numbers.
- `entry_admission()` requires: complete signature, derived key equals the
  stored `signature_key` (`SIGNATURE_KEY_NOT_DERIVED` otherwise), admission
  exactly `EXACT_ADMITTED`, a 64-hex `exact_sha256` and non-empty dispatch
  evidence. A row that merely exists is not admitted.
- `lookup_solution(table, signature)` returns `SIGNATURE_INCOMPLETE`,
  `ENTRY_NOT_ADMITTED` or `NO_MATCH_STOCK_FALLBACK` → stock, never a match.
- `configs/gemm_solutions.csv` now carries the full signature header.

**Evidence.** `tests/test_solutions.py` (17 tests), including
`::test_same_problem_size_different_device_changes_the_key` and
`::test_legacy_mnk_only_row_is_not_admitted`.

### R01.6 — memory PASS from physical capacity

**Observed defect.** `src/qir_xtx/guard.py:147`

```python
r.memory_profile = "PASS" if gi["vram_gib"] >= EXPECTED_MIN_VRAM_GIB else "FAIL"
```

A 24 GiB card can still spill to shared memory — the campaign itself measured
4.37 GiB of spill at 22.46 GiB dedicated peak. Capacity is not a profile.

**Correction.** New module `src/qir_xtx/memory.py` keeps five components
separate: `hardware_capacity`, `runtime_budget`, `model_memory_qualification`,
`sampled_peak`, `workload_result`. `MEMORY_PROFILE_PASS` requires all five plus
a qualified model measurement, a peak within an explicitly recorded runtime
budget, no shared-memory spill and a completed workload. Capacity alone yields
`MEMORY_PROFILE_NOT_ESTABLISHED` with
`capacity_alone_is_not_a_profile: true`. `guard.health()` now always reports
`MEMORY_PROFILE_NOT_ESTABLISHED` unless model-run evidence is supplied.

**Evidence.** `tests/test_guard.py::test_memory_capacity_alone_never_yields_a_memory_pass`,
`tests/test_memory.py` (10 tests).

### R01.7 — runbook referenced a module that did not exist

**Observed defect.** `08_NATIVE_LINUX_QUALIFICATION_CN.md:28`

```bash
python -m qir_xtx.qualify --shapes configs/gemm_shapes.json --out qualify.json
```

There was no `src/qir_xtx/qualify.py`. The preflight flag
`--require-rocm-major 10` (`08_...:22`) also encoded the R01.1 bug.

**Correction.** New module `src/qir_xtx/qualify.py` with a real argparse CLI
(`--help`, shape-file schema validation, profile validation, `--device auto|cpu`,
`--out`), explicit refusal without a HIP device (exit 4), and explicit non-zero
statuses for every failure (2 usage, 3 not admitted, 4 no GPU, 5 identity, 10
not implemented). The success path returns
`QUALIFICATION_NOT_IMPLEMENTED` (exit 10) because this build contains no
qualification runtime — it never prints a qualified result. Preflight now takes
`--require-sdk 10.2`. The runbook was rewritten to commands that exist and
states that only the CPU stage has been executed.

**Evidence.** `tests/test_qualify_cli.py` (16 tests); real command exit codes in
`DELIVERY_CPU_ACCEPTANCE.json` and `evidence/R01_QUALIFY_CLI.json`.

### R01.8 — governance labels

**Observed defect.** `configs/profiles.json:6,11,17` used
`"state": "RESEARCH_CANDIDATE_DISABLED"`, which is not part of any state
machine and left the default ambiguous; the package mixed "usable" claims with
research-candidate reality.

**Correction.** `configs/profiles.json` schema `qir-xtx-profiles/2` with
`package_label: RESEARCH_ENGINEERING_CANDIDATE`,
`product_admission: PRODUCT_ADMISSION_NOT_ESTABLISHED`, `default_state: OFF`,
every profile `state: OFF`, `admission: NOT_ADMITTED`, `enabled: false`. The
README and runbook state the same. `tests/test_governance.py` (10 tests) enforces it,
including that no runbook references a missing module or script.

## 2. Verification performed

- `C:\P19\venv\Scripts\python.exe -m pytest delivery/qir-xtx-1.0/tests -q` — see
  `evidence/R01_PYTEST.txt` for the raw output and summary line.
- Real CLI runs on the Windows host (GPU present, no admitted profile):
  `python -m qir_xtx.qualify --help` → 0; `... --profile x` → 2;
  `... --profile PERFORMANCE` → 5 (SDK identity not established); `... --device cpu`
  → 4.
- Real `scripts/health_check.py` and `scripts/preflight.py` runs on this host:
  numerical self-test PASS, SDK identity not established, dispatch unverified,
  memory not established, product not established.

## 3. What this work does not establish

- No Linux GPU qualification, no ROCm 10.2 execution, no end-to-end model run.
- No runtime implementation: `ACTIVE` and `ACTUAL_DISPATCH_VERIFIED` remain
  unreachable; activation reports `ACTIVATION_NOT_IMPLEMENTED`.
- No measurement of any optimization: the solution registry is empty and no
  signature is admitted.
- `PRODUCT_ADMISSION_NOT_ESTABLISHED` remains the product status.
