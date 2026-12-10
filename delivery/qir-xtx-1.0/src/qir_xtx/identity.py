"""ROCm SDK identity record (R01.1).

The historical bug: the guard derived the "ROCm major" from ``torch.version.hip``
and compared that number with the SDK target.  HIP and the ROCm SDK use
*independent* version numbers, so the old code both rejected valid SDK 10.2
hosts (HIP 7.x) and accepted a matching HIP as proof of an SDK that was never
inspected.

This module builds an explicit :class:`SDKIdentity` record from independent
evidence per field.  A HIP version is never promoted to an SDK version; an
unknown SDK version stays unknown and the verdict is
``SDK_IDENTITY_NOT_ESTABLISHED``.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .errors import GuardError

SCHEMA = "qir-xtx-sdk-identity/1"

#: Product target for the Linux delivery.  Only used to compare against the
#: *explicitly observed* SDK version, never against HIP.
TARGET_SDK_MAJOR = 10
TARGET_SDK_MINOR = 2
TARGET_SDK_TEXT = f"{TARGET_SDK_MAJOR}.{TARGET_SDK_MINOR}"

#: Libraries whose identity must be recorded before SDK identity is established.
REQUIRED_LIBRARIES = ("amdhip64", "rocblas", "hipblaslt", "miopen")

#: Separate version field for each library (amdhip64 is covered by
#: ``hip_runtime_version``).
LIBRARY_VERSION_FIELDS = {
    "rocblas": "rocblas_version",
    "hipblaslt": "hipblaslt_version",
    "miopen": "miopen_version",
}

#: Only evidence that actually names the SDK may populate ``rocm_sdk_version``.
ALLOWED_SDK_VERSION_SOURCES = (
    "rocm_path_info_version",
    "rocm_sdk_core_info_version",
    "rocm_dist_info_metadata",
)

#: Explicitly forbidden sources, mapped to the rejection they must raise.
FORBIDDEN_SDK_VERSION_SOURCES = {
    "hip_runtime": "SDK_VERSION_DERIVED_FROM_HIP",
    "torch_version_hip": "SDK_VERSION_DERIVED_FROM_HIP",
    "inferred": "SDK_VERSION_DERIVED_FROM_HIP",
}

PLATFORM_IDENTITY_KEYS = ("os", "machine", "python", "rocm_path", "gpu_arch")

_SEMVER_RE = re.compile(r"^\s*(\d+)\.(\d+)(?:\.(\d+))?")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def parse_version(text: str | None) -> tuple[int, int, int | None] | None:
    """Parse ``major.minor[.patch]`` and ignore any trailing noise."""
    if not text:
        return None
    m = _SEMVER_RE.match(str(text))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) is not None else None


def _sdk_matches_target(version: str | None) -> bool:
    parsed = parse_version(version)
    return parsed is not None and (parsed[0], parsed[1]) == (TARGET_SDK_MAJOR, TARGET_SDK_MINOR)


def _value_or_none(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


@dataclass(frozen=True)
class SDKIdentity:
    """Explicit identity record.  One field, one independent evidence source."""

    rocm_sdk_version: str | None = None
    hip_runtime_version: str | None = None
    torch_build: str | None = None
    rocblas_version: str | None = None
    hipblaslt_version: str | None = None
    miopen_version: str | None = None
    loaded_library_hashes: dict = field(default_factory=dict)
    platform_identity: dict = field(default_factory=dict)
    sdk_version_source: str | None = None
    library_evidence: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "rocm_sdk_version": self.rocm_sdk_version,
            "hip_runtime_version": self.hip_runtime_version,
            "torch_build": self.torch_build,
            "rocblas_version": self.rocblas_version,
            "hipblaslt_version": self.hipblaslt_version,
            "miopen_version": self.miopen_version,
            "loaded_library_hashes": dict(sorted(self.loaded_library_hashes.items())),
            "platform_identity": dict(sorted(self.platform_identity.items())),
            "sdk_version_source": self.sdk_version_source,
            "library_evidence": self.library_evidence,
            "evidence": self.evidence,
        }

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), default=str)

    @property
    def identity_sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def evaluate_identity(
    identity: SDKIdentity,
    target_major: int = TARGET_SDK_MAJOR,
    target_minor: int = TARGET_SDK_MINOR,
) -> dict:
    """Evaluate an identity record against the SDK target and the schema.

    Two separate verdicts are produced:

    ``status``
        ``SDK_IDENTITY_ESTABLISHED`` only when every identity field is backed by
        concrete evidence.  Otherwise ``SDK_IDENTITY_NOT_ESTABLISHED``.
    ``accepted``
        True only when the identity is established *and* the recorded SDK
        version is the delivery target.  Acceptance is never inferred from HIP.
    """

    checks: list[dict] = []
    rejections: list[dict] = []

    def check(name: str, ok: bool, code: str | None = None, detail: dict | None = None,
              identity_level: bool = True) -> bool:
        ok = bool(ok)
        checks.append({"check": name, "ok": ok})
        if not ok and code:
            rejections.append({
                "code": code,
                "check": name,
                "detail": detail or {},
                "identity_level": identity_level,
            })
        return ok

    # 1. SDK version itself -------------------------------------------------
    sdk = _value_or_none(identity.rocm_sdk_version)
    check("rocm_sdk_version_present", sdk is not None, "SDK_VERSION_MISSING",
          {"field": "rocm_sdk_version"})
    source = identity.sdk_version_source
    if source is None:
        check("sdk_version_source_present", False, "SDK_VERSION_SOURCE_MISSING",
              {"allowed": list(ALLOWED_SDK_VERSION_SOURCES)})
    else:
        if source in FORBIDDEN_SDK_VERSION_SOURCES:
            check("sdk_version_source_allowed", False,
                  FORBIDDEN_SDK_VERSION_SOURCES[source],
                  {"source": source,
                   "rule": "HIP is not the ROCm SDK; an SDK version must come from SDK metadata"})
        else:
            check("sdk_version_source_allowed", source in ALLOWED_SDK_VERSION_SOURCES,
                  "SDK_VERSION_SOURCE_UNKNOWN",
                  {"source": source, "allowed": list(ALLOWED_SDK_VERSION_SOURCES)})
    parsed_sdk = parse_version(sdk)
    check("rocm_sdk_version_parseable", parsed_sdk is not None, "SDK_VERSION_UNPARSEABLE",
          {"value": sdk})

    # 2. HIP runtime is an independent field --------------------------------
    hip = _value_or_none(identity.hip_runtime_version)
    parsed_hip = parse_version(hip)
    check("hip_runtime_version_present", hip is not None, "HIP_RUNTIME_MISSING",
          {"field": "hip_runtime_version"})
    check("hip_runtime_version_parseable", parsed_hip is not None, "HIP_RUNTIME_UNPARSEABLE",
          {"value": hip})

    # 3. torch build must be a ROCm build consistent with HIP ----------------
    torch_build = _value_or_none(identity.torch_build)
    check("torch_build_present", torch_build is not None, "TORCH_BUILD_MISSING",
          {"field": "torch_build"})
    build_tag = re.search(r"\+rocm(\d+)\.(\d+)", torch_build or "")
    check("torch_build_is_rocm", build_tag is not None, "TORCH_BUILD_NOT_ROCM",
          {"torch_build": torch_build})
    if build_tag and parsed_hip is not None:
        build_hip = (int(build_tag.group(1)), int(build_tag.group(2)))
        check("torch_build_matches_hip", build_hip == (parsed_hip[0], parsed_hip[1]),
              "HIP_RUNTIME_TORCH_MISMATCH",
              {"torch_build_hip": "%d.%d" % build_hip,
               "hip_runtime": hip})

    # 4. Library versions ----------------------------------------------------
    for lib, attr in LIBRARY_VERSION_FIELDS.items():
        value = _value_or_none(getattr(identity, attr))
        check(f"library_version_present:{lib}", value is not None,
              "REQUIRED_LIBRARY_VERSION_MISSING", {"library": lib, "field": attr})
        if value is not None:
            check(f"library_version_parseable:{lib}", parse_version(value) is not None,
                  "LIBRARY_VERSION_UNPARSEABLE", {"library": lib, "value": value})

    # 5. Loaded library hashes ----------------------------------------------
    hashes = identity.loaded_library_hashes or {}
    for lib in REQUIRED_LIBRARIES:
        value = hashes.get(lib)
        if value is None:
            check(f"library_hash_present:{lib}", False, "LOADED_LIBRARY_HASH_MISSING",
                  {"library": lib})
        else:
            check(f"library_hash_valid:{lib}", bool(_HEX64_RE.match(str(value))),
                  "LOADED_LIBRARY_HASH_INVALID", {"library": lib, "value": value})

    # 6. Platform identity ---------------------------------------------------
    missing_platform = [
        key for key in PLATFORM_IDENTITY_KEYS
        if _value_or_none((identity.platform_identity or {}).get(key)) in (None, "UNKNOWN")
        or (identity.platform_identity or {}).get(key) == ""
    ]
    check("platform_identity_complete", not missing_platform,
          "PLATFORM_IDENTITY_INCOMPLETE", {"missing": missing_platform})

    # 7. Conflicting HIP evidence (only when the probe captured two sources) --
    hip_sources = (identity.evidence or {}).get("hip_version_sources") or {}
    distinct = sorted({str(v) for v in hip_sources.values() if v})
    check("hip_evidence_consistent", len(distinct) <= 1, "HIP_VERSION_EVIDENCE_CONFLICT",
          {"sources": hip_sources})

    # 8. Target comparison ---------------------------------------------------
    matched = parsed_sdk is not None and (parsed_sdk[0], parsed_sdk[1]) == (target_major, target_minor)
    check("rocm_sdk_is_target", matched, "SDK_VERSION_NOT_TARGET",
          {"expected": f"{target_major}.{target_minor}", "observed": sdk},
          identity_level=False)

    established = not [r for r in rejections if r["identity_level"]]
    accepted = established and not rejections
    status = "SDK_IDENTITY_ESTABLISHED" if established else "SDK_IDENTITY_NOT_ESTABLISHED"

    return {
        "schema": SCHEMA + "/evaluation",
        "status": status,
        "accepted": accepted,
        "target": {"sdk": f"{target_major}.{target_minor}", "matched": matched},
        "identity_sha256": identity.identity_sha256,
        "checks": checks,
        "rejections": rejections,
        "profile_must_stay_disabled": not accepted,
        "identity": identity.to_dict(),
        "rules_of_evidence": {
            "hip_major_is_not_sdk_major": True,
            "matching_hip_never_approves_sdk": True,
            "sdk10_2_with_hip7_is_not_rejected_because_of_hip": True,
        },
    }


def require_identity(evaluation: dict) -> dict:
    """Raise a typed guard error unless the identity is established and accepted."""
    if evaluation.get("status") != "SDK_IDENTITY_ESTABLISHED":
        codes = [r["code"] for r in evaluation.get("rejections", []) if r.get("identity_level")]
        raise GuardError(
            "sdk_identity",
            "SDK_IDENTITY_NOT_ESTABLISHED",
            "ROCm SDK identity cannot be established from the observed evidence",
            {"rejections": codes, "identity_sha256": evaluation.get("identity_sha256")},
        )
    if not evaluation.get("accepted"):
        codes = [r["code"] for r in evaluation.get("rejections", [])]
        raise GuardError(
            "sdk_identity",
            "SDK_VERSION_NOT_TARGET",
            "ROCm SDK identity is established but does not match the delivery target",
            {"rejections": codes, "target": evaluation.get("target")},
        )
    return evaluation


# ---------------------------------------------------------------------------
# Live probe
# ---------------------------------------------------------------------------

def _candidate_roots() -> list[Path]:
    roots: list[Path] = []
    for env in ("ROCM_PATH", "ROCM_HOME", "HIP_PATH"):
        value = os.environ.get(env)
        if value:
            roots.append(Path(value))
    roots.append(Path("/opt/rocm"))
    try:
        for child in sorted(Path("/opt").glob("rocm-*")):
            roots.append(child)
    except OSError:
        pass
    for entry in list(sys.path):
        if not entry:
            continue
        try:
            base = Path(entry)
        except (TypeError, ValueError):
            continue
        roots.append(base / "_rocm_sdk_core")
        roots.append(base / "_rocm_sdk_libraries")
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        try:
            if not root.is_dir():
                continue
            key = str(root.resolve())
        except OSError:
            continue
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _sdk_version_from_root(root: Path) -> tuple[str, str] | None:
    marker = root / ".info" / "version"
    if marker.is_file():
        text = _read_text(marker)
        if text:
            source = ("rocm_sdk_core_info_version"
                      if root.name.startswith("_rocm_sdk_") else "rocm_path_info_version")
            return text, source
    return None


def _dist_metadata_sdk_version() -> str | None:
    try:
        from importlib import metadata
    except Exception:  # pragma: no cover - importlib.metadata is stdlib
        return None
    for dist in ("rocm-sdk-core", "rocm_sdk_core", "rocm"):
        try:
            value = metadata.version(dist)
        except Exception:
            continue
        if value:
            return value
    return None


def _hip_version_from_root(root: Path) -> str | None:
    marker = root / "bin" / ".hipVersion"
    if not marker.is_file():
        return None
    text = _read_text(marker)
    if not text:
        return None
    values: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip()
    try:
        return "%s.%s.%s" % (
            values["HIP_VERSION_MAJOR"],
            values["HIP_VERSION_MINOR"],
            values["HIP_VERSION_PATCH"],
        )
    except KeyError:
        return None


def _sha256_file(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _windows_file_version(path: Path) -> str | None:
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class VS_FIXEDFILEINFO(ctypes.Structure):
            _fields_ = [
                ("dwSignature", wintypes.DWORD),
                ("dwStrucVersion", wintypes.DWORD),
                ("dwFileVersionMS", wintypes.DWORD),
                ("dwFileVersionLS", wintypes.DWORD),
                ("dwProductVersionMS", wintypes.DWORD),
                ("dwProductVersionLS", wintypes.DWORD),
                ("dwFileFlagsMask", wintypes.DWORD),
                ("dwFileFlags", wintypes.DWORD),
                ("dwFileOS", wintypes.DWORD),
                ("dwFileType", wintypes.DWORD),
                ("dwFileSubtype", wintypes.DWORD),
                ("dwFileDateMS", wintypes.DWORD),
                ("dwFileDateLS", wintypes.DWORD),
            ]

        size = ctypes.windll.version.GetFileVersionInfoSizeW(str(path), None)
        if not size:
            return None
        buffer = ctypes.create_string_buffer(size)
        if not ctypes.windll.version.GetFileVersionInfoW(str(path), 0, size, buffer):
            return None
        pointer = ctypes.c_void_p()
        length = wintypes.UINT()
        if not ctypes.windll.version.VerQueryValueW(
            buffer, "\\", ctypes.byref(pointer), ctypes.byref(length)
        ):
            return None
        info = ctypes.cast(pointer, ctypes.POINTER(VS_FIXEDFILEINFO)).contents
        return "%d.%d.%d" % (
            info.dwFileVersionMS >> 16,
            info.dwFileVersionMS & 0xFFFF,
            info.dwFileVersionLS >> 16,
        )
    except Exception:
        return None


def _version_from_filename(name: str) -> str | None:
    match = re.search(r"\.so\.(\d+(?:\.\d+)+)", name)
    return match.group(1) if match else None


def _library_version(path: Path) -> str | None:
    version = _windows_file_version(path)
    if version:
        return version
    return _version_from_filename(path.name)


_LIBRARY_GLOBS = {
    "amdhip64": ("amdhip64_*.dll", "amdhip64.dll", "libamdhip64.so*"),
    "rocblas": ("rocblas.dll", "librocblas.so*"),
    "hipblaslt": ("libhipblaslt.dll", "hipblaslt.dll", "libhipblaslt.so*"),
    "miopen": ("MIOpen.dll", "libMIOpen.so*", "libmiopen.so*"),
}


def _find_library(roots: list[Path], lib: str) -> Path | None:
    candidates: list[Path] = []
    for root in roots:
        for sub in ("bin", "lib", "lib64"):
            directory = root / sub
            if not directory.is_dir():
                continue
            for pattern in _LIBRARY_GLOBS[lib]:
                candidates.extend(sorted(directory.glob(pattern)))
    files = [p for p in candidates if p.is_file()]
    if not files:
        return None

    def sort_key(path: Path):
        parsed = parse_version(_version_from_filename(path.name) or _windows_file_version(path))
        return (parsed or (0, 0, 0), str(path))

    return sorted(files, key=sort_key)[-1]


def _gpu_facts_from_torch() -> dict:
    try:
        import torch
    except Exception:
        return {"available": False, "reason": "torch import failed"}
    try:
        if not torch.cuda.is_available():
            return {"available": False, "reason": "torch reports no HIP device"}
        props = torch.cuda.get_device_properties(0)
        return {
            "available": True,
            "name": props.name,
            "arch": getattr(props, "gcnArchName", None),
            "vram_bytes": int(props.total_memory),
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {"available": False, "reason": f"torch GPU probe failed: {exc}"}


def discover_sdk_version() -> dict:
    """Cheap SDK-version discovery (metadata only, no library hashing)."""
    for root in _candidate_roots():
        found = _sdk_version_from_root(root)
        if found:
            return {"rocm_sdk_version": found[0], "sdk_version_source": found[1],
                    "root": str(root)}
    metadata_version = _dist_metadata_sdk_version()
    if metadata_version:
        return {"rocm_sdk_version": metadata_version,
                "sdk_version_source": "rocm_dist_info_metadata", "root": None}
    return {"rocm_sdk_version": None, "sdk_version_source": None, "root": None}


def probe_sdk_identity(gpu: dict | None = None) -> SDKIdentity:
    """Build an identity record from the live host.

    Missing evidence stays missing.  The probe never substitutes a HIP version
    for an SDK version, and never invents a library version.
    """
    roots = _candidate_roots()
    discovered = discover_sdk_version()
    sdk_version = discovered["rocm_sdk_version"]
    sdk_source = discovered["sdk_version_source"]

    hip_sources: dict[str, str] = {}
    for root in roots:
        value = _hip_version_from_root(root)
        if value:
            hip_sources["hip_version_file"] = value
            break
    try:
        import torch
        torch_build = torch.__version__
        torch_hip = getattr(torch.version, "hip", None)
        if torch_hip:
            hip_sources["torch_version_hip"] = str(torch_hip)
    except Exception:
        torch_build = None
    hip_version = hip_sources.get("hip_version_file") or hip_sources.get("torch_version_hip")

    if gpu is None:
        gpu = _gpu_facts_from_torch()

    hashes: dict[str, str] = {}
    library_evidence: dict[str, dict] = {}
    versions: dict[str, str | None] = {}
    for lib in REQUIRED_LIBRARIES:
        path = _find_library(roots, lib)
        if path is None:
            library_evidence[lib] = {"path": None, "present": False}
            continue
        version = _library_version(path)
        versions[lib] = version
        digest = _sha256_file(path)
        if digest:
            hashes[lib] = digest
        library_evidence[lib] = {
            "path": str(path),
            "present": True,
            "version": version,
            "sha256": digest,
        }

    rocm_path = ""
    for root in roots:
        if _sdk_version_from_root(root):
            rocm_path = str(root)
            break
    if not rocm_path and roots:
        rocm_path = str(roots[0])

    platform_identity = {
        "os": platform.system() or "",
        "os_release": platform.release() or "",
        "machine": platform.machine() or "",
        "python": platform.python_version(),
        "gpu_arch": str(gpu.get("arch") or "UNKNOWN"),
        "gpu_name": str(gpu.get("name") or "UNKNOWN"),
        "rocm_path": rocm_path,
    }

    return SDKIdentity(
        rocm_sdk_version=sdk_version,
        hip_runtime_version=hip_version,
        torch_build=torch_build,
        rocblas_version=versions.get("rocblas"),
        hipblaslt_version=versions.get("hipblaslt"),
        miopen_version=versions.get("miopen"),
        loaded_library_hashes=hashes,
        platform_identity=platform_identity,
        sdk_version_source=sdk_source,
        library_evidence=library_evidence,
        evidence={
            "hip_version_sources": hip_sources,
            "probe_roots": [str(p) for p in roots],
            "gpu": gpu,
        },
    )


# ---------------------------------------------------------------------------
# Published contract (single source of truth for SDK_IDENTITY_CONTRACT.json)
# ---------------------------------------------------------------------------

def sdk_identity_contract() -> dict:
    return {
        "schema": "qir-xtx-sdk-identity-contract/1",
        "package": "qir-xtx-1.1.0",
        "purpose": (
            "Establish, from independent evidence, which ROCm SDK and which "
            "GPU libraries a host actually runs, and decide whether that stack "
            "is the delivery target. HIP is an independent version namespace."
        ),
        "target": {
            "rocm_sdk": TARGET_SDK_TEXT,
            "hip_runtime": "any parseable HIP 7.x line; HIP is not compared to the SDK target",
        },
        "record_fields": {
            "rocm_sdk_version": {
                "type": "string|null",
                "required": True,
                "meaning": "ROCm SDK version from SDK metadata (.info/version, dist metadata)",
                "must_not_be_sourced_from": ["torch.version.hip"],
            },
            "hip_runtime_version": {
                "type": "string|null",
                "required": True,
                "meaning": "HIP runtime version from bin/.hipVersion or torch.version.hip",
            },
            "torch_build": {
                "type": "string|null",
                "required": True,
                "meaning": "torch.__version__; must carry a +rocmMAJOR.MINOR tag consistent with HIP",
            },
            "rocblas_version": {"type": "string|null", "required": True},
            "hipblaslt_version": {"type": "string|null", "required": True},
            "miopen_version": {"type": "string|null", "required": True},
            "loaded_library_hashes": {
                "type": "object",
                "required": True,
                "keys": list(REQUIRED_LIBRARIES),
                "meaning": "sha256 of each required library resolved from the SDK root",
            },
            "platform_identity": {
                "type": "object",
                "required": True,
                "keys": list(PLATFORM_IDENTITY_KEYS),
            },
        },
        "allowed_sdk_version_sources": list(ALLOWED_SDK_VERSION_SOURCES),
        "acceptance_rules": [
            {
                "id": "A1",
                "rule": "all eight identity fields are present and parseable",
                "else": "SDK_IDENTITY_NOT_ESTABLISHED",
            },
            {
                "id": "A2",
                "rule": "rocm_sdk_version comes from an allowed SDK evidence source",
                "else": "SDK_IDENTITY_NOT_ESTABLISHED",
            },
            {
                "id": "A3",
                "rule": "torch_build carries +rocmX.Y and X.Y matches hip_runtime_version X.Y",
                "else": "SDK_IDENTITY_NOT_ESTABLISHED",
            },
            {
                "id": "A4",
                "rule": "all four required libraries have a sha256 and a version",
                "else": "SDK_IDENTITY_NOT_ESTABLISHED",
            },
            {
                "id": "A5",
                "rule": "rocm_sdk_version major.minor equals 10.2",
                "else": "SDK_VERSION_NOT_TARGET (identity established, profile still disabled)",
            },
            {
                "id": "A6",
                "rule": "activation and health may only treat the stack as compatible when A1-A5 hold",
                "else": "profile stays OFF",
            },
        ],
        "rejection_cases": [
            {"code": "SDK_VERSION_MISSING", "condition": "rocm_sdk_version is null",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "SDK_VERSION_DERIVED_FROM_HIP", "condition": "sdk_version_source is hip_runtime/torch_version_hip/inferred",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED",
             "note": "a matching HIP must never auto-approve an SDK"},
            {"code": "SDK_VERSION_SOURCE_MISSING", "condition": "sdk_version_source is null",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "SDK_VERSION_SOURCE_UNKNOWN", "condition": "source outside the allowed list",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "SDK_VERSION_UNPARSEABLE", "condition": "rocm_sdk_version is not MAJOR.MINOR[.PATCH]",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "HIP_RUNTIME_MISSING", "condition": "hip_runtime_version is null",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "HIP_RUNTIME_UNPARSEABLE", "condition": "HIP version is not numeric",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "TORCH_BUILD_MISSING", "condition": "torch_build is null",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "TORCH_BUILD_NOT_ROCM", "condition": "torch_build has no +rocmX.Y tag",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "HIP_RUNTIME_TORCH_MISMATCH", "condition": "torch +rocmX.Y differs from HIP X.Y",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "REQUIRED_LIBRARY_VERSION_MISSING", "condition": "rocblas/hipblaslt/miopen version is null",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "LIBRARY_VERSION_UNPARSEABLE", "condition": "library version is not numeric",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "LOADED_LIBRARY_HASH_MISSING", "condition": "required library hash absent",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "LOADED_LIBRARY_HASH_INVALID", "condition": "hash is not 64 lowercase hex characters",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "PLATFORM_IDENTITY_INCOMPLETE", "condition": "os/machine/python/rocm_path/gpu_arch missing or UNKNOWN",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "HIP_VERSION_EVIDENCE_CONFLICT", "condition": ".hipVersion and torch.version.hip disagree",
             "verdict": "SDK_IDENTITY_NOT_ESTABLISHED"},
            {"code": "SDK_VERSION_NOT_TARGET", "condition": "SDK major.minor != 10.2 while identity is established",
             "verdict": "identity established, accepted=false, profile disabled"},
        ],
        "explicit_non_rules": [
            "HIP major version is not the ROCm SDK major version",
            "a HIP version matching the torch build does not identify the SDK",
            "a non-empty solution table does not admit an algorithm",
            "writing state.json does not activate a runtime",
        ],
        "verdicts": ["SDK_IDENTITY_ESTABLISHED", "SDK_IDENTITY_NOT_ESTABLISHED"],
        "evaluation_output": {
            "status": "SDK_IDENTITY_ESTABLISHED | SDK_IDENTITY_NOT_ESTABLISHED",
            "accepted": "boolean; true only for an established target SDK identity",
            "profile_must_stay_disabled": "boolean; true whenever accepted is false",
            "identity_sha256": "sha256 of the canonical identity record",
        },
    }
