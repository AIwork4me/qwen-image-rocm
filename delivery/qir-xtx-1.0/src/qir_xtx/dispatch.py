"""Dispatch-claim verification (R01.3, stock-fallback masquerade).

A numerical PASS cannot prove that an optimized kernel ran.  This layer reads a
dispatch receipt that states what the caller *claims* ran and what the runtime
*observed*, and refuses to call a stock fallback an optimization hit.
"""

from __future__ import annotations

import re

LAYER = "gemm_dispatch"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_CLAIM_KEYS = ("profile", "solution_id", "backend", "signature_key",
                       "library_name", "library_sha256")
REQUIRED_OBSERVED_KEYS = ("backend", "algorithm", "dispatch_id", "library_name",
                          "library_sha256")


def _missing(mapping: dict, keys) -> list[str]:
    missing = []
    for key in keys:
        value = mapping.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(key)
    return missing


def verify_dispatch_claims(receipt: dict | None) -> dict:
    """Classify a dispatch receipt.

    Statuses
    --------
    ``ACTUAL_DISPATCH_VERIFIED``      claimed and observed agree, with a dispatch id
    ``STOCK_ONLY_NO_OPTIMIZATION``    nothing optimized was claimed
    ``DISPATCH_NOT_VERIFIED``         no receipt, or an incomplete one
    ``STOCK_FALLBACK_MASQUERADE``     an optimization was claimed, stock was observed
    ``DISPATCH_MISMATCH``             other claimed/observed disagreement
    """
    if not receipt:
        return {
            "schema": "qir-xtx-dispatch-receipt/1",
            "status": "DISPATCH_NOT_VERIFIED",
            "reason": "NO_RECEIPT",
            "detail": "no dispatch receipt was supplied; dispatch is unproven",
            "may_claim_dispatch": False,
            "may_claim_optimization": False,
        }
    claimed = receipt.get("claimed") or {}
    observed = receipt.get("observed") or {}
    missing_claimed = _missing(claimed, REQUIRED_CLAIM_KEYS)
    missing_observed = _missing(observed, REQUIRED_OBSERVED_KEYS)
    if missing_claimed or missing_observed:
        return {
            "schema": "qir-xtx-dispatch-receipt/1",
            "status": "DISPATCH_NOT_VERIFIED",
            "reason": "RECEIPT_INCOMPLETE",
            "missing_claimed": missing_claimed,
            "missing_observed": missing_observed,
            "may_claim_dispatch": False,
            "may_claim_optimization": False,
        }

    claimed_backend = str(claimed.get("backend"))
    observed_backend = str(observed.get("backend"))
    if claimed_backend == "stock":
        return {
            "schema": "qir-xtx-dispatch-receipt/1",
            "status": "STOCK_ONLY_NO_OPTIMIZATION",
            "reason": "CLAIM_IS_STOCK",
            "may_claim_dispatch": False,
            "may_claim_optimization": False,
        }
    if observed_backend == "stock":
        return {
            "schema": "qir-xtx-dispatch-receipt/1",
            "status": "STOCK_FALLBACK_MASQUERADE",
            "reason": "CLAIMED_OPTIMIZATION_OBSERVED_STOCK",
            "claimed": {"backend": claimed_backend, "solution_id": claimed.get("solution_id")},
            "observed": {"backend": observed_backend, "algorithm": observed.get("algorithm")},
            "may_claim_dispatch": False,
            "may_claim_optimization": False,
        }

    mismatches = []
    if claimed_backend != observed_backend:
        mismatches.append({"field": "backend", "claimed": claimed_backend,
                           "observed": observed_backend})
    if str(claimed.get("solution_id")) != str(observed.get("algorithm")):
        mismatches.append({"field": "solution_id/algorithm",
                           "claimed": claimed.get("solution_id"),
                           "observed": observed.get("algorithm")})
    if str(claimed.get("library_sha256")) != str(observed.get("library_sha256")):
        mismatches.append({"field": "library_sha256",
                           "claimed": claimed.get("library_sha256"),
                           "observed": observed.get("library_sha256")})
    if mismatches:
        return {
            "schema": "qir-xtx-dispatch-receipt/1",
            "status": "DISPATCH_MISMATCH",
            "reason": "CLAIMED_OBSERVED_DISAGREE",
            "mismatches": mismatches,
            "may_claim_dispatch": False,
            "may_claim_optimization": False,
        }

    if not _HEX64.match(str(observed.get("library_sha256"))):
        return {
            "schema": "qir-xtx-dispatch-receipt/1",
            "status": "DISPATCH_NOT_VERIFIED",
            "reason": "OBSERVED_LIBRARY_HASH_INVALID",
            "observed": observed.get("library_sha256"),
            "may_claim_dispatch": False,
            "may_claim_optimization": False,
        }

    return {
        "schema": "qir-xtx-dispatch-receipt/1",
        "status": "ACTUAL_DISPATCH_VERIFIED",
        "reason": "CLAIMED_OBSERVED_AGREE",
        "dispatch_id": observed.get("dispatch_id"),
        "claimed": {"backend": claimed_backend, "solution_id": claimed.get("solution_id")},
        "observed": {"backend": observed_backend, "algorithm": observed.get("algorithm")},
        "may_claim_dispatch": True,
        "may_claim_optimization": True,
        "note": "dispatch evidence only; numerical PASS remains a separate layer",
    }
