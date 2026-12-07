"""Append-only experiment ledgers for QIR-KERNEL-1.1."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAMP = ROOT / "campaign" / "qir-kernel-1.1"
CAMP.mkdir(parents=True, exist_ok=True)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def append(name, rec):
    rec = {"ts": _now(), **rec}
    p = CAMP / name
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def experiment(eid, **kw):
    return append("EXPERIMENT_REGISTRY.jsonl", {"experiment_id": eid, **kw})


def execution(eid, **kw):
    return append("EXECUTION_LEDGER.jsonl", {"experiment_id": eid, **kw})


def candidate(cid, **kw):
    return append("CANDIDATE_REGISTRY.jsonl", {"candidate_id": cid, **kw})


def negative(eid, **kw):
    return append("NEGATIVE_RESULTS.jsonl", {"experiment_id": eid, **kw})


def failure(eid, **kw):
    return append("FAILURE_RCA_LEDGER.jsonl", {"experiment_id": eid, **kw})


def autotune(eid, **kw):
    return append("AUTOTUNE_LEDGER.jsonl", {"experiment_id": eid, **kw})
