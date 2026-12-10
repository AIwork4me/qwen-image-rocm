#!/usr/bin/env python3
"""Explicit, transactional profile activation.

Activation is a state machine, not a file write.  This build has no runtime
implementation, so the best reachable state is ``CONFIG_VALIDATED`` and the
command reports ``ACTIVATION_NOT_IMPLEMENTED`` (exit 10).  It never writes an
``ENABLED``/``ACTIVE`` state that would imply an optimization is live.

Exit codes
----------
0   status read / rollback performed
2   usage error (unknown profile, missing parameters)
3   no admitted solution / profile not admitted
4   --enable missing (activation is never implicit)
5   SDK identity not established or not the target
6   illegal state transition
10  activation not implemented (this build)
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qir_xtx import activation, guard  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="QIR-XTX explicit profile activation")
    parser.add_argument("--state-dir", default=str(guard.STATE_DIR))
    parser.add_argument("--profile", default=None)
    parser.add_argument("--solutions", default=None, help="signature-keyed solution registry CSV")
    parser.add_argument("--enable", action="store_true",
                        help="required; activation is never implicit")
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--stock-restore-evidence", default=None,
                        help="verified artefact proving the stock path was restored")
    args = parser.parse_args()

    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)

    if args.rollback:
        code, payload = activation.run_rollback(
            state_dir,
            Path(args.stock_restore_evidence) if args.stock_restore_evidence else None,
        )
        print(json.dumps(payload, indent=1, ensure_ascii=False))
        return code

    if args.status:
        code, payload = activation.run_status(state_dir)
        print(json.dumps(payload, indent=1, ensure_ascii=False))
        return code

    if not args.enable:
        print(json.dumps({
            "schema": activation.SCHEMA,
            "status": "ENABLE_FLAG_REQUIRED",
            "exit_code": activation.EXIT_MISSING_ENABLE,
            "error": "activation requires --enable; default is OFF",
            "note": "no state was written",
        }, indent=1))
        return activation.EXIT_MISSING_ENABLE

    if not args.profile:
        print(json.dumps({
            "schema": activation.SCHEMA,
            "status": "PROFILE_REQUIRED",
            "exit_code": activation.EXIT_USAGE,
            "error": "--profile is required with --enable",
            "note": "no state was written",
        }, indent=1))
        return activation.EXIT_USAGE

    identity_eval = None
    if not args.solutions:
        # No table means no admission; still report the identity verdict when it is cheap.
        identity_eval = _identity_or_none()

    try:
        code, payload = activation.run_enable(
            args.profile,
            Path(args.solutions) if args.solutions else None,
            state_dir,
            identity_eval=identity_eval,
        )
    except activation.RuntimeStateError as exc:
        code, payload = activation.EXIT_USAGE, {
            "schema": activation.SCHEMA,
            "status": "ACTIVATION_ERROR",
            "exit_code": activation.EXIT_USAGE,
            "error": exc.message,
            "code": exc.code,
            "detail": exc.detail,
            "note": "no state was written",
        }
    print(json.dumps(payload, indent=1, ensure_ascii=False))
    return code


def _identity_or_none():
    try:
        from qir_xtx.identity import evaluate_identity, probe_sdk_identity
        return evaluate_identity(probe_sdk_identity())
    except Exception:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
