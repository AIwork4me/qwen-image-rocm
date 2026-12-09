#!/bin/bash
# Immutable, versioned package install. No activation or in-place upgrade.
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${QIR21_PYTHON:-python3}"
CPU_ONLY="${QIR21_CPU_ONLY:-0}"
if [[ "${1:-}" == "--cpu-only" ]]; then CPU_ONLY=1; shift; fi
[[ "$(uname -s)" == Linux ]] || exit 2
if [[ "$CPU_ONLY" != 1 ]]; then
  "$PYTHON" -c 'import torch; assert torch.cuda.is_available() and torch.version.hip'
fi
exec "$PYTHON" "$PKG/scripts/deployment.py" install "$@"
