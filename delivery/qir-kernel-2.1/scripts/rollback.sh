#!/bin/bash
# Remove only the verified owned link. Retain package and all user files.
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${QIR21_PYTHON:-python3}" "$PKG/scripts/deployment.py" rollback "$@"
