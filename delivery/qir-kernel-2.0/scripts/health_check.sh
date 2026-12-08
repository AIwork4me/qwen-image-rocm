#!/bin/bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${QIR20_PYTHON:-python3}" "$DIR/health_check.py" "$@"
