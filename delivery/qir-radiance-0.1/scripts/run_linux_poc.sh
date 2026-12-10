#!/usr/bin/env bash
# QIR-RADIANCE-0.1 Linux runner. Prints the expected blocker on gfx1100 rather than pretending.
set -euo pipefail
REPO=${1:-$PWD/radiance}
cd "$REPO"
git checkout be9bcf820d64efac4bb60975dd13c68537d2da58
./build.sh
build/bin/radiance --version || true
echo "gfx1100 note: qwenimage21 needs 17 ops that libr3d does not declare."
echo "Expect RAD_E_UNSUPPORTED at declare on gfx1100; use gfx1201 or a ported libr3d."
