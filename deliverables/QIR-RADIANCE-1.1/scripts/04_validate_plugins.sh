#!/bin/bash
source "$(dirname "$0")/_common.sh"
say "plugin admission (server log)"
grep -E "^D loader.cpp" /tmp/qir_check.log || true
grep -q "libr3d" /tmp/qir_check.log || die "libr3d not loaded"
grep -q "gfx1100" /tmp/qir_check.log || die "no gfx1100 code object"
say "row count"
grep -o "libr3d 0.1.0.*" /tmp/qir_check.log | head -1
echo "G03 plugins PASS"
