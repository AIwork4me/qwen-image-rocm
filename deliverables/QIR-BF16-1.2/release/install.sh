#!/usr/bin/env bash
# PT04 — A7 v2 组件安装（隔离拷贝，不触碰产品文件；回滚 = 删除目标目录）
set -eu
DEST=${QIR_A7V2_DEST:-$HOME/qir_a7v2}
SRC="$(cd "$(dirname "$0")/../product/attention/a7_v2" && pwd)"
echo "install: $SRC -> $DEST"
mkdir -p "$DEST"
cp "$SRC"/*.py "$SRC"/*.json "$SRC"/LICENSE "$SRC"/NOTICE "$SRC"/README_CN.md "$DEST/"
echo "installed. enable per-call with QIR_A7V2_ENABLED=1 (default off)."
echo "verify: ./validate.sh"
