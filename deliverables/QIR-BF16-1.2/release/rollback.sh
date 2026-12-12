#!/usr/bin/env bash
# PT04 — 回滚：A7 v2 为独立目录 + 默认关闭，回滚 = 移除安装目录/清环境变量
set -u
DEST=${QIR_A7V2_DEST:-$HOME/qir_a7v2}
if [ -d "$DEST" ]; then
  echo "removing $DEST"
  rm -rf "$DEST"
else
  echo "no installation at $DEST (nothing to roll back)"
fi
echo "确保产品环境未设置 QIR_A7V2_ENABLED（默认关闭，无需改动）"
