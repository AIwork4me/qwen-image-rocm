#!/usr/bin/env bash
# PT05/N02 — F0 vs A7 v2 同机 A/B（需孟总产品机；F01.3 修订：有界参考 + 完整对照矩阵）
#
# 用法:
#   ./native_linux_benchmark.sh kernel            # kernel 层基准（A7 三变体）
#   ./native_linux_benchmark.sh f0ab              # F0 A/B：需 QIR_F0_HOOK=<f0_hook.py（暴露 f0_attention(q,k,v)）>
#   ./native_linux_benchmark.sh f0ab --self-test  # 工具自测（NOT-F0 stand-in 适配器；不作 F0 证据）
set -u
DIR="$(cd "$(dirname "$0")/../../product/attention/a7_v2" && pwd)"
NL="$(cd "$(dirname "$0")" && pwd)"
PY=${QIR_PY:-python3}
MODE=${1:-kernel}
cd "$DIR"
case "$MODE" in
  kernel) exec $PY benchmark.py ;;
  f0ab)
    if [ -z "${QIR_F0_HOOK:-}" ] && [ "${2:-}" != "--self-test" ]; then
      echo "ERROR: f0ab 需要 QIR_F0_HOOK=<孟总 F0 挂钩文件（暴露 f0_attention(q,k,v)）>"
      echo "       工具自测可用: $0 f0ab --self-test （NOT-F0 适配器，不作 F0 证据）"
      exit 2
    fi
    exec $PY "$NL/f0ab_compare.py" ${2:-}
    ;;
  *) echo "usage: $0 [kernel|f0ab [--self-test]]"; exit 1 ;;
esac
