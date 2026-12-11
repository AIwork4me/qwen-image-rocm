#!/bin/bash
source "$(dirname "$0")/_common.sh"
say "performance tables from the raw ledger"
python3 "$QIR_DELIV/benchmarks/summarize.py" "$QIR_DELIV/evidence/W08/bench_raw.csv" | tee "$QIR_DELIV/evidence/W08/perf_tables.md"
say "quality"
[ -f "$QIR_DELIV/evidence/W10/per_image_scores.csv" ] && tail -n +2 "$QIR_DELIV/evidence/W10/per_image_scores.csv" | head -10
say "stability"
[ -f "$QIR_DELIV/evidence/W11/stability.csv" ] && cat "$QIR_DELIV/evidence/W11/stability.csv"
say "evidence index"
( cd "$QIR_DELIV" && find . -type f ! -path "./evidence_index/*" -print0 | sort -z | xargs -0 sha256sum > evidence_index/EVIDENCE_SHA256.txt && wc -l evidence_index/EVIDENCE_SHA256.txt )
echo "reports: $QIR_DELIV/reports"
