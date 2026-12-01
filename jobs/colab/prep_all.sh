#!/usr/bin/env bash
# Build data/phase17/cache from the raw inputs, N parallel workers (default: all CPUs). Skips sessions already built.
cd "$(dirname "$0")/../.."
PY=${PY:-python}
$PY -c "import json; s=json.load(open('reports/phase17/sets17.json')); [print(x) for g in ('pretrain','dev','locked') for x in s[g]]" \
  | xargs -P "${N:-$(nproc)}" -I{} $PY -W ignore edge/phase17/prep17.py {} > logs_prep.txt 2>&1
echo "cache sessions: $(ls data/phase17/cache | wc -l) (expect 199)"
