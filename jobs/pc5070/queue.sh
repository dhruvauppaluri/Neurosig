#!/usr/bin/env bash
# Whole Phase 18 pipeline on the PC, resume-safe; launched by the Windows scheduled task "Neurosig18".
cd "$(dirname "$0")/../.."; mkdir -p logs
exec >> logs/queue.log 2>&1
echo "=== queue start $(date)"
bash jobs/pc5070/pip.sh > logs/pip.log 2>&1 || { echo "pip failed"; exit 1; }
for i in $(seq 1 240); do                      # wait for the raw inputs (Drive zip in Windows Downloads, or rsync from the Mac)
  [ -f data/phase17/inputs_complete ] || { [ -f /mnt/c/Users/dhruv/Downloads/neurosig18_inputs.zip ] && bash jobs/pc5070/unzip_inputs.sh; }
  [ "$(ls data/phase17/s_*.npz 2>/dev/null | wc -l)" -ge 167 ] && [ "$(ls data/phase14/*.npz 2>/dev/null | wc -l)" -ge 32 ] && [ -f data/phase17/inputs_complete ] && break
  sleep 60
done
[ -f data/phase17/inputs_complete ] || { echo "inputs missing"; exit 1; }
echo "=== prep $(date)"
.venv18/bin/python -c "
import json; s=json.load(open('reports/phase17/sets17.json')); print('\n'.join(x for g in ('pretrain','dev','locked') for x in s[g]))" \
  | xargs -P 8 -I{} .venv18/bin/python -W ignore edge/phase17/prep17.py {} > logs/prep.log 2>&1
echo "cache sessions: $(ls data/phase17/cache | wc -l)"
echo "=== train $(date)"
bash jobs/pc5070/train_all.sh
echo "=== queue end $(date)"
