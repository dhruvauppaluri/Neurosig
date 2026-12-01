#!/usr/bin/env bash
# Train Phase 18 runs in the rule's priority order on the local GPU; each run resumes from its checkpoint.
# Usage: jobs/pc5070/train_all.sh [run ...]   (default: main_s0 main_s1 scale50 scale25)
set -uo pipefail
cd "$(dirname "$0")/../.."
export NS18_CKPT="$PWD/data/phase18/ckpt" PYTHONUNBUFFERED=1
mkdir -p logs
RUNS=("$@"); [ ${#RUNS[@]} -eq 0 ] && RUNS=(main_s0 main_s1 scale50 scale25)
for r in "${RUNS[@]}"; do
  [ -f "data/phase18/ckpt/p18_${r}.final.pt" ] && { echo "$r already done"; continue; }
  echo "=== $r $(date)"; .venv18/bin/python -W ignore scripts/phase18/train18.py "$r" >> "logs/train18_${r}.log" 2>&1 || echo "$r exited $?"
done
echo "ALL DONE $(date)"
