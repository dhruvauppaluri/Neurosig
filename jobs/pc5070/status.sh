#!/usr/bin/env bash
# Print what is running and the tail of every log: jobs/pc5070/status.sh
cd "$(dirname "$0")/../.."
echo "== procs"; pgrep -af "pip.sh|pip install|prep17|train18|eval18|train_all" | grep -v pgrep || echo none
for f in logs/*.log; do [ -f "$f" ] && { echo "== $f"; tail -n 3 "$f" | cut -c1-300; }; done
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv,noheader
echo "== cache $(ls data/phase17/cache 2>/dev/null | wc -l) sessions; ckpts: $(ls data/phase18/ckpt 2>/dev/null | tr '\n' ' ')"
