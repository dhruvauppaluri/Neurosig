#!/usr/bin/env bash
# Start a command fully detached inside WSL: jobs/pc5070/bg.sh <logfile> <cmd...>
cd "$(dirname "$0")/../.."; mkdir -p logs; log="$1"; shift
setsid nohup "$@" > "$log" 2>&1 < /dev/null &
echo "started pid $! -> $log"
