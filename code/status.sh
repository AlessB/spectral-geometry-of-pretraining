#!/bin/bash
# What is running and how far it got. Progress bars in the logs are stripped so they cannot overwrite the summary.
clean() { cat "$1" 2>/dev/null | tr '\r' '\n' | sed 's/\x1b\[[0-9;]*[A-Za-z]//g' | grep -av '^\s*$' | grep -av 'Fetching\|Loading weights\|it/s\]$'; }
echo "== GPU"; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
echo "== disk: /workspace/pg holds $(du -sh /workspace/pg 2>/dev/null | cut -f1)"
echo "== Part 1 checkpoints collected: $(ls /workspace/pg/atlas/pythia-*.npz 2>/dev/null | wc -l) of 595 (collector $(pgrep -f pg_collect.py >/dev/null && echo running || echo NOT running))"
clean /workspace/pg/logs/collect.log | tail -n 2
echo "   SKIP/FAILED so far: $(clean /workspace/pg/logs/collect.log | grep -ac '^SKIP\|^FAILED')"
echo "== Part 2 runs finished: $(ls /workspace/pg/runs/*/run.json 2>/dev/null | wc -l)  evaluated: $(ls /workspace/pg/runs/*/eval.json 2>/dev/null | wc -l)"
clean /workspace/pg/logs/main.log | tail -n 2
N_B=$(ls /workspace/pg/stageB/pythia-*.npz 2>/dev/null | wc -l)
if [ "$N_B" -gt 0 ] || [ -f /workspace/pg/logs/stageB_collect.log ]; then
  echo "== Stage B checkpoints collected: $N_B of 224 (284 with LR_TIMING) (collector $(pgrep -f 'pg_collect.py --preset' >/dev/null && echo running || echo NOT running))"
  clean /workspace/pg/logs/stageB_collect.log | grep -av 'lens_check' | tail -n 1
  clean /workspace/pg/logs/stageB_collect.log | grep -a 'lens_check' | tail -n 1
  echo "   SKIP/FAILED so far: $(clean /workspace/pg/logs/stageB_collect.log | grep -ac '^SKIP\|^FAILED')"
  echo "== Stage B modes cached: $(ls /workspace/pg/stageB_modes/modes_*.npz 2>/dev/null | wc -l)  (follow-up $(pgrep -f pg_followup.py >/dev/null && echo running || echo NOT running))"
  clean /workspace/pg/logs/stageB_follow.log | tail -n 1
fi
