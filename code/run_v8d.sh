#!/bin/bash
# v8 step D (27 Nov 2026): Jacobian modes of 70M seeds 3-9, steps 30,000-130,000 every 2,000 (357 checkpoints).
# Prediction file: predictions/mode-collapse-timing.md
#   bash run_v8d.sh space | check | smoke | collect | progress | score | pack
# Checkpoints are downloaded to the container disk (/root/scratch), not the volume: the volume keeps only the
# small .jac.npz results (about 0.2 MB each, under 0.1 GB in all).
set -e
W=/workspace/pg
MODES=$W/modes
RESULTS=$W/modes_res
SMOKE=$W/modes_smoke
LOG=$W/logs
SCRATCH=/root/scratch
mkdir -p $LOG
mkdir -p $SCRATCH
[ -x .venv/bin/python ] && PATH="$PWD/.venv/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
case "$1" in
  space)    df -h /workspace /root | cat ;;
  check)    python pg_modes_score_selftest.py | tail -1
            python pg_collect.py --preset modes --offline-test --out /tmp/modes_test --scratch /tmp/modes_scratch > /tmp/modes_test.log 2>&1
            ls /tmp/modes_test | grep -c jac.npz
            python pg_collect.py --preset modes --plan-only --out $MODES | tail -3 ;;
  smoke)    python pg_collect.py --preset modes --seeds seed3 --steps 30000 32000 --out $SMOKE --scratch $SCRATCH
            python pg_modes_score.py --modes $SMOKE --out ${SMOKE}_res | head -2 ;;
  collect)  nohup python pg_collect.py --preset modes --out $MODES --scratch $SCRATCH > $LOG/v8d_collect.log 2>&1 &
            echo "collecting in the background; check with: bash run_v8d.sh progress" ;;
  progress) grep -a '^\[[0-9]' $LOG/v8d_collect.log | tail -1
            grep -ac "FAILED\|SKIP" $LOG/v8d_collect.log || true ;;
  score)    python pg_modes_score.py --modes $MODES --out $RESULTS 2>&1 | tee $LOG/v8d_score.log ;;
  pack)     tar czf /workspace/pg_v8d_results.tgz -C $W modes_res modes logs/v8d_collect.log logs/v8d_score.log
            ls -lh /workspace/pg_v8d_results.tgz ;;
  *)        echo "usage: bash run_v8d.sh space|check|smoke|collect|progress|score|pack" ;;
esac
