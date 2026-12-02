#!/bin/bash
# v8 step B: dense re-run of the first 1,200 steps of Pythia-70M (predictions: predictions/dense-early-rerun.md)
#   bash run_v8b.sh check | ref | data | smoke | train | status | score | pack
set -e
W=/workspace/pg; Z=$W/zoom; LOG=$W/logs; DD=/root/zoom_data
mkdir -p $LOG $Z
[ -x .venv/bin/python ] && PATH="$PWD/.venv/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
case "$1" in
  check)  python pg_zoom_selftest.py | tail -1
          echo "volume used: $(du -sh /workspace 2>/dev/null | tail -1 | cut -f1) of 100G (this run adds about 8G)"
          df -h /root | tail -1 | awk '{print "container disk free: " $4 " (the training data needs 5.1G)"}'
          nvidia-smi --query-gpu=name,memory.total --format=csv,noheader ;;
  ref)    python pg_zoom.py ref --out $Z 2>&1 | grep -a "ref step\|different released\|not available\|REF OK\|Error" ;;
  data)   python pg_zoom.py data --out $Z --data-dir $DD 2>&1 | tail -6 ;;
  smoke)  python pg_zoom.py train --steps 4 --out ${Z}_smoke --data-dir $DD 2>&1 | grep -a "^\[\|DONE\|Error\|error" ;;
  train)  nohup python pg_zoom.py train --out $Z --data-dir $DD > $LOG/v8b_train.log 2>&1 &
          echo "training in the background; progress: bash run_v8b.sh status" ;;
  status) pgrep -f "pg_zoom.py train" >/dev/null && echo RUNNING || echo STOPPED
          grep -a "^\[\|GATE\|resumed\|DONE\|Error" $LOG/v8b_train.log | tail -4 ;;
  score)  python pg_zoom_score.py --out $Z 2>&1 | tee $LOG/v8b_score.log | tail -14 ;;
  pack)   cd $W && tar czf /workspace/pg_v8b_results.tgz zoom/res zoom/train_log.csv zoom/gates.json zoom/ref_levels.json \
             zoom/run/*.perm.npz zoom/ref/*.perm.npz logs/v8b_* 2>/dev/null; ls -lh /workspace/pg_v8b_results.tgz ;;
  *)      echo "usage: bash run_v8b.sh check|ref|data|smoke|train|status|score|pack" ;;
esac
