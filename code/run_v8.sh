#!/bin/bash
# v8 step A: late checkpoints every 1,000 steps (plan: predictions/late-events.md)
#   bash run_v8.sh plan | smoke | collect | follow | pack
set -e
W=/workspace/pg; LT=$W/late; LO=$W/late_res; MV=$W/movie; SM=$W/late_smoke; LOG=$W/logs
mkdir -p $LOG
[ -x .venv/bin/python ] && PATH="$PWD/.venv/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
case "$1" in
  plan)    python pg_late_selftest.py | tail -1
           python pg_collect.py --preset late --plan-only --out $LT | tail -4 ;;
  smoke)   python pg_collect.py --preset late --sizes 70m --seeds seed3 --steps 30000 31000 --out $SM
           python pg_collect.py --preset late --sizes 410m --seeds seed3 --steps 62000 63000 --out $SM
           python pg_late.py --late $SM --out ${SM}_res --no-traj | tail -12
           python - <<PY
import pandas as pd
t = pd.read_csv("${SM}_res/late_tokens.csv"); s = pd.read_csv("${SM}_res/late_scalars.csv")
print(s[["size", "label", "step", "loss", "state", "O_final"]].round(3).to_string(index=False))
g = t[(t["size"] == "410m") & (t.step == 63000) & t.layer.isin([4, 8, 12, 16, 20])]
print(g[["layer", "pr", "pc1_share", "top1_token_share", "top20_token_share", "norm_max_over_median", "share_pos0", "top_pos", "top_ids"]].round(3).to_string(index=False))
print("SMOKE OK")
PY
           ;;
  collect) nohup python pg_collect.py --preset late --out $LT > $LOG/v8_collect.log 2>&1 &
           echo "collecting in the background; progress: grep -a '^\[[0-9]' $LOG/v8_collect.log | tail -1" ;;
  follow)  python pg_late.py --late $LT --ctx $MV --out $LO 2>&1 | tee $LOG/v8_late.log ;;
  pack)    tar czf /workspace/pg_v8_results.tgz -C $W late_res $(cd $W && ls -d late_smoke_res logs/v8_* 2>/dev/null) && ls -lh /workspace/pg_v8_results.tgz ;;
  *)       echo "usage: bash run_v8.sh plan|smoke|collect|follow|pack" ;;
esac
