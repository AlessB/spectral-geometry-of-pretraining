#!/bin/bash
# Stage B (plan v5 + addendum 19 Nov 2026; v6 scorecard additions 21 Nov 2026): measurement run. Inference and activation gradients only, no training.
# Resumable: rerun any step after an interruption; finished checkpoints and cached modes are skipped.
#   bash run_stageB.sh plan      # every repository and checkpoint branch exists, total download size
#   bash run_stageB.sh smoke     # 70M seeds 0-9 at step 143000 on real models, then the follow-up: CHECK must PASS
#                                #   (it re-measures Part 1's R exactly; nothing else is read if it fails)
#   bash run_stageB.sh collect   # all Stage B checkpoints, in the background (224; 284 with LR_TIMING=1)
#   bash run_stageB.sh follow    # modes, tables, M1-M10 scorecard (v6: M8b-d, M8b-CCA, M9, M10), gate
#   bash run_stageB.sh pack      # results to download: /workspace/pg_stageB_results.tgz
# Optional add-on: LR_TIMING=1 bash run_stageB.sh collect   (70M and 160M at 98k, 113k, 128k for M2b)
cd "$(dirname "$0")"
export HF_HUB_ENABLE_HF_TRANSFER=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}   # many visible CPUs oversubscribe BLAS
W=/workspace/pg; D=$W/stageB; C=$W/stageB_modes; R=$W/stageB_res; LOG=$W/logs; mkdir -p $LOG
EXTRA=""; [ "${LR_TIMING:-0}" = "1" ] && EXTRA="--lr-timing"
P1=part1_R_top_band.csv
case "$1" in
  plan)    python pg_collect.py --preset stageB $EXTRA --plan-only --out $D 2>&1 | tee $LOG/stageB_plan.log ;;
  smoke)   python pg_collect.py --preset stageB --sizes 70m --steps 143000 --out $W/stageB_smoke 2>&1 | tee $LOG/stageB_smoke.log
           python pg_followup.py --data $W/stageB_smoke --cache $W/stageB_smoke_modes --out $W/stageB_smoke_res \
               --boot 50 --null-reps 5 --m7-null-steps 143000 --part1 $P1 2>&1 | tee -a $LOG/stageB_smoke.log
           echo "== smoke verdict (CHECK must be PASS; lens_check must be < 0.01 on every line):"
           grep -a "CHECK" $LOG/stageB_smoke.log; grep -a "lens_check" $LOG/stageB_smoke.log | tail -n 3 ;;
  collect) nohup python pg_collect.py --preset stageB $EXTRA --out $D > $LOG/stageB_collect.log 2>&1 &
           echo "collecting in the background; progress: bash status.sh  (log: $LOG/stageB_collect.log)" ;;
  follow)  python pg_followup.py --data $D --cache $C --out $R --part1 $P1 2>&1 | tee $LOG/stageB_follow.log ;;
  pack)    tar czf /workspace/pg_stageB_results.tgz -C $W stageB_res logs && ls -lh /workspace/pg_stageB_results.tgz ;;
  *)       echo "usage: bash run_stageB.sh plan|smoke|collect|follow|pack" ;;
esac
