#!/bin/bash
# Stage B v7 (21 Nov 2026): the registered Stage B run plus the LLM by component, Jacobian modes and the timing "movie".
# Inference and activation gradients only, no training. Resumable: rerun any step; finished files are skipped.
#   bash run_v7.sh plan      # every repository and checkpoint exists; download size of both tiers
#   bash run_v7.sh smoke     # (a) the registered smoke: 70M seeds 0-9 at 143k, CHECK must PASS
#                            # (b) components + Jacobian modes on 70M seeds 0-1 at steps 0, 1000, 143000: prints the time
#                            #     per checkpoint, the adjoint check (< 0.01) and the energy the 16 carriers capture
#   bash run_v7.sh smoke2    # v7.1 (22 Nov): part (b) of the smoke again with the new mode collector, into a fresh folder
#   bash run_v7.sh pilot     # 70M: movie tier (seeds 0-2, all 154 checkpoints) + seed tier (10 seeds, 3 steps), then the
#                            #     timeline; prints the stop-rule numbers. 483 small checkpoints.
#   bash run_v7.sh collect   # everything, in the background: seed tier (224 checkpoints, all Stage B outputs + components
#                            #     + strong modes for 70M only), then the movie tier (160M and 410M, seeds 0-2, 33 steps; 70M is done in the pilot)
#   bash run_v7.sh follow    # registered follow-up (M1-M10 scorecard), then the timeline tables
#   bash run_v7.sh pack      # /workspace/pg_v7_results.tgz
cd "$(dirname "$0")"
export HF_HUB_ENABLE_HF_TRANSFER=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
W=/workspace/pg; D=$W/stageB; MV=$W/movie; C=$W/stageB_modes; R=$W/stageB_res; TL=$W/timeline; LOG=$W/logs; mkdir -p $LOG
P1=part1_R_top_band.csv
case "$1" in
  plan)    python pg_collect.py --preset stageB --plan-only --out $D 2>&1 | tee $LOG/v7_plan.log
           python pg_collect.py --preset movie --plan-only --out $MV 2>&1 | tee -a $LOG/v7_plan.log ;;
  smoke)   bash run_stageB.sh smoke
           python pg_collect.py --preset movie --jac --sizes 70m --seeds seed0 seed1 --steps 0 1000 143000 --out $W/v7_smoke 2>&1 | tee $LOG/v7_smoke.log
           python pg_timeline.py --data $W/v7_smoke --out $W/v7_smoke_tl 2>&1 | tee -a $LOG/v7_smoke.log
           python pg_v7_report.py --tl $W/v7_smoke_tl --check 2>&1 | tee -a $LOG/v7_smoke.log ;;
  smoke2)  python pg_collect.py --preset movie --jac --sizes 70m --seeds seed0 seed1 --steps 0 1000 143000 --out $W/v71_smoke 2>&1 | tee $LOG/v71_smoke.log
           python pg_timeline.py --data $W/v71_smoke --out $W/v71_smoke_tl 2>&1 | tee -a $LOG/v71_smoke.log
           python pg_v7_report.py --tl $W/v71_smoke_tl --check 2>&1 | tee -a $LOG/v71_smoke.log ;;
  pilot)   python pg_collect.py --preset movie --jac --sizes 70m --out $MV 2>&1 | tee $LOG/v7_pilot.log
           python pg_collect.py --preset stageB --parts --jac --sizes 70m --out $D 2>&1 | tee -a $LOG/v7_pilot.log
           python pg_timeline.py --data $D $MV --out $W/pilot_tl 2>&1 | tee -a $LOG/v7_pilot.log
           python pg_v7_report.py --tl $W/pilot_tl --check 2>&1 | tee -a $LOG/v7_pilot.log ;;
  collect) nohup bash -c "python pg_collect.py --preset stageB --parts --jac --out $D && python pg_collect.py --preset movie --jac --out $MV" \
               > $LOG/v7_collect.log 2>&1 &
           echo "collecting in the background; progress: tail -n 3 $LOG/v7_collect.log" ;;
  follow)  python pg_followup.py --data $D --cache $C --out $R --part1 $P1 2>&1 | tee $LOG/stageB_follow.log
           python pg_timeline.py --data $D $MV --out $TL 2>&1 | tee $LOG/v7_timeline.log
           python pg_v7_report.py --tl $TL --check 2>&1 | tee -a $LOG/v7_timeline.log
           python pg_v7_score.py --data $D $MV --tl $TL --out $TL/score 2>&1 | tee $LOG/v7_score.log
           python pg_v7_score.py --m8e --data $D --out $R 2>&1 | tee $LOG/v7_m8e.log ;;
  pack)    tar czf /workspace/pg_v7_results.tgz -C $W stageB_res timeline logs $(cd $W && ls -d pilot_tl v7_smoke_tl v71_smoke_tl 2>/dev/null) && ls -lh /workspace/pg_v7_results.tgz
           echo "optional raw files for re-analysis (large): tar czf /workspace/pg_v7_raw.tgz -C $W movie \$(cd $W && ls stageB/*.parts.npz stageB/*.jac.npz)" ;;
  *)       echo "usage: bash run_v7.sh plan|smoke|smoke2|pilot|collect|follow|pack" ;;
esac
