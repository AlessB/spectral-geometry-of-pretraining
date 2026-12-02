#!/bin/bash
# Part 1: collect hidden states for the atlas, then analyse. Resumable: rerun after any interruption.
#   bash run_part1.sh smoke      # 70M seeds 0-1, three checkpoints (about 10 minutes): does the pipeline run on real models?
#   bash run_part1.sh stage0     # FEASIBILITY: 11 runs x 4 checkpoints (about 25 GB of downloads), atlas, scorecard F1-F7
#   bash run_part1.sh plan       # check every repository and checkpoint branch exists, total download size
#   bash run_part1.sh collect    # the full collection (about 600 checkpoints, a few hours; downloads dominate)
#   bash run_part1.sh analyse    # atlas tables, figures, gate G1 (plus the two robustness settings)
cd "$(dirname "$0")"
export HF_HUB_ENABLE_HF_TRANSFER=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}   # 48 visible CPUs oversubscribe BLAS: 26x slower QR
ATLAS=/workspace/pg/atlas; RES=/workspace/pg/atlas_results; LOG=/workspace/pg/logs; mkdir -p $LOG
case "$1" in
  smoke)   python pg_collect.py --sizes 70m --seeds seed0 seed1 --steps 0 1000 143000 --out /workspace/pg/smoke 2>&1 | tee $LOG/smoke.log
           python pg_atlas.py --data /workspace/pg/smoke --out /workspace/pg/smoke_res 2>&1 | tee -a $LOG/smoke.log ;;
  stage0)  S0=/workspace/pg/stage0; S0R=/workspace/pg/stage0_res
           python pg_collect.py --stage0 --sizes 70m 160m 410m --out $S0 2>&1 | tee $LOG/stage0.log
           python pg_atlas.py --data $S0 --out $S0R 2>&1 | tee $LOG/stage0_atlas.log
           python pg_atlas.py --data $S0 --out $S0R --views tok --bw 0.5 --skip-rdm --no-stability > $LOG/stage0_bw05.log 2>&1
           python pg_atlas.py --data $S0 --out $S0R --views tok --bw 2 --skip-rdm --no-stability > $LOG/stage0_bw2.log 2>&1
           python pg_report.py --res $S0R || true
           python pg_feasibility.py --res $S0R --targets /workspace/pg/targets --log $LOG/stage0.log 2>&1 | tee $LOG/feasibility.log ;;
  score)   python pg_feasibility.py --res /workspace/pg/stage0_res --targets /workspace/pg/targets --log $LOG/stage0.log 2>&1 | tee $LOG/feasibility.log ;;
  plan)    python pg_collect.py --plan-only --sizes 70m 160m 410m --out $ATLAS 2>&1 | tee $LOG/plan.log ;;
  collect) nohup python pg_collect.py --sizes 70m 160m 410m --out $ATLAS > $LOG/collect.log 2>&1 &
           echo "collecting in the background; follow with: tail -f $LOG/collect.log" ;;
  analyse) python pg_atlas.py --data $ATLAS --out $RES 2>&1 | tee $LOG/atlas.log
           python pg_report.py --res $RES
           python pg_atlas.py --data $ATLAS --out $RES --views tok mean --bw 0.5 --skip-rdm --no-stability > $LOG/atlas_bw05.log 2>&1
           python pg_atlas.py --data $ATLAS --out $RES --views tok mean --bw 2 --skip-rdm --no-stability > $LOG/atlas_bw2.log 2>&1
           python pg_atlas.py --data $ATLAS --out $RES --views tok mean --prep zscore --skip-rdm --no-stability > $LOG/atlas_zscore.log 2>&1
           echo "done: tables and figures in $RES" ;;
  *) echo "usage: bash run_part1.sh smoke|stage0|score|plan|collect|analyse" ;;
esac
