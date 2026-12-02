#!/bin/bash
# v9 items 1 and 2 (27 Nov 2026): cross-seed map of 70M and the 160M decoupled runs.
# Plan and predictions: predictions/seeds-across-training.md (rows X1-X5, R1-R4).
#   bash run_v9.sh space | check | plan | collect | progress | follow | pack
# New checkpoint files go to the container disk (/root), not the volume. Only the small results are packed.
set -e
W=/workspace/pg
XSEED=/root/xseed
DEC=/root/dec160
RESULTS=/root/xseed_res
SCRATCH=/root/scratch
LOG=$W/logs
mkdir -p $LOG
mkdir -p $SCRATCH
[ -x .venv/bin/python ] && PATH="$PWD/.venv/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_ENABLE_HF_TRANSFER=1
case "$1" in
  space)    df -h /workspace /root | cat ;;
  check)    python pg_xseed_selftest.py 2>/dev/null | tail -1
            python pg_collect.py --preset xseed --offline-test --out /tmp/xseed_test --scratch /tmp/xseed_scratch > /tmp/xseed_test.log 2>&1
            python pg_collect.py --preset decoupled --offline-test --out /tmp/dec_test --scratch /tmp/dec_scratch > /tmp/dec_test.log 2>&1
            echo "offline files: $(ls /tmp/xseed_test /tmp/dec_test | grep -c parts.npz) (expect 12)" ;;
  plan)     python pg_collect.py --preset xseed --plan-only --out $XSEED | tail -3
            python pg_collect.py --preset decoupled --plan-only --out $DEC | tail -8 ;;
  collect)  nohup bash -c "python pg_collect.py --preset xseed --out $XSEED --scratch $SCRATCH > $LOG/v9_xseed.log 2>&1; python pg_collect.py --preset decoupled --out $DEC --scratch $SCRATCH > $LOG/v9_dec.log 2>&1" > /dev/null 2>&1 &
            echo "collecting in the background; check with: bash run_v9.sh progress" ;;
  progress) echo "70M:  $(grep -a '^\[[0-9]' $LOG/v9_xseed.log 2>/dev/null | tail -1)"
            echo "160M: $(grep -a '^\[[0-9]' $LOG/v9_dec.log 2>/dev/null | tail -1)"
            echo "failed or skipped: $(cat $LOG/v9_xseed.log $LOG/v9_dec.log 2>/dev/null | grep -ac 'FAILED\|SKIP')" ;;
  follow)   python pg_xseed.py --folders $W/movie $W/late $XSEED $DEC --out $RESULTS 2>&1 | grep -v "Warning\|warnings.warn" | tee $LOG/v9_follow.log ;;
  pack)     tar czf /workspace/pg_v9_results.tgz -C /root xseed_res -C $W logs/v9_xseed.log logs/v9_dec.log logs/v9_follow.log
            ls -lh /workspace/pg_v9_results.tgz ;;
  *)        echo "usage: bash run_v9.sh space|check|plan|collect|progress|follow|pack" ;;
esac
