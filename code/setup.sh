#!/bin/bash
# Pod setup. Run once per pod:  bash setup.sh
set -e
cd "$(dirname "$0")"
pip install -q "transformers>=4.46" accelerate datasets safetensors huggingface_hub hf_transfer phate scikit-learn scipy pandas matplotlib
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p /workspace/pg /workspace/scratch
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
echo "offline pipeline test (no downloads):"
python pg_collect.py --offline-test --sizes 70m 410m --out /tmp/pg_test --scratch /tmp/pg_scratch > /tmp/pg_selftest.log 2>&1
python pg_atlas.py --data /tmp/pg_test --out /tmp/pg_test_res >> /tmp/pg_selftest.log 2>&1
python pg_prepare_data.py --offline-test --out /tmp/pg_data >> /tmp/pg_selftest.log 2>&1
python pg_targets.py --data /tmp/pg_data --out /tmp/pg_targets --offline-test >> /tmp/pg_selftest.log 2>&1
python pg_distill.py --condition gram_tok_joint --data /tmp/pg_data --targets /tmp/pg_targets --out /tmp/pg_runs --offline-test >> /tmp/pg_selftest.log 2>&1
python pg_distill.py --condition task --data /tmp/pg_data --targets /tmp/pg_targets --out /tmp/pg_runs --offline-test >> /tmp/pg_selftest.log 2>&1
python pg_distill.py --condition phate_mean_staged --data /tmp/pg_data --targets /tmp/pg_targets --out /tmp/pg_runs --offline-test >> /tmp/pg_selftest.log 2>&1
python pg_distill.py --condition online_procrustes_kd --init-from EleutherAI/pythia-70m-seed1@step143000 --data /tmp/pg_data --targets /tmp/pg_targets --out /tmp/pg_runs --offline-test >> /tmp/pg_selftest.log 2>&1
python pg_distill.py --condition task --init-from EleutherAI/pythia-70m-seed1@step143000 --data /tmp/pg_data --targets /tmp/pg_targets --out /tmp/pg_runs --offline-test >> /tmp/pg_selftest.log 2>&1
python pg_eval.py --all --runs /tmp/pg_runs --data /tmp/pg_data --offline-test >> /tmp/pg_selftest.log 2>&1
python pg_summarize.py --runs /tmp/pg_runs --targets /tmp/pg_targets >> /tmp/pg_selftest.log 2>&1
python pg_feasibility.py --res /tmp/pg_test_res --targets /tmp/pg_targets >> /tmp/pg_selftest.log 2>&1
echo "Stage B checks (collector additions, follow-up with planted answers, offline Stage B pipeline):"
python pg_stageB_selftest.py >> /tmp/pg_selftest.log 2>&1
python pg_followup.py --selftest >> /tmp/pg_selftest.log 2>&1
python pg_collect.py --preset stageB --offline-test --out /tmp/pgb_test --scratch /tmp/pgb_scratch >> /tmp/pg_selftest.log 2>&1
python pg_followup.py --data /tmp/pgb_test --cache /tmp/pgb_cache --out /tmp/pgb_res --boot 20 --null-reps 5 --knn-seeds 1 >> /tmp/pg_selftest.log 2>&1
python pg_v7_selftest.py >> /tmp/pg_selftest.log 2>&1
grep -q "V7 SELF-TEST PASSED" /tmp/pg_selftest.log || { echo "V7 SELF-TEST FAILED (see /tmp/pg_selftest.log)"; tail -30 /tmp/pg_selftest.log; exit 1; }
python pg_collect.py --preset movie --jac --offline-test --out /tmp/pgv7_movie --scratch /tmp/pgb_scratch >> /tmp/pg_selftest.log 2>&1
python pg_collect.py --preset stageB --parts --jac --offline-test --out /tmp/pgb_test --scratch /tmp/pgb_scratch >> /tmp/pg_selftest.log 2>&1
python pg_timeline.py --data /tmp/pgb_test /tmp/pgv7_movie --out /tmp/pgv7_tl >> /tmp/pg_selftest.log 2>&1
python pg_v7_report.py --tl /tmp/pgv7_tl --check >> /tmp/pg_selftest.log 2>&1
echo "SELF-TEST PASSED (log: /tmp/pg_selftest.log)"
