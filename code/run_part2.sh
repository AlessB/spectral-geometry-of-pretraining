#!/bin/bash
# Part 2: the distillation factorial. Resumable: finished runs are skipped.
#   bash run_part2.sh data      # training shard, probes, evaluation sets (about 30 min, mostly the 29 GB shard)
#   bash run_part2.sh targets   # teacher features, PHATE / diffusion-map targets, band energy (about 15 min)
#   bash run_part2.sh pilot     # throughput check + lambda pilot at 10% budget, seed 0
#   bash run_part2.sh main      # all conditions x seeds 0,1,2 with the picked lambdas
#   bash run_part2.sh band 9-17 33-65   # only if gate G1 passed: the band arm (surplus band, then free band)
#   bash run_part2.sh finetune  # Bhattarai et al.'s regime: pre-trained 70M students, 10% budget, CE vs +KD vs +KD+Procrustes vs +Gram
#   bash run_part2.sh eval      # evaluate every finished run, reference models, summary and decisions
cd "$(dirname "$0")"
export HF_HUB_ENABLE_HF_TRANSFER=1
D=/workspace/pg/data; T=/workspace/pg/targets; R=/workspace/pg/runs; P=/workspace/pg/pilot; LOG=/workspace/pg/logs
mkdir -p $LOG $R $P
TOK=${TOKENS:-3e8}
case "$1" in
  data)    python pg_prepare_data.py --out $D --pileval probe_tokens_pile-val_1024x256.npy 2>&1 | tee $LOG/data.log ;;
  targets) python pg_targets.py --data $D --out $T 2>&1 | tee $LOG/targets.log ;;
  pilot)
    PT=$(python -c "print(float('$TOK')/10)")
    python pg_distill.py --condition task --seed 0 --tokens $PT --data $D --targets $T --out $P 2>&1 | tee $LOG/pilot_task.log
    for c in gram_tok_joint phate_tok_joint online_gram online_procrustes_kd; do
      for lam in 0.3 1 3 10; do
        python pg_distill.py --condition $c --seed 0 --align-weight $lam --tokens $PT --data $D --targets $T --out $P 2>&1 | tail -n 3 >> $LOG/pilot.log
      done
    done
    python pg_pick_lambda.py --runs $P 2>&1 | tee -a $LOG/pilot.log ;;
  main)
    lam() { python -c "import json,sys; d=json.load(open('$P/lambda.json')); print(d.get(sys.argv[1], 1.0))" $1; }
    LG=$(lam gram_tok_joint); LP=$(lam phate_tok_joint); LO=$(lam online_gram); LB=$(lam online_procrustes_kd)
    for s in 0 1 2; do
      for c in task task_other kd; do
        python pg_distill.py --condition $c --seed $s --tokens $TOK --data $D --targets $T --out $R >> $LOG/main.log 2>&1
      done
      for c in phate_mean_staged phate_mean_joint phate_tok_joint diffmap_tok_joint; do
        python pg_distill.py --condition $c --seed $s --align-weight $LP --tokens $TOK --data $D --targets $T --out $R >> $LOG/main.log 2>&1
      done
      for c in gram_tok_joint gram_tok_input gram_tok_random gram_tok_seed1 gram_tok_self70m; do
        python pg_distill.py --condition $c --seed $s --align-weight $LG --tokens $TOK --data $D --targets $T --out $R >> $LOG/main.log 2>&1
      done
      python pg_distill.py --condition online_gram --seed $s --align-weight $LO --tokens $TOK --data $D --targets $T --out $R >> $LOG/main.log 2>&1
      python pg_distill.py --condition online_procrustes_kd --seed $s --align-weight $LB --tokens $TOK --data $D --targets $T --out $R >> $LOG/main.log 2>&1
    done
    echo "main runs finished" >> $LOG/main.log ;;
  band)
    shift
    python pg_targets.py --data $D --out $T --bands "$@" 2>&1 | tail -n 3
    LG=$(python -c "import json; print(json.load(open('$P/lambda.json')).get('gram_tok_joint', 1.0))")
    for s in 0 1 2; do for b in "$@"; do
      python pg_distill.py --condition band_${b/-/_} --seed $s --align-weight $LG --tokens $TOK --data $D --targets $T --out $R >> $LOG/band.log 2>&1
    done; done ;;
  finetune)
    FT=$(python -c "print(float('$TOK')/10)")
    for s in 1 2 5; do
      for c in task kd online_procrustes_kd online_gram; do
        python pg_distill.py --condition $c --seed $s --init-from EleutherAI/pythia-70m-seed$s@step143000 --lr 1e-4 --warmup 50 \
               --tokens $FT --data $D --targets $T --out $R >> $LOG/finetune.log 2>&1
      done
    done
    echo "fine-tune runs finished" >> $LOG/finetune.log ;;
  eval)
    python pg_eval.py --all --runs $R --data $D 2>&1 | tee $LOG/eval.log
    python pg_eval.py --hf EleutherAI/pythia-410m --name teacher410m --runs $R --data $D 2>&1 | tee -a $LOG/eval.log
    python pg_eval.py --hf EleutherAI/pythia-70m --name pythia70m_full --runs $R --data $D 2>&1 | tee -a $LOG/eval.log
    python pg_summarize.py --runs $R --targets $T 2>&1 | tee $LOG/summary.log ;;
  *) echo "usage: bash run_part2.sh data|targets|pilot|main|finetune|band B0-B1 ...|eval" ;;
esac
