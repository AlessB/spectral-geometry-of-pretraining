#!/bin/bash
# v9 item 3 (27 Nov 2026): spawning copies of a Pythia-70M replica.
# Predictions: predictions/spawning.md
#
#   bash run_v9c.sh setup | space | check | data | pool | pool-all | all | extras | runs NAME... | progress | score | pack
#
# pool / pool-all (added 28 Nov 2026, when no pod with 7 GPUs was available): one worker per GPU on this pod. Each worker
#   takes the next run that is ready (the parent first; a copy only once the parent has saved its state), runs it to
#   the end, then takes the next. 'pool' = the 7 core runs, 'pool-all' = the 7 core runs and the 3 optional ones.
#   Works on any number of GPUs (1 GPU: one run after another). Several pods on one shared volume can each run 'pool'.
#   AUTOSTOP=1 in front (AUTOSTOP=1 bash run_v9c.sh pool-all): when every worker on this pod has finished, score and
#   pack if all runs say DONE, then STOP this pod (not terminate: the volume and its results stay). Saves paying for an
#   idle pod after a multi-day run.
#
# The 7 core runs are named: parent 0 64 256 512 1000 control
#   (0..1000 = the child spawned at that step with a new data order; control = child at 64, same order)
# The 3 optional runs (amendment of 27 Nov 2026): control1000 0b 512b
#   (control1000 = child at 1000, same order; 0b and 512b = a second, independent reshuffle of children 0 and 512)
#   'extras' = runs control1000 0b 512b
# 'runs' starts the named runs on this pod's GPUs, one per GPU, in the order given:
#   one 7-GPU pod:   bash run_v9c.sh all                      (same as: runs parent 0 64 256 512 1000 control)
#   one-GPU pods:    bash run_v9c.sh runs parent              (next pod: runs 0, and so on)
#   any mix:         bash run_v9c.sh runs parent 0 64 256     (a 4-GPU pod), then runs 512 1000 control elsewhere
# All pods share the volume and each run writes only its own folder. A child waits by itself until the
# parent has saved the state it needs. Every pod needs its own copy of the data (bash run_v9c.sh data),
# because the data lives on the pod's own disk (/root/zoom_data), not on the shared volume.
# A run can be started by one pod only: the first pod to start it leaves a claim file. To restart a run
# on a new pod after the old pod was stopped, put FORCE=1 in front: FORCE=1 bash run_v9c.sh runs 64
#
# Storage (28 Nov 2026): the working files live on the pod's container disk (local, fast, erased when the pod stops),
# because a RunPod global volume has no atomic rename, which the state saves rely on. The global volume at /workspace
# only STORES: the code zip, the packed results, and a full backup (bash run_v9c.sh backup) made before any stop.
#   bash run_v9c.sh backup    copy the whole working folder (states, final weights, measurements, logs) to /workspace
#   bash run_v9c.sh restore   on a new pod: copy it back, then 'release' and 'pool-all' again to finish
#   bash run_v9c.sh release   free the runs that have no DONE line, so a pool takes them again (they resume)
set -e
# all caches on the container disk: this template points them at /workspace, and a global volume has no file locks
export XDG_CACHE_HOME=/root/.cache HF_HOME=/root/.cache/huggingface PIP_CACHE_DIR=/root/.cache/pip TORCH_HOME=/root/.cache/torch
W=${PG_WORK:-/root/pgwork}
KEEP=${PG_KEEP:-/workspace}
S=$W/spawn
LOG=$W/logs
DATA_FILE=/root/zoom_data/pile_first_rows.bin
DATA_BYTES=8392704000          # 2000 steps x 1024 sequences x 2049 tokens x 2 bytes
POD_NAME="${RUNPOD_POD_ID:-$(hostname)}"
mkdir -p $LOG $S
[ -x .venv/bin/python ] && PATH="$PWD/.venv/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_ENABLE_HF_TRANSFER=1

options_of() {
  # spawn options of a run name
  case "$1" in
    parent)      echo "" ;;
    control)     echo "--spawn 64 --same-order" ;;
    control1000) echo "--spawn 1000 --same-order" ;;
    0b)          echo "--spawn 0 --order-seed 1" ;;
    512b)        echo "--spawn 512 --order-seed 1" ;;
    *)           echo "--spawn $1" ;;
  esac
}

log_of() {
  case "$1" in
    parent)      echo "$LOG/spawn_parent.log" ;;
    control)     echo "$LOG/spawn_control_64.log" ;;
    control1000) echo "$LOG/spawn_control_1000.log" ;;
    *)           echo "$LOG/spawn_child_$1.log" ;;
  esac
}

needed_state_of() {
  # the parent's state file a run starts from (empty for the parent)
  case "$1" in
    parent)          echo "" ;;
    0|0b)            echo "$S/states/state_000000.pt" ;;
    64|control)      echo "$S/states/state_000064.pt" ;;
    256)             echo "$S/states/state_000256.pt" ;;
    512|512b)        echo "$S/states/state_000512.pt" ;;
    1000|control1000) echo "$S/states/state_001000.pt" ;;
  esac
}

command_of() {
  # $1 = run name, $2 = GPU
  if [ "$1" = "parent" ]; then
    echo "CUDA_VISIBLE_DEVICES=$2 python pg_spawn.py parent --out $S"
  else
    echo "CUDA_VISIBLE_DEVICES=$2 python pg_spawn.py child --out $S $(options_of $1)"
  fi
}

claim_owner() {
  cat "$S/claims/$1/pod" 2>/dev/null
}

start_one_run() {
  # $1 = run name, $2 = GPU index on this pod
  local name=$1
  local gpu=$2
  mkdir -p $S/claims
  if [ -d "$S/claims/$name" ] && [ "$(claim_owner $name)" != "$POD_NAME" ] && [ "$FORCE" != "1" ]; then
    echo "run '$name' was already started by pod $(claim_owner $name); not starting it twice."
    echo "  if that pod is stopped and you want to restart '$name' here: FORCE=1 bash run_v9c.sh runs $name"
    return 1
  fi
  local pattern="pg_spawn.py child --out $S $(options_of $name)\$"
  if [ "$name" = "parent" ]; then pattern="pg_spawn.py parent"; fi
  if pgrep -f "$pattern" > /dev/null; then
    echo "run '$name' is already running on this pod; not starting it twice."
    return 1
  fi
  mkdir -p "$S/claims/$name"
  echo "$POD_NAME" > "$S/claims/$name/pod"
  nohup bash -c "$(command_of $name $gpu)" > "$(log_of $name)" 2>&1 &
  echo "started '$name' on GPU $gpu"
}

worker() {
  # $1 = GPU, then the run names in the order to take them (longest first)
  local gpu=$1
  shift
  mkdir -p $S/claims
  while true; do
    local left=0
    local taken=""
    for name in "$@"; do
      if [ -d "$S/claims/$name" ]; then continue; fi
      left=1
      local needed
      needed=$(needed_state_of $name)
      if [ -n "$needed" ] && [ ! -f "$needed" ]; then continue; fi
      if mkdir "$S/claims/$name" 2>/dev/null; then
        echo "$POD_NAME" > "$S/claims/$name/pod"
        taken=$name
        break
      fi
    done
    if [ "$left" = "0" ]; then
      echo "$(date '+%F %T') GPU $gpu: every run is taken; this worker stops"
      return 0
    fi
    if [ -z "$taken" ]; then
      sleep ${POOL_POLL:-60}
      continue
    fi
    echo "$(date '+%F %T') GPU $gpu: starts '$taken'"
    bash -c "$(command_of $taken $gpu)" >> "$(log_of $taken)" 2>&1 || echo "$(date '+%F %T') GPU $gpu: '$taken' stopped with an error (see $(log_of $taken))"
    echo "$(date '+%F %T') GPU $gpu: finished '$taken'"
  done
}

start_pool() {
  # arguments = run names, longest first
  if pgrep -f "run_v9c.sh worker" > /dev/null; then
    echo "a pool is already running on this pod; not starting a second one (check with: bash run_v9c.sh progress)"; exit 1
  fi
  check_data
  local gpus
  gpus=$(nvidia-smi -L | wc -l)
  local gpu=0
  while [ "$gpu" -lt "$gpus" ]; do
    nohup bash run_v9c.sh worker $gpu "$@" > $LOG/pool_${POD_NAME}_gpu$gpu.log 2>&1 &
    gpu=$((gpu+1))
  done
  echo "pool started: $gpus workers (one per GPU) for the runs: $*"
  if [ "$AUTOSTOP" = "1" ]; then
    if command -v runpodctl > /dev/null && [ -n "$RUNPOD_POD_ID" ]; then
      nohup bash run_v9c.sh autostop "$@" > $LOG/autostop_${POD_NAME}.log 2>&1 &
      echo "auto-stop is on: when its runs are finished this pod backs up to $KEEP, then stops itself"
    else
      echo "WARNING: auto-stop asked for, but runpodctl or RUNPOD_POD_ID is missing: stop the pod yourself at the end"
    fi
  fi
  echo "check with: bash run_v9c.sh progress"
}

stop_this_pod() {
  if [ -z "$RUNPOD_POD_ID" ]; then echo "no RUNPOD_POD_ID: not on a RunPod pod, nothing to stop"; return 1; fi
  runpodctl pod stop "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"
}

autostop() {
  # arguments = the run names of the pool
  sleep ${AUTOSTOP_DELAY:-30}
  while pgrep -f "run_v9c.sh worker" > /dev/null; do sleep ${POOL_POLL:-60}; done
  echo "$(date '+%F %T') every worker on this pod has finished"
  local all_done=1
  for name in "$@"; do
    if ! grep -aq "^DONE" "$(log_of $name)" 2>/dev/null; then
      echo "  run '$name' has no DONE line (stopped with an error, or still running elsewhere)"
      all_done=0
    fi
  done
  if [ "$all_done" = "1" ]; then
    echo "$(date '+%F %T') all runs DONE: scoring and packing"
    bash run_v9c.sh score > /dev/null 2>&1 || echo "  score stopped with an error (see $LOG/spawn_score.log)"
    bash run_v9c.sh pack 2>&1 | tail -1
  fi
  echo "$(date '+%F %T') backing up the working folder to $KEEP"
  if ! bash run_v9c.sh backup; then
    echo "$(date '+%F %T') BACKUP FAILED: NOT stopping the pod (stopping would erase the container disk). Stop it yourself after saving the files."
    return 1
  fi
  echo "$(date '+%F %T') stopping this pod"
  stop_this_pod
}

check_data() {
  local have=0
  if [ -f "$DATA_FILE" ]; then have=$(stat -c %s "$DATA_FILE"); fi
  if [ "$have" != "$DATA_BYTES" ]; then
    echo "this pod's data is missing or incomplete ($have of $DATA_BYTES bytes): run 'bash run_v9c.sh data' first"; exit 1
  fi
}

start_runs() {
  # arguments = run names
  local valid=" parent 0 64 256 512 1000 control control1000 0b 512b "
  for name in "$@"; do
    case "$valid" in
      *" $name "*) ;;
      *) echo "unknown run '$name'; the runs are: parent 0 64 256 512 1000 control control1000 0b 512b"; exit 1 ;;
    esac
  done
  if [ "$#" -eq 0 ]; then echo "name at least one run: parent 0 64 256 512 1000 control control1000 0b 512b"; exit 1; fi
  check_data
  local gpus
  gpus=$(nvidia-smi -L | wc -l)
  if [ "$gpus" -lt "$#" ]; then echo "this pod has $gpus GPUs but you named $# runs (one run per GPU)"; exit 1; fi
  local gpu=0
  for name in "$@"; do
    start_one_run "$name" "$gpu" || true
    gpu=$((gpu+1))
  done
  echo "check with: bash run_v9c.sh progress"
}

case "$1" in
  setup)    pip install -q "transformers>=4.46" accelerate safetensors huggingface_hub hf_transfer scipy pandas requests
            nvidia-smi --query-gpu=name,memory.total --format=csv,noheader ;;
  space)    mkdir -p $W; df -h $W | cat; echo "need about 35 GB free here (training data 8.4 GB, working files about 15 GB, room to pack)"
            echo "storage for keeping ($KEEP):"; df -h $KEEP 2>/dev/null | tail -1 || echo "  $KEEP is missing: attach the global volume at /workspace" ;;
  check)    python pg_spawn_selftest.py 2>/dev/null | tail -1 ;;
  data)     python pg_spawn.py data --out $S 2>&1 | tail -4
            ls -l $DATA_FILE ;;
  pool)     start_pool parent 0 64 control 256 512 1000 ;;
  pool-all) start_pool parent 0 0b 64 control 256 512 512b 1000 control1000 ;;
  worker)   shift; worker "$@" ;;
  autostop) shift; autostop "$@" ;;
  all)      start_runs parent 0 64 256 512 1000 control ;;
  extras)   start_runs control1000 0b 512b ;;
  runs)     shift; start_runs "$@" ;;
  progress) python pg_spawn.py status --out $S
            for f in $LOG/spawn_*.log; do [ -f "$f" ] && echo "$(basename $f): $(grep -a '^\[\|waiting\|DONE\|Error\|error' $f | tail -1 | cut -c1-110)"; done
            echo "taken:"; for c in $S/claims/*; do [ -d "$c" ] && echo "  $(basename $c) on pod $(cat $c/pod 2>/dev/null)"; done
            for f in $LOG/pool_*.log $LOG/autostop_*.log; do [ -f "$f" ] && echo "$(basename $f): $(tail -1 $f)"; done ;;
  score)    python pg_spawn_score.py --spawn-dir $S --reference spawn_seed_reference_70m.csv --out $W/spawn_res 2>&1 | tee $LOG/spawn_score.log
            python pg_spawn_lmc.py --spawn-dir $S --out $W/spawn_res 2>&1 | grep -v Warning | tee $LOG/spawn_lmc.log ;;
  pack)     tar czf $KEEP/pg_v9c_results.tgz -C $W spawn_res logs/spawn_parent.log logs/spawn_score.log logs/spawn_lmc.log $(cd $W && ls logs/spawn_child_*.log logs/spawn_control_*.log) \
              $(cd $W && ls spawn/log_*.csv)
            ls -lh $KEEP/pg_v9c_results.tgz ;;
  backup)   tar cf $KEEP/pg_v9c_backup.tar -C $W .
            ls -lh $KEEP/pg_v9c_backup.tar ;;
  restore)  mkdir -p $W && tar xf $KEEP/pg_v9c_backup.tar -C $W && echo "restored into $W; next: bash run_v9c.sh release, then the pool again" ;;
  release)  for c in $S/claims/*; do
              [ -d "$c" ] || continue
              name=$(basename $c)
              if grep -aq "^DONE" "$(log_of $name)" 2>/dev/null; then echo "  $name: DONE, kept"; else rm -rf "$c"; echo "  $name: released (it resumes from its last save)"; fi
            done ;;
  *)        echo "usage: bash run_v9c.sh setup|space|check|data|pool|pool-all|all|extras|runs NAME...|progress|score|pack|backup|restore|release   (names: parent 0 64 256 512 1000 control control1000 0b 512b)" ;;
esac
