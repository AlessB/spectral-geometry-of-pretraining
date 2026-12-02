"""v9 item 3 (27 Nov 2026): spawning copies of a faithful Pythia-70M replica. When does a run commit?

Prediction file: predictions/spawning.md (registered before any spawning data exists).

  python pg_spawn.py data   --out $S                  # training rows for steps 0..1999 (8.4 GB, container disk)
  python pg_spawn.py parent --out $S                  # seed-0 replica, steps 0..2000, original data order;
                                                      # saves the full training state at the spawn steps
  python pg_spawn.py child  --out $S --spawn 256      # copy of the parent at step 256, new data order, to step 2000
  python pg_spawn.py child  --out $S --spawn 64 --same-order    # control: same data order (GPU noise only)
  python pg_spawn.py child  --out $S --spawn 512 --order-seed 1 # repeat: a second, independent reshuffle
  python pg_spawn.py status --out $S

Terms.
  parent   our re-run of Pythia-70M seed 0 (the step B trainer, cosine 1.00 with the released run at step 64)
  spawn    at step k the parent's full state (weights, Adam moments, loss scaler) is saved; a child loads it and
           continues with the same rows reshuffled inside blocks of 1,000 steps from k: [k, k+1000), then the rest
           (same data, new batches; at k + 1000 and at 2000 it has seen exactly the parent's rows)
  control  a child that continues with the parent's own order: it differs from the parent only through GPU
           non-determinism, so it measures the noise floor
A child waits until the parent has written the state it needs, so all pods can be started at the same time.

Training follows models/70M/pythia-70m.yml and GPT-NeoX (as in pg_zoom.py), with the full learning-rate schedule:
  update k (k = 1, 2, ...) uses num_iters = k - 1; warm-up for num_iters <= 1430: 0.001 * max(1, num_iters) / 1430;
  after it cosine decay to min_lr 0.0001 over 143,000 - 1,430 iterations (megatron/learning_rates.py, AnnealingLR).
The training-step code is the same as pg_zoom.train_step except for the learning-rate function.
Credits: GPT-NeoX and Pythia (EleutherAI, Apache-2.0) for the recipe; the code here is ours.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

import pg_zoom
from pg_parts import collect_parts

SPAWN_STEPS = [0, 64, 256, 512, 1000]
LAST_STEP = 2000
EQUAL_HORIZON = 1000
TINY_SPAWN_STEPS = [0, 4, 8, 16]
TINY_LAST_STEP = 24
TINY_EQUAL_HORIZON = 8
MAX_LEARNING_RATE = 1e-3
MIN_LEARNING_RATE = 1e-4
WARMUP_ITERATIONS = 1430
DECAY_END_ITERATION = 143000
ORDER_SEED_OFFSET = 1000
ORDER_SEED_STRIDE = 100000
SAVE_EVERY = 48


def learning_rate_of_update(update_number):
    """Rate used by the update_number-th update (update_number >= 1), as AnnealingLR computes it."""
    iterations = update_number - 1
    if iterations <= WARMUP_ITERATIONS:
        return MAX_LEARNING_RATE * max(1, iterations) / WARMUP_ITERATIONS
    iterations_after_warmup = iterations - WARMUP_ITERATIONS
    decay_span = DECAY_END_ITERATION - WARMUP_ITERATIONS
    iterations_after_warmup = min(iterations_after_warmup, decay_span)
    cosine = math.cos(math.pi * iterations_after_warmup / decay_span)
    rate = MIN_LEARNING_RATE + (MAX_LEARNING_RATE - MIN_LEARNING_RATE) / 2.0 * (cosine + 1)
    return max(rate, MIN_LEARNING_RATE)


def schedule(arguments):
    if arguments.tiny:
        return TINY_SPAWN_STEPS, TINY_LAST_STEP, TINY_EQUAL_HORIZON
    return SPAWN_STEPS, LAST_STEP, EQUAL_HORIZON


def measurement_steps(arguments):
    spawn_steps, last_step, equal_horizon = schedule(arguments)
    steps = {0, 1, 2, 4}
    if arguments.tiny:
        for step in range(0, last_step + 1, 2):
            steps.add(step)
        return sorted(steps)
    for step in range(8, 1025, 32):
        steps.add(step)
    for step in range(1024, last_step + 1, 64):
        steps.add(step)
    for spawn_step in spawn_steps:
        for offset in (8, 16, 32):
            steps.add(spawn_step + offset)
        steps.add(min(spawn_step + equal_horizon, last_step))
    steps.add(last_step)
    for released_step in (64, 128, 256, 512, 1000, 2000):
        steps.add(released_step)
    return sorted(step for step in steps if step <= last_step)


# ---------------------------------------------------------------- one training update (as pg_zoom.train_step)
def train_step(model, optimizer, scaler, rows, update_number, micro_batch, device, half_precision):
    model.train()
    number_of_rows = len(rows)
    total_loss = 0.0
    for start in range(0, number_of_rows, micro_batch):
        token_ids = torch.as_tensor(rows[start:start + micro_batch].astype(np.int64), device=device)
        with torch.autocast(device, dtype=torch.float16, enabled=half_precision):
            logits = model(token_ids[:, :-1]).logits
        flat_logits = logits.float().reshape(-1, logits.shape[-1])
        loss = torch.nn.functional.cross_entropy(flat_logits, token_ids[:, 1:].reshape(-1))
        weight = len(token_ids) / number_of_rows
        scaler.scale(loss * weight).backward()
        total_loss += float(loss.detach()) * weight
    scaler.unscale_(optimizer)
    gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    for group in optimizer.param_groups:
        group["lr"] = learning_rate_of_update(update_number)
    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    skipped = scaler.get_scale() < scale_before
    return total_loss, gradient_norm, skipped


# ---------------------------------------------------------------- measurement (no raw vectors, to keep files small)
def measure(model, step, folder, probe, device, batch):
    os.makedirs(folder, exist_ok=True)
    parts_path = os.path.join(folder, f"step{step:06d}.parts.npz")
    permutation_path = os.path.join(folder, f"step{step:06d}.perm.npz")
    if os.path.exists(parts_path) and os.path.exists(permutation_path):
        return None
    was_training = model.training
    model.eval()
    tokens, views = probe
    parts = collect_parts(model, tokens, views, device, batch=batch, raw=False)
    permutation = pg_zoom.perm_measure(model, device)
    for path, content in ((parts_path, parts), (permutation_path, permutation)):
        temporary = path + ".tmp.npz"
        np.savez(temporary, **content)
        os.replace(temporary, path)
    model.train(was_training)
    return dict(probe_loss=float(np.nanmean(parts["tok_loss"])), gap=float(permutation["gap"]))


# ---------------------------------------------------------------- states
def save_state(path, model, optimizer, scaler, step):
    temporary = path + ".tmp"
    torch.save(dict(model=model.state_dict(), opt=optimizer.state_dict(), scaler=scaler.state_dict(), step=step), temporary)
    os.replace(temporary, path)


def load_state(path, model, optimizer, scaler, device):
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["opt"])
    scaler.load_state_dict(state["scaler"])
    return int(state["step"])


def state_path(arguments, spawn_step):
    return os.path.join(arguments.out, "states", f"state_{spawn_step:06d}.pt")


def row_order(arguments, spawn_step, same_order, order_seed=0):
    """Row index used for each training sequence from step spawn_step on.
    Parent and controls: the original order. A child: the rows are reshuffled inside blocks of equal_horizon steps
    counted from the spawn step, [k, k + h), [k + h, k + 2h), ... (amendment of 27 Nov 2026, before any data).
    So at step k + h, and at the last step, the child has seen exactly the rows the parent has seen, in another
    order. order_seed picks an independent reshuffle (0 = the registered one, 1 = the repeat)."""
    spawn_steps, last_step, equal_horizon = schedule(arguments)
    first_row = spawn_step * arguments.step_seqs
    end_row = last_step * arguments.step_seqs
    order = np.arange(first_row, end_row, dtype=np.int64)
    if same_order:
        return order
    generator = np.random.default_rng(ORDER_SEED_OFFSET + spawn_step + ORDER_SEED_STRIDE * order_seed)
    block_rows = equal_horizon * arguments.step_seqs
    pieces = []
    for block_start in range(0, len(order), block_rows):
        block = order[block_start:block_start + block_rows]
        pieces.append(generator.permutation(block))
    return np.concatenate(pieces)


def folder_name_of(role, spawn_step, same_order, order_seed):
    if role == "parent":
        return "parent"
    if same_order:
        return f"child_{spawn_step:06d}_same"
    if order_seed == 0:
        return f"child_{spawn_step:06d}_new"
    return f"child_{spawn_step:06d}_new_r{order_seed}"


def rows_for_step(data, order, spawn_step, step, step_seqs):
    """Rows of the update that takes the run from `step` to `step + 1`."""
    first = (step - spawn_step) * step_seqs
    indices = order[first:first + step_seqs]
    sorted_indices = np.sort(indices)
    return np.asarray(data[sorted_indices])


# ---------------------------------------------------------------- the run (parent or child)
def run(arguments, device, role, spawn_step, same_order, order_seed=0):
    spawn_steps, last_step, equal_horizon = schedule(arguments)
    half_precision = device == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    probe = pg_zoom.load_probe(arguments.probe, arguments.tiny, 2000)
    measure_batch = 32
    if arguments.tiny:
        measure_batch = 8
    order_name = "new"
    if same_order:
        order_name = "same"
    folder_name = folder_name_of(role, spawn_step, same_order, order_seed)
    folder = os.path.join(arguments.out, folder_name)
    os.makedirs(folder, exist_ok=True)
    os.makedirs(os.path.join(arguments.out, "states"), exist_ok=True)
    resume_path = os.path.join(arguments.out, f"resume_{folder_name}.pt")

    model = pg_zoom.released(0, tiny=arguments.tiny).to(device)
    optimizer = pg_zoom.make_optimizer(model)
    scaler = torch.amp.GradScaler(device, enabled=half_precision)
    step = 0
    if role == "child":
        needed = state_path(arguments, spawn_step)
        while not os.path.exists(needed):
            print(f"waiting for the parent's state at step {spawn_step} ({needed})", flush=True)
            time.sleep(60)
        step = load_state(needed, model, optimizer, scaler, device)
    if os.path.exists(resume_path):
        step = load_state(resume_path, model, optimizer, scaler, device)
        print(f"resumed at step {step}", flush=True)
    print(f"{folder_name}: from step {step} to {last_step}, data order {order_name}", flush=True)

    data = np.memmap(pg_zoom.data_path(arguments), dtype=np.uint16, mode="r").reshape(-1, arguments.row)
    needed_rows = last_step * arguments.step_seqs
    if data.shape[0] < needed_rows:
        raise SystemExit(f"not enough training rows ({data.shape[0]} < {needed_rows}): run the data step first")
    order_start = 0
    if role == "child":
        order_start = spawn_step
    order = row_order(arguments, order_start, same_order or role == "parent", order_seed)

    todo = set(measurement_steps(arguments))
    log_path = os.path.join(arguments.out, f"log_{folder_name}.csv")
    log = open(log_path, "a")
    if log.tell() == 0:
        log.write("step,train_loss,grad_norm,lr,skipped,probe_loss,gap,seconds\n")
    if role == "parent" and step == 0:
        save_state(state_path(arguments, 0), model, optimizer, scaler, 0)
    if step in todo and role == "parent":
        measure(model, step, folder, probe, device, measure_batch)
    started = time.time()
    while step < last_step:
        step_started = time.time()
        rows = rows_for_step(data, order, order_start, step, arguments.step_seqs)
        update_number = step + 1
        loss, gradient_norm, skipped = train_step(model, optimizer, scaler, rows, update_number, arguments.micro, device, half_precision)
        step = update_number
        result = None
        if step in todo:
            result = measure(model, step, folder, probe, device, measure_batch)
        probe_loss_text = ""
        gap_text = ""
        if result is not None:
            probe_loss_text = f"{result['probe_loss']:.4f}"
            gap_text = f"{result['gap']:.4f}"
        log.write(f"{step},{loss:.5f},{gradient_norm:.4f},{learning_rate_of_update(update_number):.4e},{int(skipped)},"
                  f"{probe_loss_text},{gap_text},{time.time() - step_started:.1f}\n")
        log.flush()
        if result is not None:
            print(f"[{folder_name} {step}/{last_step}] train loss {loss:.3f}  probe loss {result['probe_loss']:.3f}  "
                  f"induction gap {result['gap']:+.3f}  {time.time() - step_started:.0f}s", flush=True)
        if role == "parent" and step in spawn_steps:
            save_state(state_path(arguments, step), model, optimizer, scaler, step)
            print(f"STATE saved for spawning at step {step}", flush=True)
        if step % SAVE_EVERY == 0 or step == last_step:
            save_state(resume_path, model, optimizer, scaler, step)
    print(f"DONE {folder_name} in {(time.time() - started) / 3600:.2f} h", flush=True)


def command_status(arguments, device):
    for name in sorted(os.listdir(arguments.out)):
        if name.startswith("log_") and name.endswith(".csv"):
            lines = open(os.path.join(arguments.out, name)).read().strip().splitlines()
            last = "none"
            if len(lines) > 1:
                last = lines[-1].split(",")[0]
            print(f"{name[4:-4]}: last step {last}")
    states_folder = os.path.join(arguments.out, "states")
    if os.path.isdir(states_folder):
        print("states:", sorted(os.listdir(states_folder)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["data", "parent", "child", "status"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--spawn", type=int, default=-1)
    parser.add_argument("--same-order", action="store_true")
    parser.add_argument("--order-seed", type=int, default=0)
    parser.add_argument("--data-dir", default="/root/zoom_data")
    parser.add_argument("--probe", default="probe_tokens_pile-val_1024x256.npy")
    parser.add_argument("--micro", type=int, default=4)
    parser.add_argument("--tiny", action="store_true")
    arguments = parser.parse_args()
    arguments.step_seqs = pg_zoom.STEP_SEQS
    arguments.row = pg_zoom.ROW
    if arguments.tiny:
        arguments.step_seqs = 8
        arguments.row = 65
    spawn_steps, last_step, equal_horizon = schedule(arguments)
    arguments.steps = last_step
    os.makedirs(arguments.out, exist_ok=True)
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    if arguments.cmd == "data":
        pg_zoom.cmd_data(arguments, device)
    elif arguments.cmd == "parent":
        run(arguments, device, "parent", 0, True)
    elif arguments.cmd == "child":
        if arguments.spawn not in spawn_steps:
            raise SystemExit(f"--spawn must be one of {spawn_steps}")
        run(arguments, device, "child", arguments.spawn, arguments.same_order, arguments.order_seed)
    else:
        command_status(arguments, device)


if __name__ == "__main__":
    main()
