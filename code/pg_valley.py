"""v9 item 4 (29 Nov 2026): the valley test on released Pythia checkpoints. Runs on a laptop GPU; nothing is trained.

Question: do runs that start from the same initial weights stay in one loss valley, and if not, when do they leave?
Predictions: predictions/valley-test.md (frozen before any number is read).

  python pg_valley.py plan  --store D            # asks Hugging Face for file names and sizes, prints the total,
                                                 # writes get-valley-checkpoints.sh (run by hand; nothing is fetched here)
  python pg_valley.py check --store D            # files present; initial-weights check of the decoupled runs
  python pg_valley.py run   --store D --out R    # loss on the straight line between pairs of runs (resumable)
  python pg_valley.py modes --store D --out R    # optional: diffusion modes of every checkpoint (for the geometry add-ons)
  python pg_valley.py score --out R

Symbols (all vectors are column vectors).
  theta_A, theta_B   the weights of two runs at the same training step, each flattened into one column vector
  theta(alpha)       (1 - alpha) * theta_A + alpha * theta_B, alpha in {0, 0.25, 0.5, 0.75, 1}
  L(alpha)           mean next-token loss of theta(alpha) on 256 probe sequences of 256 tokens
  barrier B          max over alpha of L(alpha) - [(1 - alpha) * L(0) + alpha * L(1)]; 0 = one valley
                     example: L(0) = 2.9, L(1) = 3.1, L(0.5) = 3.6 gives B = 3.6 - 3.0 = 0.6
  part barrier       the same at alpha = 0.5 when only one part of the weights (attention, MLP, or the rest) is
                     interpolated and the other parts stay at theta_A (after Adilova, Fischer and Jaggi 2023)
  same-init pair     two runs with the same initial weights and different data orders
  valley-exit step   first measured step where the mean barrier of the same-init pairs is above 0.1

Method credits: loss barrier and the copy-and-reshuffle idea, Frankle, Dziugaite, Roy and Carbin 2020; the initial-
weights check of the decoupled runs follows the check described in arXiv 2610.30884 (appendix A.4.1). Checkpoints:
EleutherAI Pythia and PolyPythias (Apache-2.0). The code here is ours.
Downloaded files are untrusted: weights are read with safetensors, or with torch.load(weights_only=True).
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
import torch

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
STEPS_160M = [2000, 4000, 8000, 16000, 33000, 63000, 103000, 143000]
INIT_STEP = 0
STEP_70M = 2000
SAME_INIT_RUNS = ["seed0", "data-seed1", "data-seed2", "data-seed3"]
SAME_ORDER_PAIRS = [("seed0", "weight-seed1c"), ("seed0", "weight-seed2c"), ("weight-seed1c", "weight-seed2c")]
ALL_NEW_PAIRS = [("seed0", "seed1"), ("data-seed1", "weight-seed1c"), ("data-seed2", "weight-seed2c")]
REPOSITORY_160M = {"seed0": "EleutherAI/pythia-160m", "seed1": "EleutherAI/pythia-160m-seed1",
                   "data-seed1": "EleutherAI/pythia-160m-data-seed1", "data-seed2": "EleutherAI/pythia-160m-data-seed2",
                   "data-seed3": "EleutherAI/pythia-160m-data-seed3",
                   "weight-seed1c": "EleutherAI/pythia-160m-weight-seed1-corrected",
                   "weight-seed2c": "EleutherAI/pythia-160m-weight-seed2-corrected"}
REPOSITORY_70M = {"seed0": "EleutherAI/pythia-70m", "seed1": "EleutherAI/pythia-70m-seed1",
                  "seed2": "EleutherAI/pythia-70m-seed2", "seed3": "EleutherAI/pythia-70m-seed3"}
PROBE_SEQUENCES = 256
V0_TOLERANCE = 0.001
SANE_MAX_END_LOSS = 6.0
SANE_FROM_STEP = 2000
V1_MAX_BARRIER = 0.05
V2_MIN_BARRIER = 0.1
EXIT_BARRIER = 0.1
V5_RELATIVE_TOLERANCE = 0.2
V6_STEPS = [16000, 33000, 63000]
WEIGHT_FILE_NAMES = ["model.safetensors", "pytorch_model.bin"]


# ---------------------------------------------------------------- what to fetch
def wanted_checkpoints():
    wanted = []
    for label, repository in REPOSITORY_160M.items():
        for step in [INIT_STEP] + STEPS_160M:
            wanted.append(("160m", label, repository, step))
    for label, repository in REPOSITORY_70M.items():
        wanted.append(("70m", label, repository, STEP_70M))
    return wanted


def checkpoint_folder(store, size, label, step):
    return os.path.join(store, f"pythia-{size}_{label}_step{step:06d}")


def command_plan(arguments):
    """Asks Hugging Face for file names and sizes, prints the total, and writes get-valley-checkpoints.sh, a bash
    script to run by hand (resumable curl downloads). Nothing is fetched here."""
    from huggingface_hub import HfApi
    api = HfApi()
    lines = ["#!/bin/bash",
             "# Written by pg_valley.py plan. Fetches released Pythia checkpoints (EleutherAI, Apache-2.0).",
             "# Run:  bash get-valley-checkpoints.sh      (safe to run again: finished files are skipped, partial ones resume)",
             "set -e"]
    total_bytes = 0
    missing = []
    for size, label, repository, step in wanted_checkpoints():
        revision = f"step{step}"
        sizes = {}
        for entry in api.list_repo_tree(repository, revision=revision):
            sizes[entry.path] = getattr(entry, "size", 0)
        weight_file = None
        for candidate in WEIGHT_FILE_NAMES:
            if weight_file is None and candidate in sizes:
                weight_file = candidate
        if weight_file is None or "config.json" not in sizes:
            missing.append(f"{repository}@{revision}")
            continue
        folder = checkpoint_folder(arguments.store, size, label, step)
        total_bytes += sizes[weight_file]
        lines.append(f"mkdir -p '{folder}'")
        for file_name in ("config.json", weight_file):
            url = f"https://huggingface.co/{repository}/resolve/{revision}/{file_name}"
            target = os.path.join(folder, file_name)
            lines.append(f"curl -sS -L --fail -C - -o '{target}' '{url}'")
        lines.append(f"echo 'done {repository} {revision}'")
        print(f"{repository:52s} {revision:11s} {weight_file:18s} {sizes[weight_file] / 1e9:5.2f} GB")
    lines.append("echo 'ALL DOWNLOADS DONE'")
    script_path = os.path.join(arguments.script_dir, "get-valley-checkpoints.sh")
    with open(script_path, "w", encoding="ascii", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"\nTOTAL download: {total_bytes / 1e9:.1f} GB in {len(wanted_checkpoints()) - len(missing)} checkpoints")
    if len(missing) > 0:
        print("NOT FOUND (check before fetching):", missing)
    print(f"download script written: {script_path}  (nothing has been fetched)")


# ---------------------------------------------------------------- loading
def load_model(folder):
    """The checkpoint as transformers itself loads it (from_pretrained on the local folder). Fix of 30 Nov 2026: the
    first version built an empty model and copied the stored tensors in with strict=False, which silently skipped
    tensors whose stored names the library renames on loading; every model then scored a loss of about 11."""
    from transformers import GPTNeoXForCausalLM
    return GPTNeoXForCausalLM.from_pretrained(folder, local_files_only=True).float()


def load_weights(folder):
    model = load_model(folder)
    weights = {}
    for key, value in model.state_dict().items():
        weights[key] = value.detach().clone()
    return weights


def empty_model(folder):
    return load_model(folder)


def float_weights(weights):
    converted = {}
    for key, value in weights.items():
        if torch.is_floating_point(value):
            converted[key] = value.float()
        else:
            converted[key] = value
    return converted


def part_of(key):
    if ".attention." in key:
        return "attention"
    if ".mlp." in key:
        return "mlp"
    return "rest"


def interpolated(weights_a, weights_b, alpha, only_part=None):
    mixed = {}
    for key, value_a in weights_a.items():
        use = torch.is_floating_point(value_a) and key in weights_b
        if use and only_part is not None:
            use = part_of(key) == only_part
        if use:
            mixed[key] = (1.0 - alpha) * value_a + alpha * weights_b[key]
        else:
            mixed[key] = value_a
    return mixed


def probe_loss(model, tokens, device, batch):
    model.eval()
    total = 0.0
    count = 0
    half_precision = device == "cuda"
    with torch.no_grad():
        for start in range(0, len(tokens), batch):
            token_ids = torch.as_tensor(tokens[start:start + batch], device=device)
            with torch.autocast(device, dtype=torch.float16, enabled=half_precision):
                logits = model(token_ids[:, :-1]).logits
            logits = logits.float()
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), token_ids[:, 1:].reshape(-1), reduction="sum")
            total += float(loss)
            count += token_ids[:, 1:].numel()
    return total / count


def loss_of_weights(model, weights, tokens, device, batch):
    model.load_state_dict(weights, strict=True)
    return probe_loss(model, tokens, device, batch)


def barrier_of(losses):
    first = losses[0]
    last = losses[-1]
    largest = 0.0
    for alpha, loss in zip(ALPHAS, losses):
        excess = loss - ((1.0 - alpha) * first + alpha * last)
        largest = max(largest, excess)
    return float(largest)


# ---------------------------------------------------------------- pairs
def pairs_160m():
    pairs = []
    for run_a, run_b in itertools.combinations(SAME_INIT_RUNS, 2):
        pairs.append((run_a, run_b, "same_init"))
    for run_a, run_b in SAME_ORDER_PAIRS:
        pairs.append((run_a, run_b, "same_order"))
    for run_a, run_b in ALL_NEW_PAIRS:
        pairs.append((run_a, run_b, "all_new"))
    return pairs


def pairs_70m():
    pairs = []
    for run_a, run_b in itertools.combinations(list(REPOSITORY_70M), 2):
        pairs.append((run_a, run_b, "all_new"))
    return pairs


def measure_pairs(size, step, pairs, weights_of, model, tokens, device, batch, done, writer):
    """weights_of: label -> weights. Writes one row per pair and alpha, one per pair and part, one self-pair check."""
    for run_a, run_b, kind in pairs:
        if (size, step, run_a, run_b) in done:
            continue
        losses = []
        for alpha in ALPHAS:
            mixed = interpolated(weights_of[run_a], weights_of[run_b], alpha)
            losses.append(loss_of_weights(model, mixed, tokens, device, batch))
        if step >= SANE_FROM_STEP and max(losses[0], losses[-1]) > SANE_MAX_END_LOSS:
            raise SystemExit(f"STOP: {size} step {step}: end losses {losses[0]:.2f} and {losses[-1]:.2f} are above {SANE_MAX_END_LOSS} "
                             f"(a model that has learned nothing scores about 10.8). The checkpoints are not being read correctly.")
        rows = []
        for alpha, loss in zip(ALPHAS, losses):
            rows.append(dict(size=size, step=step, run_a=run_a, run_b=run_b, kind=kind, part="all", alpha=alpha, loss=loss))
        for part in ("attention", "mlp", "rest"):
            mixed = interpolated(weights_of[run_a], weights_of[run_b], 0.5, only_part=part)
            loss = loss_of_weights(model, mixed, tokens, device, batch)
            rows.append(dict(size=size, step=step, run_a=run_a, run_b=run_b, kind=kind, part=part, alpha=0.5, loss=loss))
        writer(rows)
        print(f"{size} step {step:6d}  {run_a:14s} {run_b:14s} {kind:10s} barrier {barrier_of(losses):+.4f}", flush=True)


def command_run(arguments):
    import pg_zoom
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    tokens, views = pg_zoom.load_probe(arguments.probe)
    tokens = tokens[:PROBE_SEQUENCES]
    os.makedirs(arguments.out, exist_ok=True)
    table_path = os.path.join(arguments.out, "valley_losses.csv")
    done = set()
    if os.path.exists(table_path):
        existing = pd.read_csv(table_path)
        for row in existing[existing.part == "rest"].itertuples():
            done.add((row.size, int(row.step), row.run_a, row.run_b))

    def writer(rows):
        frame = pd.DataFrame(rows)
        frame.to_csv(table_path, mode="a", header=not os.path.exists(table_path), index=False)

    jobs = [("70m", STEP_70M, REPOSITORY_70M, pairs_70m())]
    for step in STEPS_160M:
        jobs.append(("160m", step, REPOSITORY_160M, pairs_160m()))
    for size, step, repositories, pairs in jobs:
        weights_of = {}
        for label in repositories:
            weights_of[label] = float_weights(load_weights(checkpoint_folder(arguments.store, size, label, step)))
        first_label = list(repositories)[0]
        model = empty_model(checkpoint_folder(arguments.store, size, first_label, step)).to(device)
        for label in weights_of:
            moved = {}
            for key, value in weights_of[label].items():
                moved[key] = value.to(device)
            weights_of[label] = moved
        self_pair = [(first_label, first_label, "self")]
        measure_pairs(size, step, self_pair + pairs, weights_of, model, tokens, device, arguments.batch, done, writer)
        del weights_of
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    print("RUN DONE")


# ---------------------------------------------------------------- initial-weights check
def relative_distance(weights_a, weights_b):
    """|theta_A - theta_B| / |theta_A| over the weight matrices and embeddings only (tensors with 2 or more axes).
    Biases, layer-norm vectors and constant buffers are left out: they start equal in every run and would hide a
    difference. Two independent random initialisations give about sqrt(2) = 1.41."""
    squared_difference = 0.0
    squared_norm = 0.0
    for key, value_a in weights_a.items():
        if torch.is_floating_point(value_a) and value_a.ndim >= 2 and key in weights_b:
            difference = value_a.float() - weights_b[key].float()
            squared_difference += float((difference ** 2).sum())
            squared_norm += float((value_a.float() ** 2).sum())
    return (squared_difference / squared_norm) ** 0.5


def command_check(arguments):
    missing = 0
    for size, label, repository, step in wanted_checkpoints():
        folder = checkpoint_folder(arguments.store, size, label, step)
        has_weights = False
        for name in WEIGHT_FILE_NAMES:
            if os.path.exists(os.path.join(folder, name)):
                has_weights = True
        if not has_weights or not os.path.exists(os.path.join(folder, "config.json")):
            print("MISSING", folder)
            missing += 1
    print(f"{len(wanted_checkpoints()) - missing} of {len(wanted_checkpoints())} checkpoints present")
    if missing > 0:
        return
    reference = load_weights(checkpoint_folder(arguments.store, "160m", "seed0", INIT_STEP))
    rows = []
    for label in REPOSITORY_160M:
        if label == "seed0":
            continue
        other = load_weights(checkpoint_folder(arguments.store, "160m", label, INIT_STEP))
        rows.append(dict(run=label, relative_distance_to_seed0_at_step0=relative_distance(reference, other)))
    table = pd.DataFrame(rows)
    os.makedirs(arguments.out, exist_ok=True)
    table.to_csv(os.path.join(arguments.out, "valley_init_check.csv"), index=False)
    print(table.to_string(index=False))
    print("expected: data-seed runs 0 (same initial weights as seed 0); weight-seed-corrected and seed1 about 1.41")


# ---------------------------------------------------------------- optional: diffusion modes for the geometry add-ons
def command_modes(arguments):
    import pg_zoom
    from pg_parts import collect_parts
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    probe_tokens, views = pg_zoom.load_probe(arguments.probe)
    folder_out = os.path.join(arguments.out, "modes")
    os.makedirs(folder_out, exist_ok=True)
    for size, label, repository, step in wanted_checkpoints():
        target = os.path.join(folder_out, f"pythia-{size}_{label}_step{step:06d}.parts.npz")
        if os.path.exists(target):
            continue
        folder = checkpoint_folder(arguments.store, size, label, step)
        model = load_model(folder)
        model = model.to(device)
        parts = collect_parts(model, probe_tokens, views, device, batch=arguments.batch, raw=False)
        temporary = target + ".tmp.npz"
        with open(temporary, "wb") as handle:
            np.savez(handle, **parts)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        check_archive = np.load(target)
        check_archive["tok_loss"].sum()
        print("modes saved", os.path.basename(target), flush=True)
        del model
    print("MODES DONE")


# ---------------------------------------------------------------- scorer
def barrier_table(losses):
    rows = []
    whole = losses[losses.part == "all"]
    for key, group in whole.groupby(["size", "step", "run_a", "run_b", "kind"]):
        ordered = group.sort_values("alpha")
        values = ordered.loss.tolist()
        midpoint = float(ordered[ordered.alpha == 0.5].loss.iloc[0])
        ends = 0.5 * (values[0] + values[-1])
        rows.append(dict(size=key[0], step=key[1], run_a=key[2], run_b=key[3], kind=key[4], barrier=barrier_of(values),
                         midpoint_excess=midpoint - ends, loss_a=values[0], loss_b=values[-1]))
    return pd.DataFrame(rows)


def verdict_word(passed):
    if passed:
        return "PASS"
    return "FAIL"


def mean_barrier(barriers, size, step, kinds):
    selected = barriers[(barriers["size"] == size) & (barriers.step == step) & barriers.kind.isin(kinds)]
    return float(selected.barrier.mean())


def score(barriers, init_check, steps=None, step_70m=STEP_70M):
    if steps is None:
        steps = STEPS_160M
    rows = []
    self_pairs = barriers[barriers.kind == "self"]
    largest_self = float(self_pairs.barrier.abs().max())
    rows.append(dict(id="V0", test="instrument: a checkpoint paired with itself has barrier 0",
                     value=f"largest |B| {largest_self:.5f} over {len(self_pairs)} self-pairs",
                     threshold=f"< {V0_TOLERANCE}", verdict=verdict_word(largest_self < V0_TOLERANCE)))
    real = barriers[barriers.kind != "self"]
    largest_end = float(max(real.loss_a.max(), real.loss_b.max()))
    rows.append(dict(id="V0c", test="instrument (added 30 Nov 2026 after a loading fault): every checkpoint scores a trained-model loss",
                     value=f"largest end loss {largest_end:.3f}", threshold=f"< {SANE_MAX_END_LOSS}",
                     verdict=verdict_word(largest_end < SANE_MAX_END_LOSS)))
    if init_check is not None:
        data_runs = init_check[init_check.run.str.startswith("data-seed")]
        other_runs = init_check[~init_check.run.str.startswith("data-seed")]
        column = "relative_distance_to_seed0_at_step0"
        passed = float(data_runs[column].max()) < 1e-6 and float(other_runs[column].min()) > 1.0
        rows.append(dict(id="V0b", test="instrument: data-seed runs share seed 0's initial weights; corrected weight-seed runs and seed 1 do not",
                         value=f"data-seed max {float(data_runs[column].max()):.2e}; others min {float(other_runs[column].min()):.2f}",
                         threshold="data-seed < 1e-6; others > 1.0", verdict=verdict_word(passed)))
    first_step = steps[0]
    last_step = steps[-1]
    early = barriers[(barriers["size"] == "160m") & (barriers.step == first_step) & (barriers.kind == "same_init")]
    count = int((early.barrier < V1_MAX_BARRIER).sum())
    rows.append(dict(id="V1", test=f"160M same-init pairs at step {first_step} are in one valley",
                     value=f"{count} of {len(early)} below {V1_MAX_BARRIER} (largest {float(early.barrier.max()):.3f})",
                     threshold=f"all below {V1_MAX_BARRIER}", verdict=verdict_word(count == len(early))))
    small = barriers[(barriers["size"] == "70m") & (barriers.step == step_70m) & (barriers.kind == "all_new")]
    count = int((small.barrier > V2_MIN_BARRIER).sum())
    rows.append(dict(id="V2", test=f"70M different seeds at step {step_70m} are not in one valley",
                     value=f"{count} of {len(small)} above {V2_MIN_BARRIER} (smallest {float(small.barrier.min()):.3f})",
                     threshold=f"all above {V2_MIN_BARRIER}", verdict=verdict_word(count == len(small))))
    end_same_init = mean_barrier(barriers, "160m", last_step, ["same_init"])
    rows.append(dict(id="V3", test=f"160M same-init pairs have left the shared valley by step {last_step}",
                     value=f"mean barrier {end_same_init:.3f}", threshold=f"> {EXIT_BARRIER}",
                     verdict=verdict_word(end_same_init > EXIT_BARRIER)))
    lower = 0
    listing = []
    for step in steps:
        same = mean_barrier(barriers, "160m", step, ["same_init"])
        new = mean_barrier(barriers, "160m", step, ["same_order", "all_new"])
        listing.append(f"{step}: {same:.2f}/{new:.2f}")
        if same < new:
            lower += 1
    rows.append(dict(id="V4", test="same-init pairs have a lower barrier than new-init pairs at every step",
                     value=f"{lower} of {len(steps)} steps (same/new: {', '.join(listing)})", threshold=f"{len(steps)} of {len(steps)}",
                     verdict=verdict_word(lower == len(steps))))
    end_same_order = mean_barrier(barriers, "160m", last_step, ["same_order"])
    end_all_new = mean_barrier(barriers, "160m", last_step, ["all_new"])
    relative = abs(end_same_order - end_all_new) / max(end_all_new, 1e-9)
    rows.append(dict(id="V5", test=f"sharing only the data order does not lower the barrier (step {last_step})",
                     value=f"same order {end_same_order:.3f} vs all new {end_all_new:.3f} (relative gap {relative:.2f})",
                     threshold=f"relative gap <= {V5_RELATIVE_TOLERANCE}", verdict=verdict_word(relative <= V5_RELATIVE_TOLERANCE)))
    exit_step = float("inf")
    for step in steps:
        if exit_step == float("inf") and mean_barrier(barriers, "160m", step, ["same_init"]) > EXIT_BARRIER:
            exit_step = step
    rows.append(dict(id="V6", test="valley-exit step of the same-init pairs", value=f"{exit_step}",
                     threshold=f"in {V6_STEPS}", verdict=verdict_word(exit_step in V6_STEPS)))
    return pd.DataFrame(rows)


def command_score(arguments):
    losses = pd.read_csv(os.path.join(arguments.out, "valley_losses.csv"))
    barriers = barrier_table(losses)
    barriers.to_csv(os.path.join(arguments.out, "valley_barriers.csv"), index=False)
    parts = losses[losses.part != "all"].merge(barriers[["size", "step", "run_a", "run_b", "loss_a", "loss_b"]], on=["size", "step", "run_a", "run_b"])
    parts["excess_over_run_a"] = parts.loss - parts.loss_a
    part_table = parts.groupby(["size", "step", "kind", "part"]).excess_over_run_a.mean().reset_index()
    part_table.to_csv(os.path.join(arguments.out, "valley_part_barriers.csv"), index=False)
    init_path = os.path.join(arguments.out, "valley_init_check.csv")
    init_check = None
    if os.path.exists(init_path):
        init_check = pd.read_csv(init_path)
    card = score(barriers, init_check)
    card.to_csv(os.path.join(arguments.out, "scorecard_V.csv"), index=False)
    summary = barriers[barriers.kind != "self"].groupby(["size", "step", "kind"]).barrier.agg(["mean", "min", "max", "count"])
    print(summary.round(3).to_string())
    print(card.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["plan", "check", "run", "modes", "score"])
    parser.add_argument("--store", default="")
    parser.add_argument("--out", default="valley_res")
    parser.add_argument("--script-dir", default=".")
    parser.add_argument("--probe", default="probe_tokens_pile-val_1024x256.npy")
    parser.add_argument("--batch", type=int, default=16)
    arguments = parser.parse_args()
    commands = {"plan": command_plan, "check": command_check, "run": command_run, "modes": command_modes, "score": command_score}
    commands[arguments.cmd](arguments)


if __name__ == "__main__":
    main()
