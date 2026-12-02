"""v9 item 3, exploratory (27 Nov 2026): the straight-line loss check between the parent and each copy.

Method of Frankle, Dziugaite, Roy and Carbin 2020 ("Linear Mode Connectivity and the Lottery Ticket Hypothesis"), who
copied vision networks at step k, retrained the copies with a new data order, and asked whether the loss stays low on
the straight line between the two final weight vectors. The code here is ours.

Symbols (all vectors are column vectors).
  theta_parent, theta_child   the weights at the last step (2,000), each flattened into one column vector
  theta(alpha)                (1 - alpha) * theta_parent + alpha * theta_child, for alpha = 0, 0.25, 0.5, 0.75, 1
  L(alpha)                    mean next-token loss of theta(alpha) on the probe tokens
  barrier                     max over alpha of L(alpha) - [(1 - alpha) * L(0) + alpha * L(1)]
                              0 = the two runs sit in one valley; large = a ridge lies between them
Small example: L(0) = 4.0, L(1) = 4.2, L(0.5) = 4.6 gives a barrier of 4.6 - 4.1 = 0.5 at alpha = 0.5.

Not scored: no prediction row uses it. It lets a reader compare the geometry distance d with the standard measure.

  python pg_spawn_lmc.py --spawn-dir /workspace/pg/spawn --out /workspace/pg/spawn_res
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import torch

import pg_zoom

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
RESUME_PATTERN = re.compile(r"resume_child_(\d+)_(new|same)(?:_r(\d+))?\.pt$")


def probe_loss(model, tokens, device, batch):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, len(tokens), batch):
            token_ids = torch.as_tensor(tokens[start:start + batch], device=device)
            logits = model(token_ids[:, :-1]).logits.float()
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), token_ids[:, 1:].reshape(-1), reduction="sum")
            total += float(loss)
            count += token_ids[:, 1:].numel()
    return total / count


def interpolated(parent_weights, child_weights, alpha):
    mixed = {}
    for key, parent_value in parent_weights.items():
        if torch.is_floating_point(parent_value):
            mixed[key] = (1.0 - alpha) * parent_value.float() + alpha * child_weights[key].float()
        else:
            mixed[key] = parent_value
    return mixed


def barrier_of(losses):
    first = losses[0]
    last = losses[-1]
    excess = []
    for alpha, loss in zip(ALPHAS, losses):
        excess.append(loss - ((1.0 - alpha) * first + alpha * last))
    return float(max(excess))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spawn-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--probe", default="probe_tokens_pile-val_1024x256.npy")
    parser.add_argument("--tiny", action="store_true")
    arguments = parser.parse_args()
    os.makedirs(arguments.out, exist_ok=True)
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    batch = 64
    if arguments.tiny:
        batch = 8
    tokens, views = pg_zoom.load_probe(arguments.probe, arguments.tiny, 2000)
    model = pg_zoom.released(0, tiny=arguments.tiny).to(device)
    parent_state = torch.load(os.path.join(arguments.spawn_dir, "resume_parent.pt"), map_location=device, weights_only=False)
    parent_weights = parent_state["model"]
    curve_rows = []
    barrier_rows = []
    for path in sorted(glob.glob(os.path.join(arguments.spawn_dir, "resume_child_*.pt"))):
        match = RESUME_PATTERN.search(os.path.basename(path))
        if match is None:
            continue
        child_state = torch.load(path, map_location=device, weights_only=False)
        if int(child_state["step"]) != int(parent_state["step"]):
            print(f"skipped {os.path.basename(path)}: at step {child_state['step']}, parent at {parent_state['step']}")
            continue
        repeat = 0
        if match.group(3) is not None:
            repeat = int(match.group(3))
        losses = []
        for alpha in ALPHAS:
            model.load_state_dict(interpolated(parent_weights, child_state["model"], alpha))
            loss = probe_loss(model, tokens, device, batch)
            losses.append(loss)
            curve_rows.append(dict(spawn=int(match.group(1)), order=match.group(2), repeat=repeat, alpha=alpha, loss=loss))
        barrier_rows.append(dict(spawn=int(match.group(1)), order=match.group(2), repeat=repeat, loss_parent=losses[0],
                                 loss_child=losses[-1], barrier=barrier_of(losses)))
    pd.DataFrame(curve_rows).to_csv(os.path.join(arguments.out, "spawn_lmc_curves.csv"), index=False)
    barriers = pd.DataFrame(barrier_rows)
    barriers.to_csv(os.path.join(arguments.out, "spawn_lmc_barriers.csv"), index=False)
    print(barriers.to_string(index=False))


if __name__ == "__main__":
    main()
