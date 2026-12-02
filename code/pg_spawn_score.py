"""v9 item 3 scorer (27 Nov 2026). Thresholds copied from predictions/spawning.md.

Quantities (all vectors are column vectors).
  A_8(a, b)      agreement of the diffusion operators of two checkpoints on the 2,048 probe tokens (pg_parts.agreement)
  d_k(s)         distance of the child spawned at step k from the parent at the same step s: 1 - A_8(child, parent)
  attention d    mean of d over the six attention writes (blocks 0-5)
  equal horizon  each child compared 1,000 steps after its spawn (s = k + 1,000), so that later copies do not look
                 closer only because they had less time to drift
  seed scale     1 - A_8 between two independent released seeds at the same step (mean over 45 pairs, v9 item 1)
  N_k(2000)      d_k(2000) / seed scale at 2,000: 0 = same as the parent, 1 = as different as another seed
  noise floor    the larger of the control's attention d (same order, GPU rounding only) and 0.002 (the precision)
  commit step k* the earliest spawn step k > 0 whose child, at equal horizon, is at most half as far from the parent
                 as the copy made at step 0. Scorable only when the step-0 copy is at least 4 x the noise floor away.
  repeat         a second, independent reshuffle of the same spawn (folder ..._new_r1); it shows how much one
                 reshuffle differs from another. Scored rows use the registered reshuffle (repeat 0).

Rows: S0 (instrument), S0b (only if the control at 1,000 was run), S1, S2, S3, S4. See the prediction file and its
amendment of 27 Nov 2026 (made before any data).

  python pg_spawn_score.py --spawn-dir /workspace/pg/spawn --reference spawn_seed_reference_70m.csv --out /workspace/pg/spawn_res
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pg_parts import agreement

DIFFUSION_TIME = 8
SPAWN_STEPS = [0, 64, 256, 512, 1000]
CONTROL_SPAWN_STEP = 64
LATE_CONTROL_SPAWN_STEP = 1000
EQUAL_HORIZON = 1000
LAST_STEP = 2000
S0_MAX_CONTROL_SHARE = 0.3
S1_MAX_SPEARMAN = -0.9
S2_LOW = 0.2
S2_HIGH = 0.7
S3_COMMIT_FRACTION = 0.5
S3_MIN_FLOOR_MULTIPLE = 4.0
PRECISION = 0.002
S3_MIN_COMMIT_STEP = 512
ATTENTION_BLOCKS = list(range(0, 6))
LATER_ATTENTION_BLOCKS = [3, 4, 5]
STEP_PATTERN = re.compile(r"step(\d+)\.parts\.npz$")
CHILD_PATTERN = re.compile(r"child_(\d+)_(new|same)(?:_r(\d+))?$")


def parts_by_step(folder):
    found = {}
    for path in glob.glob(os.path.join(folder, "step*.parts.npz")):
        match = STEP_PATTERN.search(path)
        if match is not None:
            found[int(match.group(1))] = path
    return found


def component_modes(archive, component, layer):
    if component == "logit":
        return archive["w_logit"], archive["U_logit"]
    return archive[f"w_{component}"][layer], archive[f"U_{component}"][layer]


def components(number_of_blocks):
    names = []
    for layer in range(number_of_blocks + 1):
        names.append(("stream", layer))
    for layer in range(number_of_blocks):
        names.append(("attn", layer))
    for layer in range(number_of_blocks):
        names.append(("mlp", layer))
    names.append(("logit", -1))
    return names


def distance_table(spawn_folder):
    parent = parts_by_step(os.path.join(spawn_folder, "parent"))
    rows = []
    for child_folder in sorted(glob.glob(os.path.join(spawn_folder, "child_*"))):
        match = CHILD_PATTERN.search(os.path.basename(child_folder))
        if match is None:
            continue
        spawn_step = int(match.group(1))
        order = match.group(2)
        repeat = 0
        if match.group(3) is not None:
            repeat = int(match.group(3))
        child = parts_by_step(child_folder)
        for step in sorted(set(child) & set(parent)):
            child_archive = np.load(child[step])
            parent_archive = np.load(parent[step])
            number_of_blocks = int(child_archive["w_attn"].shape[0])
            for component, layer in components(number_of_blocks):
                child_modes = component_modes(child_archive, component, layer)
                parent_modes = component_modes(parent_archive, component, layer)
                value = agreement(child_modes[0], child_modes[1], parent_modes[0], parent_modes[1], DIFFUSION_TIME)
                rows.append(dict(spawn=spawn_step, order=order, repeat=repeat, step=step, comp=component, layer=layer, distance=1.0 - value))
    return pd.DataFrame(rows, columns=["spawn", "order", "repeat", "step", "comp", "layer", "distance"])


def attention_distance(table, spawn_step, order, step, blocks=ATTENTION_BLOCKS, repeat=0):
    selected = table[(table.spawn == spawn_step) & (table.order == order) & (table.step == step) & (table.repeat == repeat)
                     & (table.comp == "attn") & table.layer.isin(blocks)]
    if len(selected) == 0:
        return float("nan")
    return float(selected.distance.mean())


def seed_scale(reference, step, blocks=ATTENTION_BLOCKS):
    selected = reference[(reference.step == step) & (reference.comp == "attn") & reference.layer.isin(blocks)]
    return float(1.0 - selected.A8.mean())


def verdict_word(passed):
    if passed:
        return "PASS"
    return "FAIL"


def score(table, reference, spawn_steps=SPAWN_STEPS, control_spawn=CONTROL_SPAWN_STEP, horizon=EQUAL_HORIZON, last_step=LAST_STEP,
          late_control_spawn=LATE_CONTROL_SPAWN_STEP):
    rows = []
    control_step = control_spawn + horizon
    control_distance = attention_distance(table, control_spawn, "same", control_step)
    matched_child_distance = attention_distance(table, control_spawn, "new", control_step)
    share = control_distance / matched_child_distance
    rows.append(dict(id="S0", test=f"instrument: GPU rounding alone (same-order control) is small next to a new order; both made at {control_spawn}, read at {control_step}",
                     value=f"control {control_distance:.3f} vs reshuffled copy {matched_child_distance:.3f} (share {share:.2f})",
                     threshold=f"share <= {S0_MAX_CONTROL_SHARE}", verdict=verdict_word(share <= S0_MAX_CONTROL_SHARE)))

    late_control_distance = attention_distance(table, late_control_spawn, "same", last_step)
    if not np.isnan(late_control_distance):
        late_child_distance = attention_distance(table, late_control_spawn, "new", last_step)
        late_share = late_control_distance / late_child_distance
        rows.append(dict(id="S0b", test=f"instrument, late: the same for copies made at {late_control_spawn}, read at {last_step}",
                         value=f"control {late_control_distance:.3f} vs reshuffled copy {late_child_distance:.3f} (share {late_share:.2f})",
                         threshold=f"share <= {S0_MAX_CONTROL_SHARE}", verdict=verdict_word(late_share <= S0_MAX_CONTROL_SHARE)))

    equal_horizon_distances = []
    for spawn_step in spawn_steps:
        target_step = min(spawn_step + horizon, last_step)
        equal_horizon_distances.append(attention_distance(table, spawn_step, "new", target_step))
    correlation = float(spearmanr(spawn_steps, equal_horizon_distances).correlation)
    listing = ", ".join(f"k={k}: {d:.3f}" for k, d in zip(spawn_steps, equal_horizon_distances))
    rows.append(dict(id="S1", test="later copies stay closer at equal horizon (attention writes)",
                     value=f"Spearman {correlation:.2f} ({listing})", threshold=f"<= {S1_MAX_SPEARMAN}",
                     verdict=verdict_word(correlation <= S1_MAX_SPEARMAN)))

    end_scale = seed_scale(reference, last_step)
    normalised_first = attention_distance(table, spawn_steps[0], "new", last_step) / end_scale
    rows.append(dict(id="S2", test=f"copy made at step {spawn_steps[0]} ends this fraction of a seed's distance at {last_step}",
                     value=f"{normalised_first:.2f}", threshold=f"between {S2_LOW} and {S2_HIGH}",
                     verdict=verdict_word(S2_LOW <= normalised_first <= S2_HIGH)))

    noise_floor = max(control_distance, PRECISION)
    first_distance = equal_horizon_distances[0]
    commit_threshold = S3_COMMIT_FRACTION * first_distance
    commit_step = float("inf")
    for spawn_step, distance in zip(spawn_steps[1:], equal_horizon_distances[1:]):
        if distance <= commit_threshold:
            commit_step = spawn_step
            break
    scorable = first_distance >= S3_MIN_FLOOR_MULTIPLE * noise_floor
    verdict = "NOT SCORABLE"
    if scorable:
        verdict = verdict_word(commit_step >= S3_MIN_COMMIT_STEP)
    rows.append(dict(id="S3", test="commit step k* (first copy at most half as far as the step-0 copy, equal horizon) is after 256",
                     value=f"k* = {commit_step} (half of the step-0 copy's {first_distance:.3f} = {commit_threshold:.3f}; noise floor {noise_floor:.3f})",
                     threshold=f">= {S3_MIN_COMMIT_STEP}, and step-0 copy >= {S3_MIN_FLOOR_MULTIPLE:.0f} x floor", verdict=verdict))

    spawn_512 = 512
    if spawn_512 in spawn_steps:
        target_step = min(spawn_512 + horizon, last_step)
        block_2 = attention_distance(table, spawn_512, "new", target_step, blocks=[2])
        later_blocks = attention_distance(table, spawn_512, "new", target_step, blocks=LATER_ATTENTION_BLOCKS)
        rows.append(dict(id="S4", test="the previous-token block (attention 2) has committed more than blocks 3-5 by step 512",
                         value=f"block 2 {block_2:.3f} vs blocks 3-5 {later_blocks:.3f}", threshold="block 2 < blocks 3-5",
                         verdict=verdict_word(block_2 < later_blocks)))

    spreads = []
    for spawn_step, distance in zip(spawn_steps, equal_horizon_distances):
        target_step = min(spawn_step + horizon, last_step)
        repeat_distance = attention_distance(table, spawn_step, "new", target_step, repeat=1)
        if not np.isnan(repeat_distance):
            spreads.append(f"k={spawn_step}: {distance:.3f} and {repeat_distance:.3f} (apart {abs(distance - repeat_distance):.3f})")
    if len(spreads) > 0:
        gaps = np.abs(np.diff(equal_horizon_distances))
        rows.append(dict(id="info", test="two independent reshuffles of the same copy, equal horizon (not scored)",
                         value="; ".join(spreads) + f"; smallest step between neighbouring k in S1: {float(gaps.min()):.3f}",
                         threshold="a difference between two k is only meaningful if it is larger than 'apart'", verdict="-"))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spawn-dir", required=True)
    parser.add_argument("--reference", default="spawn_seed_reference_70m.csv")
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    os.makedirs(arguments.out, exist_ok=True)
    table = distance_table(arguments.spawn_dir)
    table.to_csv(os.path.join(arguments.out, "spawn_distances.csv"), index=False)
    reference = pd.read_csv(arguments.reference)
    card = score(table, reference)
    card.to_csv(os.path.join(arguments.out, "scorecard_S.csv"), index=False)
    print(f"{len(table)} distances")
    print(card.to_string(index=False))


if __name__ == "__main__":
    main()
