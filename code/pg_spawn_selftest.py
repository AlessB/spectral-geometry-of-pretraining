"""Self-test for pg_spawn.py and pg_spawn_score.py (27 Nov 2026).

Part 1 (no training): learning-rate schedule against hand values, row orders, planted scorer worlds.
Part 2 (needs a finished tiny run in --tiny-out): a same-order child must end with exactly the parent's weights on the
CPU (deterministic), and a new-order child must not.

  python pg_spawn_selftest.py                       # part 1
  python pg_spawn_selftest.py --tiny-out /tmp/sp    # parts 1 and 2
"""
import argparse
import math
import os
import types

import numpy as np
import pandas as pd
import torch

import pg_spawn as spawn
import pg_spawn_score as scorer


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("ok  ", message)


def part_schedule():
    first = spawn.learning_rate_of_update(1)
    check(abs(first - 1e-3 / 1430) < 1e-15, "update 1 uses 0.001 * 1 / 1430 (max(1, 0) in AnnealingLR)")
    check(abs(spawn.learning_rate_of_update(716) - 1e-3 * 715 / 1430) < 1e-15, "update 716 is half-way through warm-up")
    check(abs(spawn.learning_rate_of_update(1431) - 1e-3) < 1e-15, "update 1431 reaches the peak rate")
    after = spawn.learning_rate_of_update(2000)
    expected = 1e-4 + 0.9e-3 / 2 * (math.cos(math.pi * (1999 - 1430) / (143000 - 1430)) + 1)
    check(abs(after - expected) < 1e-15, f"update 2000 follows the cosine ({after:.6e})")
    check(abs(spawn.learning_rate_of_update(143001) - 1e-4) < 1e-15, "the last update reaches min_lr")
    check(abs(spawn.learning_rate_of_update(200000) - 1e-4) < 1e-15, "after the decay span the rate stays at min_lr")


def part_orders():
    arguments = types.SimpleNamespace(tiny=True, step_seqs=8)
    horizon = spawn.TINY_EQUAL_HORIZON
    parent_order = spawn.row_order(arguments, 0, True)
    same_order = spawn.row_order(arguments, 8, True)
    new_order = spawn.row_order(arguments, 8, False)
    data = np.arange(spawn.TINY_LAST_STEP * 8 * 3).reshape(-1, 3)
    for step in range(8, spawn.TINY_LAST_STEP):
        parent_rows = spawn.rows_for_step(data, parent_order, 0, step, 8)
        same_rows = spawn.rows_for_step(data, same_order, 8, step, 8)
        if not np.array_equal(parent_rows, same_rows):
            raise AssertionError(f"same-order rows differ at step {step}")
    print("ok   a same-order child sees exactly the parent's rows at every step")
    check(sorted(new_order.tolist()) == sorted(same_order.tolist()), "a new-order child sees the same rows, in another order")
    check(not np.array_equal(new_order, same_order), "the new order is really new")
    check(np.array_equal(new_order, spawn.row_order(arguments, 8, False)), "the new order is fixed (reproducible)")
    check(not np.array_equal(spawn.row_order(arguments, 4, False)[-8:], new_order[-8:]), "each spawn step has its own order")
    for spawn_step in spawn.TINY_SPAWN_STEPS:
        child_order = spawn.row_order(arguments, spawn_step, False)
        original = spawn.row_order(arguments, spawn_step, True)
        window_rows = min(horizon * 8, len(original))
        if sorted(child_order[:window_rows].tolist()) != original[:window_rows].tolist():
            raise AssertionError(f"spawn {spawn_step}: rows seen by step k + horizon differ from the parent's")
        if window_rows < len(original) and np.array_equal(child_order[window_rows:], original[window_rows:]):
            raise AssertionError(f"spawn {spawn_step}: the rows after the horizon were not reshuffled")
    print("ok   at k + horizon every child has seen exactly the parent's rows (reshuffled inside the window only)")
    repeat_order = spawn.row_order(arguments, 8, False, 1)
    check(sorted(repeat_order.tolist()) == sorted(new_order.tolist()) and not np.array_equal(repeat_order, new_order),
          "the repeat reshuffle has the same rows in yet another order")
    check(spawn.folder_name_of("child", 8, False, 1) == "child_000008_new_r1" and spawn.folder_name_of("child", 8, False, 0) == "child_000008_new"
          and spawn.folder_name_of("child", 8, True, 0) == "child_000008_same", "folder names: new, new_r1, same")


def planted_table(distance_of, control_distance=0.03, late_control_distance=None, repeat_shift=None):
    rows = []
    for spawn_step in scorer.SPAWN_STEPS:
        for step in sorted({min(spawn_step + scorer.EQUAL_HORIZON, scorer.LAST_STEP), scorer.LAST_STEP}):
            for layer in range(6):
                rows.append(dict(spawn=spawn_step, order="new", repeat=0, step=step, comp="attn", layer=layer,
                                 distance=distance_of(spawn_step, layer)))
                if repeat_shift is not None and spawn_step in (0, 512):
                    rows.append(dict(spawn=spawn_step, order="new", repeat=1, step=step, comp="attn", layer=layer,
                                     distance=distance_of(spawn_step, layer) + repeat_shift))
    for layer in range(6):
        rows.append(dict(spawn=scorer.CONTROL_SPAWN_STEP, order="same", repeat=0, step=scorer.CONTROL_SPAWN_STEP + scorer.EQUAL_HORIZON,
                         comp="attn", layer=layer, distance=control_distance))
        rows.append(dict(spawn=scorer.CONTROL_SPAWN_STEP, order="new", repeat=0, step=scorer.CONTROL_SPAWN_STEP + scorer.EQUAL_HORIZON,
                         comp="attn", layer=layer, distance=distance_of(scorer.CONTROL_SPAWN_STEP, layer)))
        if late_control_distance is not None:
            rows.append(dict(spawn=scorer.LATE_CONTROL_SPAWN_STEP, order="same", repeat=0, step=scorer.LAST_STEP,
                             comp="attn", layer=layer, distance=late_control_distance))
    return pd.DataFrame(rows).drop_duplicates(subset=["spawn", "order", "repeat", "step", "comp", "layer"])


def part_scorer():
    reference_rows = []
    for layer in range(6):
        reference_rows.append(dict(step=2000, comp="attn", layer=layer, A8=0.54))
    reference = pd.DataFrame(reference_rows)
    commit_late = {0: 0.30, 64: 0.25, 256: 0.18, 512: 0.10, 1000: 0.05}

    def world_commit_late(spawn_step, layer):
        if spawn_step == 512 and layer == 2:
            return 0.04
        return commit_late[spawn_step]

    card = scorer.score(planted_table(world_commit_late, late_control_distance=0.04, repeat_shift=0.02), reference)
    verdicts = dict(zip(card.id, card.verdict))
    print(card.to_string(index=False))
    check(verdicts["S0"] == "PASS", "planted world: S0 passes (control 0.03 vs the matched copy 0.25)")
    check(verdicts["S0b"] == "FAIL", "planted world: S0b fails (late control 0.04 vs 0.05)")
    check(verdicts["S1"] == "PASS", "planted world: S1 passes (distances fall with k)")
    check(verdicts["S2"] == "PASS", "planted world: S2 passes (0.30 / 0.46 = 0.65)")
    check(verdicts["S3"] == "PASS", "planted world: S3 passes (k* = 512: 0.09 <= half of 0.30)")
    check(verdicts["S4"] == "PASS", "planted world: S4 passes (block 2 lower at 512)")
    check("info" in verdicts, "planted world: the repeat reshuffles are reported")
    card_plain = scorer.score(planted_table(world_commit_late), reference)
    check("S0b" not in set(card_plain.id) and "info" not in set(card_plain.id), "without the extra runs, S0b and the repeat line are left out")

    def world_no_commit(spawn_step, layer):
        return 0.30

    card_flat = scorer.score(planted_table(world_no_commit), reference)
    verdicts_flat = dict(zip(card_flat.id, card_flat.verdict))
    check(verdicts_flat["S1"] == "FAIL", "flat world: S1 fails")
    check(verdicts_flat["S4"] == "FAIL", "flat world: S4 fails")
    check(verdicts_flat["S3"] == "PASS", "flat world: S3 passes (no copy ever commits)")

    def world_commit_early(spawn_step, layer):
        return {0: 0.30, 64: 0.05, 256: 0.04, 512: 0.04, 1000: 0.03}[spawn_step]

    card_early = scorer.score(planted_table(world_commit_early), reference)
    verdicts_early = dict(zip(card_early.id, card_early.verdict))
    check(verdicts_early["S3"] == "FAIL", "early-commit world: S3 fails (k* = 64)")

    card_silent = scorer.score(planted_table(world_commit_late, control_distance=0.0005), reference)
    verdicts_silent = dict(zip(card_silent.id, card_silent.verdict))
    check(verdicts_silent["S3"] == "PASS", "silent-GPU world (control 0.0005): S3 is still decided by the copies (k* = 512), not by the floor")

    card_noisy = scorer.score(planted_table(world_commit_late, control_distance=0.20), reference)
    verdicts_noisy = dict(zip(card_noisy.id, card_noisy.verdict))
    check(verdicts_noisy["S0"] == "FAIL" and verdicts_noisy["S3"] == "NOT SCORABLE",
          "noisy-GPU world (control 0.20): S0 fails and S3 is not scorable")


def part_tiny_run(folder):
    parent = torch.load(os.path.join(folder, "resume_parent.pt"), map_location="cpu", weights_only=False)
    same = torch.load(os.path.join(folder, "resume_child_000008_same.pt"), map_location="cpu", weights_only=False)
    new = torch.load(os.path.join(folder, "resume_child_000008_new.pt"), map_location="cpu", weights_only=False)
    check(parent["step"] == same["step"] == new["step"] == spawn.TINY_LAST_STEP, "all three runs reached the last step")
    largest_same = max(float((parent["model"][key].float() - same["model"][key].float()).abs().max()) for key in parent["model"])
    largest_new = max(float((parent["model"][key].float() - new["model"][key].float()).abs().max()) for key in parent["model"])
    check(largest_same == 0.0, f"same-order child = parent exactly on the CPU (largest difference {largest_same})")
    check(largest_new > 0.0, f"new-order child differs from the parent (largest difference {largest_new:.2e})")
    table = scorer.distance_table(folder)
    check(len(table) > 0, f"the scorer reads the tiny run ({len(table)} distances)")
    same_distances = table[table.order == "same"].distance
    # the agreement of a checkpoint with itself is 1 to within about 0.001 (float16 modes), so 0.002 is the tolerance
    check(float(same_distances.abs().max()) < 2e-3, f"same-order child: geometry distance 0 at every measured step (largest {float(same_distances.abs().max()):.4f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny-out", default="")
    arguments = parser.parse_args()
    part_schedule()
    part_orders()
    part_scorer()
    if arguments.tiny_out:
        part_tiny_run(arguments.tiny_out)
    print("SPAWN SELFTEST OK")


if __name__ == "__main__":
    main()
