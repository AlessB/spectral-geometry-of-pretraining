"""Self-test for pg_valley.py (29 Nov 2026). No download: tiny random models stand in for the checkpoints.

Part 1: barrier arithmetic, part-only interpolation, the initial-weights distance, planted scorer worlds.
Part 2: the whole pipeline (check, run, score) on a tiny fake store; the self-pair barrier must be 0 and the
        initial-weights check must tell shared from new initial weights.

  python pg_valley_selftest.py
"""
import json
import os
import tempfile
import types

import numpy as np
import pandas as pd
import torch

import pg_valley as valley
import pg_zoom


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("ok  ", message)


def part_arithmetic():
    check(abs(valley.barrier_of([2.9, 3.0, 3.6, 3.1, 3.1]) - 0.6) < 1e-9, "barrier example: 3.6 - 3.0 = 0.6")
    check(valley.barrier_of([3.0, 2.9, 2.8, 2.9, 3.0]) == 0.0, "a dip below both ends is barrier 0")
    weights_a = {"layers.0.attention.w": torch.tensor([1.0, 3.0]), "layers.0.mlp.w": torch.tensor([0.0]), "embed": torch.tensor([2.0]), "mask": torch.tensor([1])}
    weights_b = {"layers.0.attention.w": torch.tensor([3.0, 1.0]), "layers.0.mlp.w": torch.tensor([4.0]), "embed": torch.tensor([6.0]), "mask": torch.tensor([1])}
    mixed = valley.interpolated(weights_a, weights_b, 0.5)
    check(mixed["layers.0.attention.w"].tolist() == [2.0, 2.0] and mixed["embed"].tolist() == [4.0], "theta(0.5) of (1,3) and (3,1) is (2,2)")
    only_mlp = valley.interpolated(weights_a, weights_b, 0.5, only_part="mlp")
    check(only_mlp["layers.0.mlp.w"].tolist() == [2.0] and only_mlp["layers.0.attention.w"].tolist() == [1.0, 3.0] and only_mlp["embed"].tolist() == [2.0],
          "part-only interpolation moves that part and leaves the others at run A")
    matrix_a = {"w": torch.tensor([[3.0, 0.0], [0.0, 4.0]]), "bias": torch.tensor([1.0, 1.0])}
    matrix_b = {"w": torch.tensor([[0.0, 0.0], [0.0, 0.0]]), "bias": torch.tensor([9.0, 9.0])}
    check(valley.relative_distance(matrix_a, matrix_a) == 0.0, "relative distance of a checkpoint to itself is 0")
    check(abs(valley.relative_distance(matrix_a, matrix_b) - 1.0) < 1e-9, "relative distance uses the matrices only (5 / 5 = 1; the bias is ignored)")


def planted_barriers(same_init_by_step, new_init, small_70m, self_barrier=0.0):
    rows = []
    for step in valley.STEPS_160M:
        rows.append(dict(size="160m", step=step, run_a="seed0", run_b="seed0", kind="self", barrier=self_barrier, loss_a=3.0, loss_b=3.0))
        for run_a, run_b, kind in valley.pairs_160m():
            value = new_init
            if kind == "same_init":
                value = same_init_by_step[step]
            rows.append(dict(size="160m", step=step, run_a=run_a, run_b=run_b, kind=kind, barrier=value, loss_a=3.0, loss_b=3.1))
    for run_a, run_b, kind in valley.pairs_70m():
        rows.append(dict(size="70m", step=valley.STEP_70M, run_a=run_a, run_b=run_b, kind=kind, barrier=small_70m, loss_a=3.5, loss_b=3.5))
    return pd.DataFrame(rows)


def part_scorer():
    init_check = pd.DataFrame([dict(run="data-seed1", relative_distance_to_seed0_at_step0=0.0),
                               dict(run="weight-seed1c", relative_distance_to_seed0_at_step0=1.41),
                               dict(run="seed1", relative_distance_to_seed0_at_step0=1.41)])
    leaving = dict(zip(valley.STEPS_160M, [0.0, 0.01, 0.03, 0.08, 0.3, 0.8, 1.2, 1.5]))
    card = valley.score(planted_barriers(leaving, 2.0, 1.0), init_check)
    verdicts = dict(zip(card.id, card.verdict))
    print(card.to_string(index=False))
    for row in ("V0", "V0c", "V0b", "V1", "V2", "V3", "V4", "V5", "V6"):
        check(verdicts[row] == "PASS", f"world 'leaves the valley at 33,000': {row} passes")
    staying = dict(zip(valley.STEPS_160M, [0.0] * 8))
    card_staying = valley.score(planted_barriers(staying, 2.0, 1.0), init_check)
    verdicts_staying = dict(zip(card_staying.id, card_staying.verdict))
    check(verdicts_staying["V3"] == "FAIL" and verdicts_staying["V6"] == "FAIL" and verdicts_staying["V1"] == "PASS",
          "world 'one valley to the end': V1 passes, V3 and V6 fail")
    apart = dict(zip(valley.STEPS_160M, [2.0] * 8))
    card_apart = valley.score(planted_barriers(apart, 2.0, 0.0), init_check)
    verdicts_apart = dict(zip(card_apart.id, card_apart.verdict))
    check(verdicts_apart["V1"] == "FAIL" and verdicts_apart["V2"] == "FAIL" and verdicts_apart["V4"] == "FAIL",
          "world 'apart from the start, 70M seeds connected': V1, V2, V4 fail")
    wrong_init = pd.DataFrame([dict(run="data-seed1", relative_distance_to_seed0_at_step0=1.41),
                               dict(run="weight-seed1c", relative_distance_to_seed0_at_step0=1.41)])
    card_wrong = valley.score(planted_barriers(leaving, 2.0, 1.0, self_barrier=0.01), wrong_init)
    verdicts_wrong = dict(zip(card_wrong.id, card_wrong.verdict))
    check(verdicts_wrong["V0"] == "FAIL" and verdicts_wrong["V0b"] == "FAIL", "broken instrument: V0 and V0b fail")


def save_tiny_checkpoint(folder, model):
    from safetensors.torch import save_file
    os.makedirs(folder, exist_ok=True)
    model.config.to_json_file(os.path.join(folder, "config.json"))
    state = {}
    for key, value in model.state_dict().items():
        state[key] = value.contiguous()
    save_file(state, os.path.join(folder, "model.safetensors"))


def part_pipeline():
    store = tempfile.mkdtemp(prefix="valley_store_")
    out = tempfile.mkdtemp(prefix="valley_out_")
    valley.STEPS_160M = [2000, 143000]
    tiny_seed_of = {"seed0": 0, "seed1": 1, "seed2": 2, "seed3": 3, "weight-seed1c": 4, "weight-seed2c": 5}
    for size, label, repository, step in valley.wanted_checkpoints():
        seed = tiny_seed_of.get(label, 0)
        model = pg_zoom.tiny_model(seed).float()
        if label.startswith("data-seed") and step > 0:
            generator = torch.Generator().manual_seed(100 + int(label[-1]) + step)
            for parameter in model.parameters():
                parameter.data += 0.01 * torch.randn(parameter.shape, generator=generator)
        save_tiny_checkpoint(valley.checkpoint_folder(store, size, label, step), model)
    probe_path = os.path.join(out, "tiny_probe.npy")
    np.save(probe_path, np.random.default_rng(0).integers(0, 2000, size=(1024, 256)))
    valley.PROBE_SEQUENCES = 8
    valley.SANE_MAX_END_LOSS = 100.0
    arguments = types.SimpleNamespace(store=store, out=out, probe=probe_path, batch=4)
    valley.command_check(arguments)
    folder = valley.checkpoint_folder(store, "70m", "seed1", valley.STEP_70M)
    probe_tokens = np.load(probe_path)[:8]
    direct = valley.probe_loss(pg_zoom.tiny_model(1).float(), probe_tokens, "cpu", 4)
    reloaded_model = valley.load_model(folder)
    through_pipeline = valley.loss_of_weights(reloaded_model, valley.float_weights(valley.load_weights(folder)), probe_tokens, "cpu", 4)
    check(abs(direct - through_pipeline) < 1e-5, f"pipeline: a saved model scores the same loss after loading ({direct:.5f} vs {through_pipeline:.5f})")
    init_check = pd.read_csv(os.path.join(out, "valley_init_check.csv"))
    data_rows = init_check[init_check.run.str.startswith("data-seed")]
    other_rows = init_check[~init_check.run.str.startswith("data-seed")]
    check(float(data_rows.relative_distance_to_seed0_at_step0.max()) == 0.0, "pipeline: data-seed stand-ins share seed 0's initial weights exactly")
    check(float(other_rows.relative_distance_to_seed0_at_step0.min()) > 1.0, f"pipeline: new-init stand-ins are far (smallest {float(other_rows.relative_distance_to_seed0_at_step0.min()):.2f})")
    valley.command_run(arguments)
    rows_first = len(pd.read_csv(os.path.join(out, "valley_losses.csv")))
    valley.command_run(arguments)
    check(len(pd.read_csv(os.path.join(out, "valley_losses.csv"))) == rows_first, "pipeline: a second run adds nothing (resumable)")
    valley.command_score(arguments)
    card = pd.read_csv(os.path.join(out, "scorecard_V.csv"))
    verdicts = dict(zip(card.id, card.verdict))
    check(verdicts["V0"] == "PASS" and verdicts["V0b"] == "PASS", "pipeline: both instrument rows pass on the stand-ins")
    barriers = pd.read_csv(os.path.join(out, "valley_barriers.csv"))
    expected_pairs = len(valley.pairs_70m()) + 1 + 2 * (len(valley.pairs_160m()) + 1)
    check(len(barriers) == expected_pairs, f"pipeline: {expected_pairs} pair-steps measured")
    check(os.path.exists(os.path.join(out, "valley_part_barriers.csv")), "pipeline: part barriers written")


def main():
    part_arithmetic()
    part_scorer()
    part_pipeline()
    print("VALLEY SELFTEST OK")


if __name__ == "__main__":
    main()
