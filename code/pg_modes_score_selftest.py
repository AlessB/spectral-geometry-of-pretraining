"""Planted self-test for pg_modes_score.py (27 Nov 2026). Three worlds with known answers.

World 1, decoupling clock: every seed collapses 25,000 steps after its decoupling step.
    Expected: D1 PASS, D2 PASS, D3 PASS, D4 FAIL (the onsets spread like the decoupling steps; the lags do not spread).
World 2, schedule clock: every seed collapses at 90,000 +- 2,000 steps whatever its decoupling step.
    Expected: D1 FAIL, D4 PASS.
World 3, no collapse: the mode count stays flat. Expected: every onset censored at 132,000.
The file reader is tested on small fake .jac.npz files with known gains.
"""
import os
import tempfile

import numpy as np
import pandas as pd

import pg_modes_score as scorer

STEPS = list(range(30000, 130001, 2000))


def planted_curve(onset_step, random_generator):
    counts = []
    for step in STEPS:
        noise = random_generator.normal(0.0, 0.3)
        value = 18.0 + noise
        if onset_step is not None and step >= onset_step:
            steps_since_onset = step - onset_step
            value = 13.0 - steps_since_onset / 10000.0 + noise
        counts.append(value)
    return counts


def planted_table(onset_by_seed, seed_number):
    random_generator = np.random.default_rng(seed_number)
    rows = []
    for label, onset in onset_by_seed.items():
        counts = planted_curve(onset, random_generator)
        for step, count in zip(STEPS, counts):
            rows.append(dict(size="70m", label=label, step=step, n_modes=count, top_gain=1.0))
    return pd.DataFrame(rows)


def verdicts(scorecard):
    return dict(zip(scorecard.id, scorecard.verdict))


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("ok  ", message)


def main():
    decoupling = scorer.DECOUPLING_STEP_BY_SEED

    onsets_world_1 = {}
    for label, step in decoupling.items():
        onsets_world_1[label] = step + 26000
    scorecard_1, seeds_1 = scorer.score(planted_table(onsets_world_1, 1), decoupling)
    verdicts_1 = verdicts(scorecard_1)
    print(seeds_1[["label", "decoupling", "onset", "lag"]].to_string(index=False))
    check(verdicts_1["Q0"] == "PASS", "world 1: quality gate passes")
    check(verdicts_1["D1"] == "PASS", "world 1: D1 passes")
    check(verdicts_1["D2"] == "PASS", "world 1: D2 passes")
    check(verdicts_1["D3"] == "PASS", "world 1: D3 passes")
    check(verdicts_1["D4"] == "FAIL", "world 1: D4 fails")
    check(all(abs(seeds_1.onset - seeds_1.decoupling - 26000) <= 2000), "world 1: onsets found within one measurement")

    schedule_offsets = [-2000, 0, 2000, 0, -2000, 2000, 0]
    onsets_world_2 = {}
    for label, offset in zip(sorted(decoupling), schedule_offsets):
        onsets_world_2[label] = 90000 + offset
    scorecard_2, seeds_2 = scorer.score(planted_table(onsets_world_2, 2), decoupling)
    verdicts_2 = verdicts(scorecard_2)
    check(verdicts_2["D1"] == "FAIL", "world 2: D1 fails")
    check(verdicts_2["D4"] == "PASS", "world 2: D4 passes")

    onsets_world_3 = {}
    for label in decoupling:
        onsets_world_3[label] = None
    scorecard_3, seeds_3 = scorer.score(planted_table(onsets_world_3, 3), decoupling)
    check(bool(seeds_3.censored.all()), "world 3: every onset censored")
    check(bool((seeds_3.onset == scorer.CENSORED_ONSET_STEP).all()), "world 3: censored onsets set to 132,000")

    known_gains = np.array([4.0, 2.0, 2.0, 1.0])
    expected_count = (16 + 4 + 4 + 1) ** 2 / (256 + 16 + 16 + 1)
    check(abs(scorer.participation_ratio_of_squared_gains(known_gains) - expected_count) < 1e-9, "participation ratio formula")
    check(abs(scorer.participation_ratio_of_squared_gains(3 * known_gains) - expected_count) < 1e-9, "unchanged by rescaling")

    with tempfile.TemporaryDirectory() as folder:
        for step in (30000, 32000):
            path = os.path.join(folder, f"pythia-70m_seed3_step{step:06d}.jac.npz")
            np.savez(path, L=6, win_0_6_S=known_gains)
        np.savez(os.path.join(folder, "_probe.npz"), x=np.zeros(2))
        table = scorer.read_mode_counts(folder)
        check(len(table) == 2, "reader finds the two mode files and skips the probe file")
        check(bool(np.allclose(table.n_modes.values, expected_count)), "reader computes the mode count")
    print("SELFTEST OK")


if __name__ == "__main__":
    main()
