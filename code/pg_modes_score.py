"""v8 step D scorer (27 Nov 2026). Does the whole-depth mode collapse of Pythia-70M follow the O_8 decoupling?

Registered before any step D data existed: predictions/mode-collapse-timing.md. The thresholds below are copied
from that file and must not be changed after the run.

Quantities (every vector is a column vector).
  S                  singular values ("gains") of the mean whole-depth Jacobian win_0_L, measured by pg_jac.collect_jac
  mode count         participation ratio of the squared gains: (sum_i S_i^2)^2 / sum_i S_i^4
                     (same formula as pg_timeline.jac_scalars, quantity n_modes; unchanged by a uniform rescaling of S)
  baseline           median mode count over the steps 30,000 to 40,000 of one seed
  collapse onset     first step at or after 30,000 where the mode count is below COLLAPSE_FRACTION x baseline for
                     CONSECUTIVE_POINTS measurements in a row (measurements every 2,000 steps)
  decoupling step    first step at or after 30,000 where O_8 of the final stream is below 0.7 (step A, registered values)
  lag                collapse onset minus decoupling step

Rows.
  Q0  data quality gate (not a prediction)
  D1  decoupling clock: Spearman rank correlation between decoupling step and onset over seeds 3-9 >= 0.71
  D2  order: onset later than decoupling in >= 6 of 7 seeds
  D3  lag: lag between 10,000 and 45,000 steps in >= 5 of 7 seeds
  D4  schedule clock (rival of D1): standard deviation of the onsets across seeds < standard deviation of the lags

Usage:
  python pg_modes_score.py --modes /workspace/pg/modes --out /workspace/pg/modes_res

Spearman correlation and the participation ratio are standard; scipy.stats.spearmanr (BSD licence) does the ranking.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

COLLAPSE_FRACTION = 0.8
CONSECUTIVE_POINTS = 3
BASELINE_FIRST_STEP = 30000
BASELINE_LAST_STEP = 40000
CENSORED_ONSET_STEP = 132000
MAX_BASELINE_SPREAD = 1.0
MIN_BASELINE_MEDIAN = 12.0
D1_MIN_SPEARMAN = 0.71
D2_MIN_SEEDS = 6
D3_LAG_LOW = 10000
D3_LAG_HIGH = 45000
D3_MIN_SEEDS = 5
# Step A (scorecard_A.csv, row A1-a): first step with O_8 of the final stream below 0.7, 70M seeds 3-9
DECOUPLING_STEP_BY_SEED = {"seed3": 78000, "seed4": 44000, "seed5": 61000, "seed6": 64000,
                           "seed7": 62000, "seed8": 49000, "seed9": 59000}
FILE_NAME_PATTERN = re.compile(r"pythia-(?P<size>[0-9a-z.]+)_(?P<label>[a-z0-9-]+)_step(?P<step>[0-9]+)\.jac\.npz$")


def participation_ratio_of_squared_gains(gains):
    gains_float = np.asarray(gains, dtype=np.float64)
    squared_gains = gains_float ** 2
    numerator = squared_gains.sum() ** 2
    denominator = (squared_gains ** 2).sum()
    return float(numerator / denominator)


def read_mode_counts(modes_folder):
    rows = []
    paths = sorted(glob.glob(os.path.join(modes_folder, "*.jac.npz")))
    for path in paths:
        match = FILE_NAME_PATTERN.search(os.path.basename(path))
        if match is None:
            continue
        archive = np.load(path)
        number_of_blocks = int(archive["L"])
        whole_depth_key = f"win_0_{number_of_blocks}_S"
        if whole_depth_key not in archive.files:
            continue
        mode_count = participation_ratio_of_squared_gains(archive[whole_depth_key])
        top_gain = float(archive[whole_depth_key][0])
        row = dict(size=match.group("size"), label=match.group("label"), step=int(match.group("step")),
                   n_modes=mode_count, top_gain=top_gain)
        rows.append(row)
    return pd.DataFrame(rows, columns=["size", "label", "step", "n_modes", "top_gain"])


def collapse_onset_for_seed(steps, mode_counts):
    """Returns (baseline median, baseline standard deviation, onset step or None)."""
    order = np.argsort(steps)
    sorted_steps = np.asarray(steps)[order]
    sorted_counts = np.asarray(mode_counts, dtype=np.float64)[order]
    in_baseline = (sorted_steps >= BASELINE_FIRST_STEP) & (sorted_steps <= BASELINE_LAST_STEP)
    baseline_values = sorted_counts[in_baseline]
    if len(baseline_values) == 0:
        return float("nan"), float("nan"), None
    baseline_median = float(np.median(baseline_values))
    baseline_spread = float(np.std(baseline_values))
    threshold = COLLAPSE_FRACTION * baseline_median
    is_below = sorted_counts < threshold
    is_candidate = sorted_steps >= BASELINE_FIRST_STEP
    for index in range(len(sorted_steps) - CONSECUTIVE_POINTS + 1):
        window_below = is_below[index:index + CONSECUTIVE_POINTS]
        if is_candidate[index] and window_below.all():
            return baseline_median, baseline_spread, int(sorted_steps[index])
    return baseline_median, baseline_spread, None


def score(mode_table, decoupling_step_by_seed):
    seed_rows = []
    for label in sorted(decoupling_step_by_seed):
        seed_table = mode_table[mode_table.label == label]
        baseline_median, baseline_spread, onset = collapse_onset_for_seed(seed_table.step.values, seed_table.n_modes.values)
        censored = onset is None
        onset_used = onset
        if censored:
            onset_used = CENSORED_ONSET_STEP
        lag = onset_used - decoupling_step_by_seed[label]
        seed_rows.append(dict(label=label, decoupling=decoupling_step_by_seed[label], onset=onset_used, censored=censored,
                              lag=lag, baseline_median=baseline_median, baseline_spread=baseline_spread,
                              n_measurements=len(seed_table)))
    seeds = pd.DataFrame(seed_rows)
    number_of_seeds = len(seeds)
    rows = []

    expected_measurements = len(range(30000, 130001, 2000))
    complete_seeds = int((seeds.n_measurements >= expected_measurements).sum())
    quiet_seeds = int(((seeds.baseline_spread <= MAX_BASELINE_SPREAD) & (seeds.baseline_median >= MIN_BASELINE_MEDIAN)).sum())
    gate_passed = complete_seeds >= 6 and quiet_seeds >= 6
    rows.append(dict(id="Q0", test="quality gate: all 51 measurements and a quiet baseline (SD <= 1.0, median >= 12)",
                     value=f"{complete_seeds} complete, {quiet_seeds} quiet of {number_of_seeds}",
                     threshold=">= 6 of 7 each", verdict=verdict_word(gate_passed)))

    correlation = float("nan")
    if number_of_seeds >= 3:
        correlation = float(spearmanr(seeds.decoupling.values, seeds.onset.values).correlation)
    d1_passed = bool(np.isfinite(correlation) and correlation >= D1_MIN_SPEARMAN)
    rows.append(dict(id="D1", test="decoupling clock: Spearman rank correlation of decoupling step and collapse onset",
                     value=f"{correlation:.2f}", threshold=f">= {D1_MIN_SPEARMAN}", verdict=verdict_word(d1_passed)))

    later_count = int((seeds.onset > seeds.decoupling).sum())
    d2_passed = later_count >= D2_MIN_SEEDS
    rows.append(dict(id="D2", test="order: collapse onset later than decoupling", value=f"{later_count} of {number_of_seeds}",
                     threshold=f">= {D2_MIN_SEEDS} of 7", verdict=verdict_word(d2_passed)))

    in_window = (seeds.lag >= D3_LAG_LOW) & (seeds.lag <= D3_LAG_HIGH)
    in_window_count = int(in_window.sum())
    d3_passed = in_window_count >= D3_MIN_SEEDS
    rows.append(dict(id="D3", test=f"lag between {D3_LAG_LOW} and {D3_LAG_HIGH} steps", value=f"{in_window_count} of {number_of_seeds}",
                     threshold=f">= {D3_MIN_SEEDS} of 7", verdict=verdict_word(d3_passed)))

    onset_spread = float(np.std(seeds.onset.values, ddof=1))
    lag_spread = float(np.std(seeds.lag.values, ddof=1))
    d4_passed = onset_spread < lag_spread
    rows.append(dict(id="D4", test="schedule clock (rival of D1): SD of onsets below SD of lags",
                     value=f"SD onset {onset_spread:.0f}, SD lag {lag_spread:.0f}", threshold="SD onset < SD lag",
                     verdict=verdict_word(d4_passed)))
    return pd.DataFrame(rows), seeds


def verdict_word(passed):
    if passed:
        return "PASS"
    return "FAIL"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", required=True, help="folder with pythia-70m_seedN_stepNNNNNN.jac.npz files")
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    os.makedirs(arguments.out, exist_ok=True)
    mode_table = read_mode_counts(arguments.modes)
    mode_table = mode_table[mode_table["size"] == "70m"]
    mode_table.to_csv(os.path.join(arguments.out, "modes_table.csv"), index=False)
    scorecard, seeds = score(mode_table, DECOUPLING_STEP_BY_SEED)
    scorecard.to_csv(os.path.join(arguments.out, "scorecard_D.csv"), index=False)
    seeds.to_csv(os.path.join(arguments.out, "modes_seeds.csv"), index=False)
    print(f"{len(mode_table)} mode files read")
    print(seeds.to_string(index=False))
    print(scorecard.to_string(index=False))
    with open(os.path.join(arguments.out, "modes_done.json"), "w") as handle:
        json.dump(dict(files=len(mode_table), rows=len(scorecard)), handle)


if __name__ == "__main__":
    main()
