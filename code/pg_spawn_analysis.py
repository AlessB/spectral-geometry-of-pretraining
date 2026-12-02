"""v9 item 3, exploratory analysis written AFTER the data (29 Nov 2026). Nothing here is a registered row.

Why it exists: the registered rows S1, S3 and S4 read the distance d at one step, and one reading turned out to
move by about +-0.03 from one measurement to the next. This script averages readings over windows instead.

Symbols.
  d            1 - A_8 between a copy and the original at the same step (0 = same geometry)
  age          steps since the copy was made
  tau          integrated learning rate since the copy was made: the sum of the learning rates of its updates
               (example: 3 updates at learning rate 0.001 give tau = 0.003)
  control      a copy with the original's data order; only GPU rounding differs
  |dloss|      |training loss of the control - training loss of the original| at one step (same batch for both)

  python pg_spawn_analysis.py --results <folder with spawn_res/ and spawn/> --reference spawn_seed_reference_70m.csv --out <folder>
"""
import argparse
import os

import numpy as np
import pandas as pd

TAU_EDGES = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3]


def run_name(row):
    name = f"k{row.spawn}_{row.order}"
    if row.repeat > 0:
        name = name + f"_r{row.repeat}"
    return name


def noise_growth(parent_log, control_log, spawn_step):
    merged = parent_log.merge(control_log, on="step", suffixes=("_parent", "_control"))
    age = (merged.step - spawn_step).to_numpy()
    difference = np.abs(merged.train_loss_parent - merged.train_loss_control).to_numpy()
    running_median = pd.Series(difference).rolling(9, center=True, min_periods=5).median().to_numpy()
    first_nonzero = int(age[difference > 0][0])
    low_age = int(age[running_median >= 2e-5][0])
    high_age = int(age[running_median >= 2e-3][0])
    selected = (age >= low_age) & (age <= high_age) & (difference > 0)
    slope = np.polyfit(age[selected], np.log(difference[selected]), 1)[0]
    plateau = float(np.median(difference[age > high_age + 50]))
    return dict(spawn=spawn_step, first_nonzero_age=first_nonzero, age_at_2e5=low_age, age_at_2e3=high_age,
                steps_per_efold=1.0 / slope, steps_per_factor_10=np.log(10) / slope, plateau_abs_dloss=plateau)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    os.makedirs(arguments.out, exist_ok=True)
    distances = pd.read_csv(os.path.join(arguments.results, "spawn_res", "spawn_distances.csv"))
    distances["run"] = [run_name(row) for row in distances.itertuples()]
    distances["age"] = distances.step - distances.spawn
    parent_log = pd.read_csv(os.path.join(arguments.results, "spawn", "log_parent.csv"))
    cumulative = np.concatenate([[0.0], np.cumsum(parent_log.lr.to_numpy())])
    distances["tau"] = cumulative[distances.step.to_numpy()] - cumulative[distances.spawn.to_numpy()]

    per_reading = distances.groupby(["run", "spawn", "order", "repeat", "comp", "step", "age", "tau"]).distance.mean().reset_index()
    per_reading.to_csv(os.path.join(arguments.out, "v9c_distance_by_step.csv"), index=False)

    attention = per_reading[per_reading.comp == "attn"]
    windows = {"age 500-1000": attention.age.between(500, 1000), "steps 1500-2000": attention.step.between(1500, 2000),
               "age 100-300": attention.age.between(100, 300)}
    window_rows = []
    for label, selected in windows.items():
        table = attention[selected].groupby("run").distance.agg(["mean", "sem", "count"]).reset_index()
        table.insert(0, "window", label)
        window_rows.append(table)
    window_table = pd.concat(window_rows)
    window_table.to_csv(os.path.join(arguments.out, "v9c_attention_window_means.csv"), index=False)
    print(window_table.round(3).to_string(index=False))

    attention = attention.assign(tau_bin=pd.cut(attention.tau, TAU_EDGES))
    collapse = attention.pivot_table(index="tau_bin", columns="run", values="distance", aggfunc="mean", observed=True)
    collapse.to_csv(os.path.join(arguments.out, "v9c_attention_by_integrated_lr.csv"))
    print(collapse.round(3).to_string())

    reference = pd.read_csv(arguments.reference)
    reference = reference[reference.step == 2000].assign(seed_d=lambda table: 1.0 - table.A8)
    end = distances[distances.step.between(1500, 2000)].groupby(["comp", "layer", "run"]).distance.mean().unstack()
    end = end.reset_index().merge(reference[["comp", "layer", "seed_d"]], on=["comp", "layer"], how="left")
    end.to_csv(os.path.join(arguments.out, "v9c_end_window_by_block.csv"), index=False)

    growth_rows = []
    for spawn_step, file_name in ((64, "log_child_000064_same.csv"), (1000, "log_child_001000_same.csv")):
        control_log = pd.read_csv(os.path.join(arguments.results, "spawn", file_name))
        growth_rows.append(noise_growth(parent_log, control_log, spawn_step))
    growth = pd.DataFrame(growth_rows)
    growth.to_csv(os.path.join(arguments.out, "v9c_rounding_noise_growth.csv"), index=False)
    print(growth.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
