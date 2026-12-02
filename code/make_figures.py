"""Figures for PAPER.md, drawn from the tables in data/.

  python code/make_figures.py        (run from the repository root; writes figures/*.png)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm
from matplotlib.colors import LogNorm

INK = "#1f2933"
QUIET = "#7b8794"
GRID = "#e4e7eb"
ACCENT = "#1f6fd1"
WARM = "#d1495b"
GREY = "#b8bfc7"
OUT = "figures"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": QUIET, "axes.labelcolor": INK,
                     "xtick.color": QUIET, "ytick.color": QUIET, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 200, "savefig.bbox": "tight"})


def save(figure, name):
    os.makedirs(OUT, exist_ok=True)
    figure.savefig(os.path.join(OUT, name), facecolor="white")
    plt.close(figure)


def step_axis(axis):
    axis.set_xscale("symlog", linthresh=1)
    axis.set_xlabel("training step")


SEED_COLOURS = ["#2a6fdb", "#e0672b", "#2f9e77", "#c23b6a", "#8a63d2", "#b58a00", "#17a2b8", "#7a8b99", "#d94f4f", "#5b7f2b"]
TRUNK = "#a9afb8"
TRUNK_LAST_STEP = 512


def centred(values):
    middle = (values.max(axis=0) + values.min(axis=0)) / 2
    half_range = (values.max(axis=0) - values.min(axis=0)).max() / 2
    return (values - middle) / half_range


def trajectory_panel(axis, table, lifted, elevation, azimuth, height, title):
    axis.set_proj_type("ortho")
    for seed_number in range(10):
        group = table[table.seed == f"s{seed_number}"].sort_values("step")
        if lifted:
            points = np.column_stack([group.px, group.py, np.log10(np.maximum(group.step, 1))])
        else:
            points = np.column_stack([group.qx, group.qy, group.qz])
        steps = group.step.to_numpy()
        colour = SEED_COLOURS[seed_number]
        shared = steps <= TRUNK_LAST_STEP
        apart = steps >= TRUNK_LAST_STEP
        axis.plot(points[shared, 0], points[shared, 1], points[shared, 2], color=TRUNK, linewidth=0.9)
        axis.plot(points[apart, 0], points[apart, 1], points[apart, 2], color=colour, linewidth=1.2)
        early = steps < TRUNK_LAST_STEP
        axis.scatter(points[early, 0], points[early, 1], points[early, 2], c=TRUNK, s=3, depthshade=False)
        axis.scatter(points[~early, 0], points[~early, 1], points[~early, 2], c=colour, s=3, depthshade=False)
        axis.scatter(points[-1, 0], points[-1, 1], points[-1, 2], c=colour, s=40, edgecolor="white", linewidth=0.8, depthshade=False)
        axis.text(points[-1, 0], points[-1, 1], points[-1, 2], f"  {seed_number}", fontsize=9, color=INK, fontweight="bold")
    axis.set_xlim(-1.05, 1.05)
    axis.set_ylim(-1.05, 1.05)
    axis.set_xticklabels([])
    axis.set_yticklabels([])
    axis.set_xlabel("PHATE 1", labelpad=-10)
    axis.set_ylabel("PHATE 2", labelpad=-10)
    if lifted:
        axis.set_zlim(0, np.log10(143000))
        axis.set_zticks([0, 1, 2, 3, 4, 5])
        axis.set_zticklabels(["1", "10", "100", "1k", "10k", "100k"])
        axis.set_zlabel("training step")
        axis.set_box_aspect((2.1, 2.1, 1.6 * height), zoom=0.95)
    else:
        axis.set_zlim(-1.05, 1.05)
        axis.set_zticklabels([])
        axis.set_zlabel("PHATE 3", labelpad=-10)
        axis.set_box_aspect((1, 1, 1), zoom=0.9)
    for side in (axis.xaxis, axis.yaxis, axis.zaxis):
        side.pane.set_facecolor("white")
        side.pane.set_edgecolor(GRID)
        side._axinfo["grid"]["color"] = GRID
    axis.view_init(elev=elevation, azim=azimuth)
    axis.set_title(title, color=INK, loc="left", fontsize=11)


def figure_trajectories_3d():
    table = pd.read_csv("data/results_v9/fig/v9_phate_final_stream_70m_wide.csv")
    flat = centred(table[["x", "y"]].to_numpy())
    solid = centred(table[["x3", "y3", "z3"]].to_numpy())
    table["px"] = flat[:, 0]
    table["py"] = flat[:, 1]
    table["qx"] = solid[:, 0]
    table["qy"] = solid[:, 1]
    table["qz"] = solid[:, 2]
    figure = plt.figure(figsize=(16.5, 5.8))
    first = figure.add_axes([0.00, 0.02, 0.30, 0.90], projection="3d")
    trajectory_panel(first, table, True, 20, -49, 1.0, "(a) 2-D PHATE map lifted by training step")
    second = figure.add_axes([0.345, 0.02, 0.31, 0.90], projection="3d")
    trajectory_panel(second, table, True, 66, -20, 1.25, "(b) the same, seen from above")
    third = figure.add_axes([0.685, 0.02, 0.31, 0.90], projection="3d")
    trajectory_panel(third, table, False, 16, -41, 1.0, "(c) 3-D PHATE map")
    save(figure, "fig1_trajectories_3d.png")


def figure_seed_agreement():
    table = pd.read_csv("data/results_v9/fig/v9_seed_agreement_by_part_70m.csv")
    figure, axis = plt.subplots(figsize=(7.0, 3.6))
    colours = {"final stream": ACCENT, "attention writes": WARM}
    offsets = {"MLP writes": 9, "attention writes": -7, "logits": -8, "stream, layers 1-6": 8}
    for part, group in table.groupby("part"):
        colour = colours.get(part, GREY)
        axis.plot(group.step, group.A, color=colour, linewidth=2.0)
        last = group.sort_values("step").iloc[-1]
        axis.annotate(part, (last.step, last.A), xytext=(6, offsets.get(part, 0)), textcoords="offset points", va="center", color=INK, fontsize=9)
    step_axis(axis)
    axis.set_xlim(0, 143000 * 12)
    axis.set_ylim(0.3, 1.0)
    axis.set_ylabel("agreement between seeds (A_8)")
    axis.set_title("Seeds agree most at step 256; the writes then part ways, the final stream does not", color=INK, loc="left", fontsize=11)
    save(figure, "fig2_seed_agreement.png")


def figure_branching_heatmap():
    pairs = pd.read_csv("data/results_v9/xseed_res/xseed_pairs.csv")
    pairs = pairs[pairs.step >= 1]
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=True)
    for axis, component, title in ((axes[0], "attn", "attention writes"), (axes[1], "mlp", "MLP writes")):
        selected = pairs[pairs.comp == component]
        grid = selected.groupby(["layer", "step"]).A8.mean().unstack("step")
        steps = grid.columns.to_numpy().astype(float)
        middle = np.sqrt(steps[:-1] * steps[1:])
        edges = np.concatenate([[steps[0] / 1.4], middle, [steps[-1] * 1.02]])
        blocks = np.arange(grid.shape[0] + 1) - 0.5
        image = axis.pcolormesh(edges, blocks, grid.to_numpy(), cmap="viridis", vmin=0.1, vmax=1.0, shading="flat")
        axis.set_xscale("log")
        axis.set_xlabel("training step")
        axis.set_title(title, color=INK, fontsize=10)
        axis.grid(False)
    axes[0].set_ylabel("block")
    bar = figure.colorbar(image, ax=axes, shrink=0.9, pad=0.02)
    bar.set_label("agreement between seeds (A_8)")
    figure.suptitle("Where seeds part ways: the middle blocks, attention first", color=INK, x=0.07, y=1.02, ha="left", fontsize=11)
    save(figure, "fig3_branching_by_block.png")


def figure_memory():
    table = pd.read_csv("data/results_v9/fig/v9_init_vs_order_memory_160m.csv")
    figure, axis = plt.subplots(figsize=(7.0, 3.6))
    styles = {"attention writes": "-", "MLP writes": "--"}
    for (part, source), group in table.groupby(["part", "source"]):
        if part not in styles:
            continue
        colour = ACCENT
        if source == "data order":
            colour = GREY
        axis.plot(group.step, group.memory, color=colour, linestyle=styles[part], linewidth=2.0)
        last = group.sort_values("step").iloc[-1]
        offset = 0
        if source == "data order" and part == "MLP writes":
            offset = 9
        if source == "data order" and part == "attention writes":
            offset = -9
        axis.annotate(f"{source}, {part}", (last.step, last.memory), xytext=(6, offset), textcoords="offset points", va="center", color=INK, fontsize=8)
    step_axis(axis)
    axis.set_xlim(0, 143000 * 40)
    axis.axhline(0, color=QUIET, linewidth=0.8)
    axis.set_ylabel("extra agreement with seed 0")
    axis.set_title("Pythia-160M remembers its initial weights, not its data order", color=INK, loc="left", fontsize=11)
    save(figure, "fig4_init_vs_order.png")


def figure_spawning():
    table = pd.read_csv("data/results_v9c/analysis/v9c_fig_control_vs_reshuffle.csv")
    figure, axis = plt.subplots(figsize=(7.0, 3.6))
    for slug, group in table.groupby("slug"):
        colour = GREY
        if group.kind.iloc[0] == "control":
            colour = ACCENT
        style = "-"
        if group.made_at.iloc[0] == 1000:
            style = "--"
        axis.plot(group.step, group.d, color=colour, linestyle=style, linewidth=2.0, marker="o", markersize=3)
        last = group.sort_values("step").iloc[-1]
        axis.annotate(group.label.iloc[0], (last.step, last.d), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=8)
    axis.set_xlim(0, 2900)
    axis.set_ylim(0, 0.16)
    axis.set_xlabel("training step")
    axis.set_ylabel("distance from the original run (1 - A_8)")
    axis.set_title("GPU rounding alone moves a copy nearly as far as a new data order", color=INK, loc="left", fontsize=11)
    save(figure, "fig5_spawning.png")


def figure_valley_3d():
    losses = pd.read_csv("data/laptop_v9d/results_v2/valley_losses.csv")
    losses = losses[(losses["size"] == "160m") & (losses.part == "all")]
    figure = plt.figure(figsize=(10.0, 4.6))
    panels = (("same_init", "same initial weights, new data order"), ("all_new", "new initial weights, new data order"))
    for index, (kind, title) in enumerate(panels):
        axis = figure.add_subplot(1, 2, index + 1, projection="3d")
        grid = losses[losses.kind == kind].groupby(["step", "alpha"]).loss.mean().unstack("alpha")
        steps = grid.index.to_numpy()
        alphas = grid.columns.to_numpy()
        mesh_alpha, mesh_step = np.meshgrid(alphas, np.arange(len(steps)))
        axis.plot_surface(mesh_alpha, mesh_step, grid.to_numpy(), cmap="viridis", vmin=2.5, vmax=14.0, edgecolor=INK, linewidth=0.3, alpha=0.95)
        axis.set_zlim(2, 15)
        axis.set_xlabel("position on the line between two runs")
        axis.set_ylabel("training step")
        axis.set_zlabel("loss (nats)")
        axis.set_xticks([0, 0.5, 1])
        axis.set_yticks(np.arange(len(steps))[::2])
        axis.set_yticklabels([f"{int(step / 1000)}k" for step in steps[::2]])
        axis.view_init(elev=24, azim=-52)
        axis.set_title(title, color=INK, fontsize=10)
    figure.suptitle("Loss on the straight line between two Pythia-160M runs, through training", color=INK, x=0.08, ha="left", fontsize=11)
    save(figure, "fig6_valley_3d.png")


def figure_barrier():
    table = pd.read_csv("data/laptop_v9d/results_v2/v9d_fig_barrier_by_step.csv")
    figure, axis = plt.subplots(figsize=(7.0, 3.6))
    for slug, group in table.groupby("slug"):
        colour = GREY
        if slug == "same-init":
            colour = ACCENT
        style = "-"
        if slug == "same-order":
            style = "--"
        axis.plot(group.step, group.barrier, color=colour, linestyle=style, linewidth=2.0, marker="o", markersize=3.5)
        axis.fill_between(group.step, group.low, group.high, color=colour, alpha=0.15, linewidth=0)
        last = group.sort_values("step").iloc[-1]
        offset = 0
        if slug == "all-new":
            offset = -9
        if slug == "same-order":
            offset = 7
        axis.annotate(group.label.iloc[0], (last.step, last.barrier), xytext=(6, offset), textcoords="offset points", va="center", color=INK, fontsize=8)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(1800, 143000 * 9)
    axis.set_xlabel("training step")
    axis.set_ylabel("loss barrier (nats)")
    axis.set_title("Same-start runs separate steadily; different starts are apart from the beginning", color=INK, loc="left", fontsize=11)
    save(figure, "fig7_barrier.png")


def figure_logit_gap():
    table = pd.read_csv("data/laptop_v9d/geom/v9e_fig_logit_gap.csv")
    figure, axis = plt.subplots(figsize=(7.0, 3.6))
    for slug, group in table.groupby("slug"):
        colour = GREY
        width = 1.4
        if slug == "seed0":
            colour = ACCENT
            width = 2.4
        axis.plot(group.step, group.nu2, color=colour, linewidth=width, marker="o", markersize=3)
    axis.set_xscale("log")
    axis.set_ylim(0, 1)
    axis.set_xlabel("training step")
    axis.set_ylabel("spectral gap of the logit token graph")
    axis.annotate("seed 0 (original run)", (103000, 0.333), xytext=(-8, -4), textcoords="offset points", ha="right", color=INK, fontsize=8)
    axis.annotate("six other runs", (103000, 0.70), xytext=(-8, -16), textcoords="offset points", ha="right", color=INK, fontsize=8)
    axis.set_title("Late in training the logit graph nearly splits in two, in every run", color=INK, loc="left", fontsize=11)
    save(figure, "fig8_logit_gap.png")


def main():
    figure_trajectories_3d()
    figure_seed_agreement()
    figure_branching_heatmap()
    figure_memory()
    figure_spawning()
    figure_valley_3d()
    figure_barrier()
    figure_logit_gap()
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
