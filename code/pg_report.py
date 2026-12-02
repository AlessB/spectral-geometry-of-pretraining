"""Part 1, figures from the atlas tables (pg_atlas.py output).

  python pg_report.py --res /workspace/pg/atlas_results
Writes atlas_final_<size>.png (layer x band heat maps of R, I, R_learned at the final checkpoint, token and
mean views), atlas_training.png (R and R_learned of three band groups over training, per size),
atlas_decoupled_160m.png (data-seed vs weight-seed vs full-seed agreement by band) and phases.png
(RankMe and alpha-ReQ of the last-token view over training).
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--tag", default="center_unit_bw1")
    a = ap.parse_args()
    bands = pd.read_csv(os.path.join(a.res, f"bands_{a.tag}.csv"))
    layers = pd.read_csv(os.path.join(a.res, f"layers_{a.tag}.csv"))
    gap = bands[bands["kind"] == "fixed"]
    for size, d in gap.groupby("size"):
        d = d[d["step"] == d["step"].max()]
        fig, ax = plt.subplots(2, 3, figsize=(13, 7))
        for i, view in enumerate(["tok", "mean"]):
            dv = d[d["view"] == view]
            for j, col in enumerate(["R", "I", "R_learned"]):
                p = dv.pivot_table(index="layer", columns="b0", values=col)
                im = ax[i, j].imshow(p.values, aspect="auto", origin="lower", cmap="viridis", vmin=-0.05, vmax=1)
                ax[i, j].set_xticks(range(len(p.columns))); ax[i, j].set_xticklabels([f"{c}" for c in p.columns], fontsize=7)
                ax[i, j].set_title(f"{size} {view}: {col}", fontsize=9); ax[i, j].set_xlabel("band start (mode index)", fontsize=8)
                ax[i, j].set_ylabel("layer", fontsize=8)
                fig.colorbar(im, ax=ax[i, j], fraction=0.04)
        fig.tight_layout(); fig.savefig(os.path.join(a.res, f"atlas_final_{size}.png"), dpi=130); plt.close(fig)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for k, (size, d) in enumerate(gap[gap["view"] == "tok"].groupby("size")):
        mid = d["layer"].max() // 2
        d = d[d["layer"] == mid]
        for c, (lo, hi, lab) in enumerate([(1, 9, "coarse 1-9"), (17, 41, "mid 17-41"), (129, 600, "fine 129+")]):
            g = d[(d["b0"] >= lo) & (d["b0"] < hi)].groupby("step")[["R", "R_learned"]].mean()
            ax[k].plot(g.index + 1, g["R"], color=SERIES[c], label=f"R {lab}")
            ax[k].plot(g.index + 1, g["R_learned"], color=SERIES[c], ls="--", label=f"R_learned {lab}")
        ax[k].set_xscale("log"); ax[k].set_title(f"{size}, middle layer {mid}, token view", fontsize=9)
        ax[k].set_xlabel("training step + 1")
    ax[0].set_ylabel("chance-corrected overlap"); ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(a.res, "atlas_training.png"), dpi=130); plt.close(fig)
    d = gap[(gap["size"] == "160m")]
    if len(d) and "R_data" in d:
        d = d[d["step"] == d["step"].max()]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for i, view in enumerate(["tok", "mean"]):
            g = d[d["view"] == view].groupby("b0")[["R_data", "R_weight", "R_both"]].mean()
            for c, col in enumerate(["R_data", "R_weight", "R_both"]):
                ax[i].plot(range(len(g)), g[col], marker="o", color=SERIES[c], label=col)
            ax[i].set_xticks(range(len(g))); ax[i].set_xticklabels(g.index, fontsize=7)
            ax[i].set_title(f"160M {view} view, final checkpoint, mean over layers", fontsize=9); ax[i].set_xlabel("band start")
        ax[0].legend(frameon=False, fontsize=8); ax[0].set_ylabel("agreement with seed 0")
        fig.tight_layout(); fig.savefig(os.path.join(a.res, "atlas_decoupled_160m.png"), dpi=130); plt.close(fig)
    lv = layers[(layers["view"] == "last")]
    if len(lv) and "rankme" in lv:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for c, (size, d) in enumerate(lv.groupby("size")):
            d = d[d["layer"] == d["layer"].max() - 1].sort_values("step")
            ax[0].plot(d["step"] + 1, d["rankme"], color=SERIES[c], label=size)
            ax[1].plot(d["step"] + 1, d["alpha_req"], color=SERIES[c], label=size)
        for x, t in zip(ax, ["RankMe (last token, penultimate layer)", "alpha-ReQ"]):
            x.set_xscale("log"); x.set_title(t, fontsize=9); x.set_xlabel("training step + 1")
        ax[0].legend(frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(a.res, "phases.png"), dpi=130); plt.close(fig)
    print("figures written to", a.res)


if __name__ == "__main__":
    main()
