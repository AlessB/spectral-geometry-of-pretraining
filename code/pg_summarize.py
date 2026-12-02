"""Part 2, summary: geometry comparisons on the evaluation probe and the pre-registered decisions.

For every evaluated run S with seed s, against the teacher T (410M seed 0), its matched control
C = task_s{s} (same init and data order, as in Steindl et al.) and the other-seed control C' = task_other_s{s}:
  S-T, S-C, S-C', C-T, C-C'  with linear CKA, mutual-kNN (k = 10), diffusion-operator distance
  (||A_S - A_T||_F / ||A_T||_F) and slow-mode angle (mean principal angle of modes 1-10, degrees),
  on both evaluation views ('mean' = mean-pooled sequences, 'tok' = token positions).
Then condition means +- SD over seeds, the gain over task-only, and the decision rules H5-H7.

  python pg_summarize.py --runs /workspace/pg/runs --targets /workspace/pg/targets
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
import torch

from pg_common import diffusion_operator, linear_cka, modes, mutual_knn, prepare


def geometry(X, Y, k_modes=10):
    Ax = diffusion_operator(prepare(X, "center_unit")).numpy()
    Ay = diffusion_operator(prepare(Y, "center_unit")).numpy()
    _, Ux = modes(X, k=k_modes + 1); _, Uy = modes(Y, k=k_modes + 1)
    s = np.clip(np.linalg.svd(Ux[:, 1:].T @ Uy[:, 1:], compute_uv=False), -1, 1)
    return {"cka": linear_cka(X, Y), "knn": mutual_knn(X, Y),
            "diffop": float(np.linalg.norm(Ax - Ay) / np.linalg.norm(Ay)),
            "angle": float(np.degrees(np.arccos(s)).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/workspace/pg/runs")
    ap.add_argument("--targets", default="/workspace/pg/targets")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.runs, "_summary")
    os.makedirs(out, exist_ok=True)
    T = np.load(os.path.join(a.targets, "eval_teacher.npz"))
    runs = {}
    for d in sorted(glob.glob(os.path.join(a.runs, "*"))):
        if not os.path.exists(os.path.join(d, "eval.json")) or os.path.basename(d).startswith("_"):
            continue
        name = os.path.basename(d)
        m = re.match(r"(.+)_s(\d+)(?:_lam([\d.e-]+))?(_ft)?$", name)
        if not m:
            continue
        ft = "_ft" if m.group(4) else ""          # pre-trained-student regime (Bhattarai et al.)
        cond, seed = m.group(1) + ft, int(m.group(2))
        runs[name] = dict(cond=cond, seed=seed, lam=m.group(3), ft=ft, dir=d, feats=np.load(os.path.join(d, "eval_feats.npz")),
                          ev=json.load(open(os.path.join(d, "eval.json"))))
    rows = []
    for name, r in runs.items():
        row = dict(run=name, cond=r["cond"], seed=r["seed"], lam=r["lam"],
                   loss_pileval=r["ev"]["loss_pileval"], loss_wikitext=r["ev"]["loss_wikitext"],
                   loss_gsm8k=r["ev"]["loss_gsm8k"], blimp=r["ev"]["blimp"])
        C = runs.get(f"task_s{r['seed']}{r['ft']}"); Cp = runs.get(f"task_other_s{r['seed']}")
        for view in ("mean", "tok"):
            S = r["feats"][view].astype(np.float64)
            for tag, other in (("T", T[view]), ("C", C["feats"][view] if C and C is not r else None),
                               ("Cp", Cp["feats"][view] if Cp and Cp is not r else None)):
                if other is None:
                    continue
                for k, v in geometry(S, np.asarray(other, np.float64)).items():
                    row[f"{view}_S{tag}_{k}"] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "runs.csv"), index=False)
    # fit-then-forget: closeness of fixed-target students to their own target during training
    fits = []
    for name, r in runs.items():
        rj = os.path.join(r["dir"], "run.json")
        for f in (json.load(open(rj)).get("fit", []) if os.path.exists(rj) else []):
            fits.append(dict(run=name, cond=r["cond"], seed=r["seed"], **f))
    if fits:
        fdf = pd.DataFrame(fits)
        fdf.to_csv(os.path.join(out, "target_fit.csv"), index=False)
        print("CKA of the student to its own fixed target (fit-then-forget):")
        print(fdf.pivot_table(index="cond", columns="at", values="cka_to_target").reindex(columns=["start", "end_of_10pct", "end_of_85pct", "final"]).round(3))
    if df.empty:
        print("nothing evaluated yet"); return
    agg = df.drop(columns=["run", "lam"]).groupby("cond").agg(["mean", "std", "count"])
    agg.to_csv(os.path.join(out, "conditions.csv"))
    base = df[df["cond"] == "task"].set_index("seed")
    if not base.empty:
        for c in ["loss_pileval", "loss_wikitext", "loss_gsm8k", "blimp", "tok_ST_cka", "mean_ST_cka"]:
            if c in df:
                df[c + "_gain"] = df.apply(lambda r: r[c] - base[c].get(r["seed"], np.nan), axis=1)
    gains = df.groupby("cond")[[c for c in df.columns if c.endswith("_gain")]].agg(["mean", "std"])
    gains.to_csv(os.path.join(out, "gains_vs_task.csv"))

    def m(cond, col):
        x = df[df["cond"] == cond][col] if col in df else pd.Series(dtype=float)
        return float(x.mean()) if len(x) else float("nan")

    def sd(cond, col):
        x = df[df["cond"] == cond][col] if col in df else pd.Series(dtype=float)
        return float(x.std()) if len(x) > 1 else float("nan")

    dec = {}
    dec["H6a_steindl_null_reproduced(mean view: S-T approx C-T)"] = dict(
        ST=m("phate_mean_staged", "mean_ST_cka"), CT=m("task", "mean_ST_cka"))
    dec["H6b_gram_moves_student(tok S-T minus C-T >= 0.10)"] = m("gram_tok_joint", "tok_ST_cka") - m("task", "tok_ST_cka")
    dec["H6c_chain_tok_ST_cka"] = {c: m(c, "tok_ST_cka") for c in ["phate_mean_staged", "phate_mean_joint", "phate_tok_joint", "diffmap_tok_joint", "gram_tok_joint"]}
    g7 = m("gram_tok_joint", "tok_ST_cka") - m("task", "tok_ST_cka")
    dec["H7_input_share_of_gram_gain"] = (m("gram_tok_input", "tok_ST_cka") - m("task", "tok_ST_cka")) / g7 if g7 else float("nan")
    dec["H7_random_gain"] = m("gram_tok_random", "tok_ST_cka") - m("task", "tok_ST_cka")
    dec["H7_other_seed_share"] = (m("gram_tok_seed1", "tok_ST_cka") - m("task", "tok_ST_cka")) / g7 if g7 else float("nan")
    dec["controls_C_vs_Cprime(tok CKA, S-C of task_other is C-C')"] = m("task_other", "tok_SC_cka")
    dec["heldout_loss_gain_pileval(neg = better), 2 seed-SD of task"] = {
        c: m(c, "loss_pileval_gain") for c in df["cond"].unique()} | {"2sd_task": 2 * sd("task", "loss_pileval")}
    json.dump(dec, open(os.path.join(out, "decisions.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 200)
    print(df.groupby("cond")[["loss_pileval", "loss_wikitext", "blimp", "tok_ST_cka", "mean_ST_cka"]].mean().round(4))
    print(json.dumps(dec, indent=1, default=float))


if __name__ == "__main__":
    main()
