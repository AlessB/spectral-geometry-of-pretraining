"""Feasibility scorecard, from the Stage-0 subset (or the full atlas). Thresholds were fixed before any real run.

Reads the atlas tables (pg_atlas.py), optionally the bandwidth-robustness tables, the Part-2 target report
(pg_targets.py) and the collection log, and answers seven questions:

  F1 instrument   Are band subspaces reproducible within one model (S_self >= 0.5) and across bandwidths?
  F2 structure    Do bands differ in seed agreement R, and does training change R relative to step 0?
  F3 beyond input Is there seed-shared geometry that the token-identity/context descriptor does not explain?
  F4 seeds        Do weight-only and data-only runs (160M) give different agreement with seed 0?
  F5 headroom     Gate G1: a teacher band that is learned, shared, stable and not already in 70M models
  F6 target       Is Steindl's PHATE target less teacher-like than another seed (explains their null without training)?
  F7 cost         Seconds per checkpoint -> projected time and cost of the full Part 1

  python pg_feasibility.py --res /workspace/pg/stage0_res --targets /workspace/pg/targets --log /workspace/pg/logs/stage0.log
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd



def load(res, pattern):
    files = sorted(glob.glob(os.path.join(res, pattern)))
    return {os.path.basename(f): pd.read_csv(f) for f in files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    ap.add_argument("--targets", default=None)
    ap.add_argument("--log", default=None)
    ap.add_argument("--price", type=float, default=0.69, help="$ per pod-hour for the cost projection")
    ap.add_argument("--full-checkpoints", type=int, default=595)
    a = ap.parse_args()
    bands = load(a.res, "bands_center_unit_bw1.csv")
    if not bands:
        raise SystemExit("no bands_center_unit_bw1.csv in " + a.res)
    b = next(iter(bands.values()))
    final = int(b["step"].max())
    depth = b.groupby("size")["layer"].max().to_dict()
    card, lines = {}, []

    def say(key, ok, text):
        card[key] = {"pass": None if ok is None else bool(ok), "detail": text}
        lines.append(f"{key:<16s} {'PASS' if ok else ('n/a ' if ok is None else 'FAIL')}  {text}")

    def upper(df):   # layers in the upper half of each model, token view, eigengap bands up to mode 65
        keep = df[(df["view"] == "tok") & (df["kind"] == "gap") & (df["b1"] <= 65)]
        return keep[keep["layer"] >= keep["size"].map(depth) / 2]

    fin = upper(b[b["step"] == final])
    # ---- F1
    if "S_self" in fin and fin["S_self"].notna().any():
        per_layer = fin.groupby(["size", "layer"]).apply(lambda g: int((g["S_self"] >= 0.5).sum()))
        med = float(per_layer.median())
        rob = []
        for name, other in load(a.res, "bands_center_unit_bw*.csv").items():
            if name.endswith("bw1.csv"):
                continue
            m = b[(b["kind"] == "fixed") & (b["step"] == final)].merge(
                other[(other["kind"] == "fixed") & (other["step"] == final)], on=["size", "step", "view", "layer", "b0", "b1"], suffixes=("", "_o"))
            if len(m) > 5:
                rob.append(float(m["R"].corr(m["R_o"], method="spearman")))
        rtxt = f"; rank agreement of R across bandwidths {min(rob):.2f}" if rob else "; bandwidth tables not run yet"
        say("F1 instrument", med >= 3 and (not rob or min(rob) >= 0.8),
            f"median {med:.0f} stable bands (S_self >= 0.5) per upper layer, need >= 3{rtxt}")
        stable = fin[fin["S_self"] >= 0.5]
    else:
        say("F1 instrument", None, "S_self missing (run pg_atlas.py without --no-stability)")
        stable = fin
    # ---- F2
    if len(stable):
        rng_R = float(stable["R"].max() - stable["R"].min())
        s0 = upper(b[b["step"] == 0])
        m = stable.merge(s0, on=["size", "view", "layer"], suffixes=("", "_0"))
        m = m[(m["b0_0"] <= m["b0"]) & (m["b1_0"] > m["b0"])] if len(m) else m       # step-0 band containing the band start
        change = float((m["R"] - m["R_0"]).abs().max()) if len(m) else float("nan")
        say("F2 structure", rng_R >= 0.3 and (np.isnan(change) or change >= 0.15),
            f"R spans {stable['R'].min():.2f}-{stable['R'].max():.2f} over stable bands (need a range >= 0.3); "
            f"largest change from step 0: {change:.2f} (need >= 0.15)")
    else:
        say("F2 structure", False, "no stable bands")
    # ---- F3
    if "R_beyond_free" in stable and stable["R_beyond_free"].notna().any():
        ok = stable[(stable["R_beyond_free"] >= 0.2) & (stable["I_free"] <= 0.6)]
        say("F3 beyond input", len(ok) > 0,
            f"{len(ok)} of {len(stable)} stable bands have R_beyond_free >= 0.2 with I_free <= 0.6; "
            f"median I_free {stable['I_free'].median():.2f}, median own-layer-0 share I {stable['I'].median():.2f}, "
            f"median untrained-network share I_init {stable['I_init'].median() if 'I_init' in stable else float('nan'):.2f}")
    else:
        say("F3 beyond input", None, "model-free input shares missing (_probe.npz not next to the data?)")
    # ---- F4
    s160 = stable[stable["size"] == "160m"] if len(stable) else stable
    if len(s160) and "R_weight" in s160 and s160["R_weight"].notna().any() and s160["R_data"].notna().any():
        d = (s160["R_data"] - s160["R_weight"])
        say("F4 seeds", float(d.abs().max()) >= 0.1,
            f"R(data-only) - R(weight-only): median {d.median():+.2f}, largest |difference| {d.abs().max():.2f} (need >= 0.1); "
            f"full-seed R_both median {s160['R_both'].median():.2f}")
    else:
        say("F4 seeds", None, "needs 160M seed0, data-seed1 and weight-seed1c at the final checkpoint")
    # ---- F5
    gates = sorted(glob.glob(os.path.join(a.res, "gate_G1_center_unit_bw1.json")))
    if gates:
        g = json.load(open(gates[0]))
        n = sum(len(r["passing"]) for r in g["report"])
        say("F5 headroom", g["passed"], f"gate G1: {n} teacher band(s) are learned, shared, stable and not free")
    else:
        say("F5 headroom", None, "gate G1 not computed (needs 410M and 70M at the final checkpoint)")
    # ---- F6
    info = os.path.join(a.targets, "targets_info.json") if a.targets else None
    if info and os.path.exists(info):
        t = json.load(open(info))
        f = t.get("fidelity_mean", {})
        if f:
            say("F6 target", None,
                f"mean-pooled (Steindl's object): CKA/kNN to teacher: PHATE {f['phate']['cka']:.2f}/{f['phate']['knn10']:.2f}, "
                f"other 410M seed {f['teacher_seed1']['cka']:.2f}/{f['teacher_seed1']['knn10']:.2f}, trained 70M "
                f"{f['self70m']['cka']:.2f}/{f['self70m']['knn10']:.2f}; PHATE is {t.get('fidelity_verdict_mean')} the other-seed level "
                f"(informative, not pass/fail: 'BELOW' explains their null by the target alone)")
    else:
        say("F6 target", None, "run 'bash run_part2.sh data' and 'targets' (about 45 min) to get this")
    # ---- F7
    if a.log and os.path.exists(a.log):
        rates = re.findall(r"\[(\d+)/(\d+)\] (\w+) \S+ step\d+ .*? ([\d.]+)s each", open(a.log).read())
        if rates:
            per = float(rates[-1][3])
            hours = per * a.full_checkpoints / 3600
            say("F7 cost", hours * a.price <= 15, f"{per:.0f} s per checkpoint in Stage 0 -> full Part 1 about {hours:.1f} h, ${hours * a.price:.0f} at ${a.price}/h")
    if "F7 cost" not in card:
        say("F7 cost", None, "no collection log given")

    core = [card[k]["pass"] for k in ("F1 instrument", "F2 structure", "F3 beyond input")]
    if all(c is True for c in core):
        verdict = "GO: Part 1 (the atlas) is feasible as the project core."
        verdict += " Part 2 in full, with the band arm." if card["F5 headroom"]["pass"] else \
                   " Part 2 reduced to the Steindl diagnosis (replication, Gram, input and other-seed controls); no band arm."
    elif card["F1 instrument"]["pass"] is False:
        verdict = "STOP: the instrument is not reliable on real activations. Try the mean view, wider bands or a larger probe before spending more."
    elif any(c is None for c in core):
        verdict = "INCOMPLETE: some inputs are missing (see n/a lines)."
    else:
        verdict = ("WEAK: the instrument works but the map is flat or input-dominated. The project would be a short negative/descriptive result; "
                   "weigh it against V3 before running the full study.")
    print("\nFEASIBILITY SCORECARD (final checkpoint = step %d)\n" % final + "\n".join(lines) + "\n\nVERDICT: " + verdict)
    json.dump({"card": card, "verdict": verdict}, open(os.path.join(a.res, "feasibility.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
