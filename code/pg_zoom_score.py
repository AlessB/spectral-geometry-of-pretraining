"""v8 step B: series, validity checks and scorecard for the dense re-run.

  python pg_zoom_score.py --out $Z

Predictions and thresholds: predictions/dense-early-rerun.md (written before the run).

Onset rule (the same for the loss side and the geometry side). Baseline = all measurements at steps <= 256.
mu, sigma = their mean and standard deviation. The onset is the first step after 256 at which the value exceeds
mu + max(6 sigma, floor) and stays above it for three measurements in a row. floor = 0.01 for both kinds of series
(0.01 of chance-corrected capture; 0.01 nats of loss gap).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from pg_common import modes
from pg_parts import agreement
from pg_timeline import freq_bands

BASE_END, K_SIGMA, FLOOR, RUN_LEN, LEAD = 256, 6.0, 0.01, 3, 16
RARE_LAYER, T = 3, 8


def onset(steps, values, base_end=BASE_END):
    steps, values = np.asarray(steps), np.asarray(values, float)
    base = values[steps <= base_end]
    thr = base.mean() + max(K_SIGMA * base.std(), FLOOR)
    above = values > thr
    for i in np.where(steps > base_end)[0]:
        if i + RUN_LEN <= len(values) and above[i:i + RUN_LEN].all():
            return int(steps[i]), float(thr)
    return None, float(thr)


def half_step(steps, values):
    """First step at which the series crosses the midpoint between its first and its last value."""
    steps, v = np.asarray(steps), np.asarray(values, float)
    mid = 0.5 * (v[0] + v[-1])
    hit = np.where((v >= mid) if v[-1] > v[0] else (v <= mid))[0]
    return int(steps[hit[0]]) if len(hit) else None


def restricted_modes(H, keep, device="cpu"):
    return modes(H[keep].astype(np.float32), bw=1.0, prep="center_unit", device=device, k=min(140, int(keep.sum()) - 1), full_w=True)


def load_run(folder):
    rows, C = [], {}
    for p in sorted(glob.glob(os.path.join(folder, "*.perm.npz"))):
        s = int(os.path.basename(p)[4:10])
        q = np.load(p)
        z = np.load(p.replace(".perm.npz", ".parts.npz"))
        rows.append(dict(step=s, gap=float(q["gap"]), loss_first=float(q["loss_first"]), loss_second=float(q["loss_second"]),
                         probe_loss=float(np.nanmean(z["tok_loss"]))))
        C[s] = (q["C"], q["E"], [str(c) for c in q["comps"]])
    return pd.DataFrame(rows), C


def row(id_, test, value, threshold, ok, complete=True):
    return dict(id=id_, test=test, value=value, threshold=threshold, verdict="n/a" if not complete else ("PASS" if ok else "FAIL"))


def score_induction(df, C):
    """B0 (instrument) and B1 (lead of the geometry over the induction loss)."""
    steps = df.step.values
    comps = C[int(steps[0])][2]
    k = 1                                                   # C_140
    nxt2 = np.array([C[int(s)][0][0, 0, :, k] for s in steps])   # second copy, next token   [steps, comps]
    nxt1 = np.array([C[int(s)][0][1, 0, :, k] for s in steps])   # first copy (control)
    cur0 = np.array([C[int(s)][0][0, 1, 0, k] for s in steps])   # embedding, current token (positive control)
    ser = pd.DataFrame(nxt2, columns=[f"C_next2_{c}" for c in comps])
    ser.insert(0, "step", steps)
    ser["gap"] = df.gap.values
    for i, c in enumerate(comps):
        ser[f"C_next1_{c}"] = nxt1[:, i]
    on_gap, thr_gap = onset(steps, df.gap.values)
    ons = {c: onset(steps, nxt2[:, i])[0] for i, c in enumerate(comps)}
    ctl = {c: onset(steps, nxt1[:, i])[0] for i, c in enumerate(comps)}
    primary = comps[int(np.argmax(nxt2[-1]))]
    on_p = ons[primary]
    rows = [row("B0-a", "positive control: C_140(current token, embedding) = 1 at every measurement",
                f"min {cur0.min():.3f}", ">= 0.98", cur0.min() >= 0.98),
            row("B0-b", "control: no component shows an onset of C_140(next token) on the FIRST copy",
                f"{sum(v is not None for v in ctl.values())} of {len(comps)} components with an onset"
                + (f" ({[c for c, v in ctl.items() if v is not None]})" if any(v is not None for v in ctl.values()) else ""),
                "0", all(v is None for v in ctl.values())),
            row("B1", f"lead: onset of C_140(next token, second copy) in the primary component ({primary}: largest value at the last step) "
                      f"at least {LEAD} steps before the onset of the induction loss gap",
                f"geometry onset {on_p}, loss onset {on_gap} (gap threshold {thr_gap:.3f}); final C {nxt2[-1].max():.3f}",
                f"geometry onset <= loss onset - {LEAD}", on_p is not None and on_gap is not None and on_p <= on_gap - LEAD,
                on_gap is not None)]
    early = {c: v for c, v in ons.items() if v is not None}
    info = dict(onset_gap=on_gap, primary=primary, onsets=ons, control_onsets=ctl,
                earliest=min(early, key=early.get) if early else None, final_C={c: float(nxt2[-1, i]) for i, c in enumerate(comps)})
    return rows, ser, info


def score_rare(run, ref, df, tokens, device="cpu"):
    """B2: progress of the stream geometry on rare-next positions towards the released final geometry, against the rare-token loss."""
    fin = os.path.join(ref, "step143000.parts.npz")
    if not os.path.exists(fin):
        return [row("B2", "rare tokens: geometry half-way before the loss", "no released final reference", "", False, False)], None
    zf = np.load(fin)
    bands = freq_bands(zf["tok_next"], tokens)
    keep = bands == 2
    wf, Uf = restricted_modes(zf["H_stream"][RARE_LAYER], keep, device)
    out = []
    for s in df.step.values:
        z = np.load(os.path.join(run, f"step{int(s):06d}.parts.npz"))
        w, U = restricted_modes(z["H_stream"][RARE_LAYER], keep, device)
        out.append(dict(step=int(s), R_rare=agreement(w, U, wf, Uf, T), loss_rare=float(np.nanmean(z["tok_loss"][keep])),
                        loss_frequent=float(np.nanmean(z["tok_loss"][bands == 0]))))
    t = pd.DataFrame(out)
    hg, hl = half_step(t.step, t.R_rare), half_step(t.step, t.loss_rare)
    r = row("B2", f"rare tokens: stream layer {RARE_LAYER} on the {int(keep.sum())} rare-next positions reaches half of its change in agreement "
                  f"with the released final geometry at least {LEAD} steps before the rare-token loss reaches half of its drop",
            f"geometry half-way at {hg}, loss half-way at {hl}; R from {t.R_rare.iloc[0]:.3f} to {t.R_rare.iloc[-1]:.3f}, "
            f"loss from {t.loss_rare.iloc[0]:.2f} to {t.loss_rare.iloc[-1]:.2f}",
            f"geometry <= loss - {LEAD}", hg is not None and hl is not None and hg <= hl - LEAD, hg is not None and hl is not None)
    return [r], t


def validity(run_df, ref, out):
    """V2: probe loss of the re-run against the released seed 0 at the shared steps."""
    rows = []
    for p in sorted(glob.glob(os.path.join(ref, "*.parts.npz"))):
        s = int(os.path.basename(p)[4:10])
        if s in set(run_df.step):
            z, q = np.load(p), np.load(p.replace(".parts.npz", ".perm.npz"))
            mine = run_df[run_df.step == s].iloc[0]
            rows.append(dict(step=s, loss_released=float(np.nanmean(z["tok_loss"])), loss_run=mine.probe_loss,
                             gap_released=float(q["gap"]), gap_run=mine.gap))
    t = pd.DataFrame(rows)
    if not len(t):
        return [row("V2", "probe loss within 0.10 of released seed 0 at every shared step", "no shared steps", "", False, False)], t
    t["loss_diff"] = (t.loss_run - t.loss_released).abs()
    gates = json.load(open(os.path.join(out, "gates.json"))) if os.path.exists(os.path.join(out, "gates.json")) else {}
    lv = json.load(open(os.path.join(out, "ref_levels.json"))) if os.path.exists(os.path.join(out, "ref_levels.json")) else {}
    g64, o64 = gates.get("64", {}).get("cos_released"), lv.get("64", {}).get("cos_other_seed")
    return [row("V1", "direction of the weight change at step 64: closer to released seed 0 than another released seed is",
                f"cosine {g64} (another seed: {o64}); all gates {gates}", "cosine > other seed + 0.1",
                g64 is not None and o64 is not None and g64 > o64 + 0.1, g64 is not None and o64 is not None),
            row("V2", "probe loss within 0.10 of released seed 0 at every shared step",
                f"largest difference {t.loss_diff.max():.3f} at step {int(t.step[t.loss_diff.idxmax()])} ({len(t)} shared steps)",
                "<= 0.10", t.loss_diff.max() <= 0.10)], t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--probe", default="probe_tokens_pile-val_1024x256.npy")
    a = ap.parse_args()
    run, ref, res = os.path.join(a.out, "run"), os.path.join(a.out, "ref"), os.path.join(a.out, "res")
    os.makedirs(res, exist_ok=True)
    df, C = load_run(run)
    df = df.sort_values("step").reset_index(drop=True)
    rows, ser, info = score_induction(df, C)
    ser.to_csv(os.path.join(res, "zoom_induction.csv"), index=False)
    json.dump(info, open(os.path.join(res, "zoom_induction_info.json"), "w"), indent=1)
    vrows, vt = validity(df, ref, a.out)
    vt.to_csv(os.path.join(res, "zoom_validity.csv"), index=False)
    try:
        tokens = np.load(a.probe)[:1024, :256].astype(np.int64)
        rrows, rt = score_rare(run, ref, df, tokens)
        if rt is not None:
            rt.to_csv(os.path.join(res, "zoom_rare.csv"), index=False)
    except Exception as e:
        rrows = [row("B2", "rare tokens", f"not computed: {type(e).__name__}: {str(e)[:120]}", "", False, False)]
    df.to_csv(os.path.join(res, "zoom_scalars.csv"), index=False)
    card = pd.DataFrame(vrows + rows + rrows)
    card.to_csv(os.path.join(res, "scorecard_B.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 170)
    print(card[["id", "value", "verdict"]].to_string(index=False))
    print("onsets by component:", info["onsets"])
    print(f"written to {res}")


if __name__ == "__main__":
    main()
