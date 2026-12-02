"""v8 step A: late events at 1,000-step resolution. Tables, scorecard for A1 and A2, trajectory maps (A3).

  python pg_late.py --late $LT --ctx $MV --out $LO

Symbols. A_8: agreement of two diffusion operators at diffusion time 8 (pg_parts.agreement, chance-corrected).
O_8(l): A_8 between the stream at layer l and the logits. PR(l): participation ratio of the stream's covariance.
Velocity: 1 - A_8 between two checkpoints 1,000 steps apart (no division by step distance).
Collapsed state (410M): PR < 20 in at least 5 consecutive layers among layers 5-18.
Loss jump of a run: the largest increase of the probe loss between two consecutive checkpoints.

Predictions and thresholds: predictions/late-events.md, section 5. One reading fixed here before any data:
A1-b uses the collected window (30k-90k), because earlier checkpoints of seeds 3-9 are not collected.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from pg_parts import agreement
from pg_timeline import comp_modes, index, load

T = 8
STATE_PR, STATE_RUN, STATE_LAYERS = 20.0, 5, (5, 18)
TRAJ_LAYERS_410 = (4, 8, 12, 16, 20, 23, 24)


def in_state(pr):
    """True if PR < 20 in >= 5 consecutive layers among layers 5-18 (needs a model with that many layers)."""
    lo, hi = STATE_LAYERS
    if len(pr) <= hi:
        return False
    run = best = 0
    for v in pr[lo:hi + 1]:
        run = run + 1 if v < STATE_PR else 0
        best = max(best, run)
    return best >= STATE_RUN


def tables(idx):
    sc, vel, tok = [], [], []
    runs = sorted({k[:2] for k in idx})
    for size, label in runs:
        steps = sorted(s for (a, b, s) in idx if (a, b) == (size, label) and "parts" in idx[(a, b, s)])
        prev = None
        for s in steps:
            z = load(idx[(size, label, s)]["parts"])
            L = z["w_attn"].shape[0]
            lg = comp_modes(z, "logit", -1)
            pr = z["pr_stream"]
            row = dict(size=size, label=label, step=s, loss=float(np.nanmean(z["tok_loss"])), induction=float(z["induction"]),
                       state=bool(in_state(pr)), O_final=agreement(*comp_modes(z, "stream", L), *lg, T))
            for l in range(L + 1):
                row[f"pr_{l}"] = float(pr[l])
            if "pc1_share" in z:
                for l in range(L + 1):
                    row[f"pc1_{l}"] = float(z["pc1_share"][l])
                # what carries the top direction: per layer, how concentrated its scores are on few tokens
                for l in range(L + 1):
                    sq = z["pc1_score"][l].astype(np.float64) ** 2
                    order = np.argsort(-sq)
                    top = order[:5]
                    tok.append(dict(size=size, label=label, step=s, layer=l, pr=float(pr[l]), pc1_share=float(z["pc1_share"][l]),
                                    top1_token_share=float(sq[order[0]] / sq.sum()), top20_token_share=float(sq[order[:20]].sum() / sq.sum()),
                                    n_eff_tokens=float(sq.sum() ** 2 / (sq ** 2).sum()),
                                    norm_max_over_median=float(z["tok_norm"][l].max() / np.median(z["tok_norm"][l])),
                                    top_pos="|".join(str(int(z["tok_pos"][i])) for i in top),
                                    top_ids="|".join(str(int(z["tok_id"][i])) for i in top),
                                    share_pos0=float(sq[z["tok_pos"] == 0].sum() / sq.sum())))
            sc.append(row)
            if prev is not None and s - prev[0] == 1000:
                zp = prev[1]
                v = dict(size=size, label=label, step_a=prev[0], step_b=s, logit=1 - agreement(*comp_modes(zp, "logit", -1), *lg, T))
                for l in range(L + 1):
                    v[f"s{l}"] = 1 - agreement(*comp_modes(zp, "stream", l), *comp_modes(z, "stream", l), T)
                vel.append(v)
            prev = (s, z)
        print(f"tables {size} {label}: {len(steps)} checkpoints", flush=True)
    vel = pd.DataFrame(vel) if vel else pd.DataFrame(columns=["size", "label", "step_a", "step_b", "logit"])
    return pd.DataFrame(sc), vel, pd.DataFrame(tok)


def row(id_, test, value, threshold, ok, complete=True):
    return dict(id=id_, test=test, value=value, threshold=threshold, verdict="n/a" if not complete else ("PASS" if ok else "FAIL"))


def loss_jump(g):
    """(step_b, size) of the largest loss increase between consecutive checkpoints 1,000 steps apart."""
    g = g.sort_values("step")
    d = g.loss.diff().where(g.step.diff() == 1000)
    return (int(g.step[d.idxmax()]), float(d.max())) if d.notna().any() else (None, np.nan)


def score(sc, vel):
    rows = []
    # ---- A1: 70M seeds 3-9
    g7 = sc[sc["size"] == "70m"]
    seeds = [f"seed{i}" for i in range(3, 10)]
    cross, hit_a, hit_b, notes = [], 0, 0, []
    for lb in seeds:
        g = g7[g7.label == lb].sort_values("step")
        if not len(g):
            continue
        below = g[g.O_final < 0.7]
        c = int(below.step.iloc[0]) if len(below) else None
        cross.append(c)
        hit_a += int(c is not None and 45000 <= c <= 80000)
        v = vel[(vel["size"] == "70m") & (vel.label == lb)]
        if len(v):
            cols = [c for c in ("s4", "s5", "s6") if c in v.columns and v[c].notna().any()] or [c for c in v.columns if c.startswith("s") and c[1:].isdigit() and v[c].notna().any()][-3:]
            m = v.set_index("step_b")[cols].mean(1)
            top3 = list(m.sort_values(ascending=False).index[:3])
            j, dj = loss_jump(g)
            ok = j is not None and min(abs(j - t) for t in top3) <= 1000
            hit_b += int(ok)
            notes.append(f"{lb}: jump {j} (+{dj:.3f}), velocities {top3}")
    n = len(cross)
    rows.append(row("A1-a", "70M seeds 3-9: O_8 of the final stream first below 0.7 at a step in [45k, 80k]",
                    f"{hit_a} of {n} (first crossings {cross})", ">= 5 of 7", hit_a >= 5, n == 7))
    rows.append(row("A1-b", "70M seeds 3-9, 30k-90k: largest loss jump within one checkpoint of one of the three largest stream velocities (layers 4-6)",
                    f"{hit_b} of {n} ({'; '.join(notes)})", ">= 4 of 7", hit_b >= 4, n == 7))
    # ---- A2: 410M
    g4 = sc[sc["size"] == "410m"]

    def run(lb):
        return g4[g4.label == lb].sort_values("step")

    s4 = run("seed4")
    j, dj = loss_jump(s4)
    on = s4[s4.state & (s4.step >= (j or 0) - 20000) & (s4.step <= (j or 0) - 1000)] if j else s4.iloc[:0]
    rows.append(row("A2-a", "410M seed 4: collapsed state at some checkpoint in the 20,000 steps before its loss jump",
                    f"jump at {j} (+{dj:.3f}); state checkpoints before it: {list(map(int, on.step))[:12]}", "at least one", len(on) > 0, len(s4) > 0 and j is not None))
    s3 = run("seed3")
    j, dj = loss_jump(s3)
    before = s3[s3.state & (s3.step < (j or 0))] if j else s3.iloc[:0]
    first = int(before.step.min()) if len(before) else None
    rows.append(row("A2-b", "410M seed 3: the collapsed state starts at least 5,000 steps before its loss jump",
                    f"jump at {j} (+{dj:.3f}); first state checkpoint {first}", "first state <= jump - 5,000",
                    first is not None and first <= j - 5000, len(s3) > 0 and j is not None))
    bad, parts = 0, []
    for lb in ("seed7", "seed8"):
        g = run(lb)
        d = g.loss.diff().where(g.step.diff() == 1000)
        st = set(g.step[g.state])
        near = [any((s - k * 1000) in st for k in range(0, 6)) for s in g.step]
        jumps = list(map(int, g.step[(d > 0.1) & np.array(near)]))
        bad += len(jumps)
        parts.append(f"{lb}: {int(g.state.sum())} state checkpoints of {len(g)}, jumps > 0.1 in or within 5k after the state: {jumps}, largest increase {d.max():+.3f}")
    rows.append(row("A2-c", "410M seeds 7 and 8: no loss jump above 0.1 while in the state or within 5,000 steps after",
                    "; ".join(parts), "none in both", bad == 0, len(run("seed7")) > 0 and len(run("seed8")) > 0))
    parts, n_on = [], 0
    for lb in ("seed0", "seed1"):
        g = run(lb)
        g = g[(g.step >= 60000) & (g.step <= 90000)]
        n_on += int(g.state.sum())
        parts.append(f"{lb}: {int(g.state.sum())} of {len(g)}")
    rows.append(row("A2-d", "410M controls (seeds 0 and 1, 60k-90k): never in the collapsed state", "; ".join(parts), "0 in both", n_on == 0,
                    len(run("seed0")) > 0 and len(run("seed1")) > 0))
    return pd.DataFrame(rows)


def trajectory(idx, out, runs=None):
    """A_8 between all pairs of checkpoints of one run, per component, and a 2-D map (classical scaling of
    d = sqrt(2 (1 - A))). Events show as jumps of the curve; no division by step distance is involved."""
    os.makedirs(out, exist_ok=True)
    done = []
    for size, label in sorted({k[:2] for k in idx}):
        if runs and (size, label) not in runs:
            continue
        steps = sorted(s for (a, b, s) in idx if (a, b) == (size, label) and "parts" in idx[(a, b, s)])
        if len(steps) < 8:
            continue
        zs = [load(idx[(size, label, s)]["parts"]) for s in steps]
        L = zs[0]["w_attn"].shape[0]
        layers = list(range(L + 1)) if L <= 12 else [l for l in TRAJ_LAYERS_410 if l <= L]
        comps = [("stream", l) for l in layers] + [("logit", -1)]
        n = len(steps)
        A = np.ones((len(comps), n, n), np.float32)
        for c, (comp, l) in enumerate(comps):
            m = [comp_modes(z, comp, l) for z in zs]
            for i in range(n):
                for j in range(i + 1, n):
                    A[c, i, j] = A[c, j, i] = agreement(*m[i], *m[j], T)
        xy = np.zeros((len(comps), n, 2), np.float32)
        for c in range(len(comps)):
            D2 = 2 * (1 - np.clip(A[c].astype(np.float64), -1, 1))
            J = np.eye(n) - 1.0 / n
            w, V = np.linalg.eigh(-0.5 * J @ D2 @ J)
            xy[c] = V[:, -2:][:, ::-1] * np.sqrt(np.clip(w[-2:][::-1], 0, None))
        np.savez(os.path.join(out, f"traj_{size}_{label}.npz"), steps=np.array(steps), A=A, xy=xy,
                 comps=np.array([f"{c}{l}" if c == "stream" else c for c, l in comps]))
        done.append((size, label, n))
        print(f"trajectory {size} {label}: {n} checkpoints, {len(comps)} components", flush=True)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--late", required=True)
    ap.add_argument("--ctx", nargs="*", default=[], help="folders with the 70M movie runs, for the trajectory maps of seeds 0-2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-traj", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    idx = index([a.late])
    sc, vel, tok = tables(idx)
    sc.to_csv(os.path.join(a.out, "late_scalars.csv"), index=False)
    vel.to_csv(os.path.join(a.out, "late_velocity.csv"), index=False)
    tok.to_csv(os.path.join(a.out, "late_tokens.csv"), index=False)
    card = score(sc, vel)
    card.to_csv(os.path.join(a.out, "scorecard_A.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 160)
    print(card.to_string(index=False))
    if not a.no_traj:
        done = trajectory(idx, os.path.join(a.out, "traj"))
        if a.ctx:
            cidx = index(a.ctx)
            done += trajectory(cidx, os.path.join(a.out, "traj_movie"), runs={("70m", f"seed{i}") for i in range(3)})
        json.dump(done, open(os.path.join(a.out, "traj_done.json"), "w"))
    print(f"written to {a.out}")


if __name__ == "__main__":
    main()
