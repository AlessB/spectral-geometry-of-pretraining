"""v7.2: scorecard for the registered predictions C1-C4 and T1-T5, and the random-part control M8e.

  python pg_v7_score.py --data $D $MV --tl $TL --out $TL/score      # C1-C4, T1-T5  (after pg_timeline.py)
  python pg_v7_score.py --m8e --data $D --out $R                    # M8e           (needs the raw Stage B files)

Symbols. A_t: kernel agreement of two diffusion operators at diffusion time t (pg_parts.agreement), chance-corrected.
Velocity: (1 - A_8) between two consecutive checkpoints of one run, divided by the distance of the two steps in
decades, log10(step + 1). Event step: the later checkpoint of the interval with the largest velocity (or, for a
scalar such as the loss, the largest change per decade). Half-change step: first crossing of the midpoint between the
first and the last value.

Registered grid. C and T were written when every movie run had the 33 MOVIE_STEPS. 70M now has all 154 checkpoints,
1,000 steps apart after step 1000, so that late intervals are 0.003 decades long and a velocity per decade there is
the noise of A_8 divided by 0.003. The registered scores therefore use the 33 steps for all three sizes (decision
v7.2, taken before any velocity or event of the pilot was read). The 154-step series of 70M is reported separately
as exploratory, with velocity per 1,000 steps there.

M8e. The observed part of a layer is H V_r (V_r: top r directions of the observer covariance, r = participation
ratio). The control replaces V_r by a random r-dimensional subspace, drawn per model, and asks whether the top band
(modes 1-8) of that random part is as reproducible over seeds as the observed part.
"""
import argparse
import itertools
import os
import zlib

import numpy as np
import pandas as pd

from pg_common import is_main_seed

MOVIE_STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 10000, 13000, 18000, 23000,
               33000, 43000, 53000, 63000, 73000, 83000, 93000, 103000, 113000, 123000, 133000, 143000]
MOVIE_SEEDS = ("seed0", "seed1", "seed2")
SIZES = ("70m", "160m", "410m")
T = 8


def logstep(s):
    return np.log10(np.asarray(s, float) + 1.0)


def verdict(ok, complete=True):
    return "n/a" if not complete else ("PASS" if ok else "FAIL")


def row(id_, test, value, threshold, ok, complete=True, note=""):
    return dict(id=id_, test=test, value=value, threshold=threshold, verdict=verdict(ok, complete), note=note)


# ---------------------------------------------------------------- tables on the registered grid
def grid_velocity(data, grid=MOVIE_STEPS, comps=("stream", "attn"), per_decade=True):
    """Velocity at t = 8 between consecutive grid checkpoints of every movie run. per_decade=False: per 1,000 steps."""
    from pg_parts import agreement
    from pg_timeline import comp_modes, components, index, load
    idx = index(data)
    out = []
    for size, label in sorted({k[:2] for k in idx}):
        if label not in MOVIE_SEEDS:
            continue
        steps = sorted(s for (sz, lb, s) in idx if (sz, lb) == (size, label) and s in set(grid) and "parts" in idx[(sz, lb, s)])
        for s0, s1 in zip(steps[:-1], steps[1:]):
            z0, z1 = load(idx[(size, label, s0)]["parts"]), load(idx[(size, label, s1)]["parts"])
            gap = float(logstep(s1) - logstep(s0)) if per_decade else (s1 - s0) / 1000.0
            for comp, l in components(z0):
                if comp in comps:
                    A = agreement(*comp_modes(z0, comp, l), *comp_modes(z1, comp, l), T)
                    out.append(dict(size=size, label=label, step_a=s0, step_b=s1, layer=l, comp=comp, A=A, velocity=(1 - A) / gap))
    return pd.DataFrame(out, columns=["size", "label", "step_a", "step_b", "layer", "comp", "A", "velocity"])


def velocity_events(vel):
    """Event step (step_b of the largest velocity) per (size, label, layer, comp)."""
    out = []
    for key, g in vel.groupby(["size", "label", "layer", "comp"]):
        g = g[np.isfinite(g.velocity)]
        if len(g):
            i = int(np.argmax(g.velocity.values))
            out.append(dict(zip(["size", "label", "layer", "comp"], key), t_event=float(g.step_b.values[i]), peak=float(g.velocity.values[i])))
    return pd.DataFrame(out, columns=["size", "label", "layer", "comp", "t_event", "peak"])


def scalar_events(sc, grid=MOVIE_STEPS):
    """Half-change and fastest-change steps of the model-level scalars of the movie runs, on the grid."""
    from pg_timeline import events
    m = sc[(sc.comp == "model") & sc.label.isin(MOVIE_SEEDS) & sc.step.isin(grid)]
    out = []
    for key, g in m.groupby(["size", "label", "quantity"]):
        g = g.sort_values("step")
        out.append(dict(zip(["size", "label", "quantity"], key), n=len(g), **events(g.step.values, g.value.values)))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- C1-C4 (final step, seeds)
def score_C(seed, sc):
    rows = []
    A = seed[seed.quantity.isin(["A_t2", "A_t8", "A_t32"])]
    final = {s: int(A[A["size"] == s].step.max()) for s in SIZES if (A["size"] == s).any()}

    def at(size, comp, q):
        g = A[(A["size"] == size) & (A.step == final.get(size, -1)) & (A.comp == comp) & (A.quantity == q)]
        return g.set_index("layer").value.sort_index()

    # C1: stream after block l (stream layer l + 1) minus attention write of block l, A_8
    parts, ok, complete = [], True, True
    for s in SIZES:
        if s not in final:
            complete = False
            continue
        st, at_ = at(s, "stream", "A_t8"), at(s, "attn", "A_t8")
        d = np.array([st.get(l + 1, np.nan) - at_[l] for l in at_.index])
        share = float(np.mean(d > 0)) if len(d) else np.nan
        parts.append(f"{s}: {int((d > 0).sum())} of {len(d)} ({share:.0%})")
        ok &= bool(share >= 0.75)
    rows.append(row("C1", "final, A_8: stream after block l minus attention write of block l > 0", "; ".join(parts),
                    ">= 75% of layers in each of 70M, 160M, 410M", ok, complete))

    # C2: depth of the least reproducible attention write; block l of L sits at (l + 0.5) / L
    parts, ok, complete = [], True, True
    for s in ("160m", "410m"):
        if s not in final:
            complete = False
            continue
        a = at(s, "attn", "A_t8")
        L, l = len(a), int(a.idxmin())
        f = (l + 0.5) / L
        parts.append(f"{s}: block {l} of {L}, depth {f:.2f} (l/(L-1) = {l / max(L - 1, 1):.2f})")
        ok &= bool(0.4 <= f <= 0.8)
    rows.append(row("C2", "final: depth of the lowest A_8 among attention writes, (l + 0.5) / L", "; ".join(parts),
                    "in [0.4, 0.8] for 160M and 410M", ok, complete))

    # C3: stream A_32 - A_2 over all (size, layer)
    d = np.concatenate([(at(s, "stream", "A_t32") - at(s, "stream", "A_t2")).values for s in SIZES if s in final] or [np.zeros(0)])
    d = d[np.isfinite(d)]
    rows.append(row("C3", "final, stream: A_32 - A_2 > 0", f"{int((d > 0).sum())} of {len(d)}" + (f" ({np.mean(d > 0):.0%})" if len(d) else ""),
                    ">= 80% of (size, layer) pairs", len(d) > 0 and np.mean(d > 0) >= 0.8, len(final) == 3))

    # C4: novelty at t = 8, MLP write minus attention write, mean over the main seeds, final step
    nv = sc[(sc.quantity == f"novel_t{T}") & np.array([is_main_seed(a, b) for a, b in zip(sc["size"], sc.label)], bool)]
    parts, ok, complete = [], True, True
    for s in SIZES:
        g = nv[(nv["size"] == s)]
        if not len(g):
            complete = False
            continue
        g = g[g.step == g.step.max()].groupby(["comp", "layer"]).value.mean()
        d = (g["mlp"] - g["attn"]).values
        share = float(np.mean(d > 0))
        parts.append(f"{s}: {int((d > 0).sum())} of {len(d)} ({share:.0%})")
        ok &= bool(share >= 0.6)
    rows.append(row("C4", "final, novelty at t = 8: MLP write minus attention write > 0 (seed mean)", "; ".join(parts),
                    ">= 60% of layers in each size", ok, complete))
    return rows


# ---------------------------------------------------------------- T1-T5 (movie runs, registered grid)
def score_T(vel, vev, sev, sc):
    rows = []
    runs = sorted({(a, b) for a, b in zip(vev["size"], vev.label) if a in SIZES}) if len(vev) else []   # v7.2a: the three movie sizes only
    nine = len(runs) == 9
    st = vev[vev.comp == "stream"]

    # T1: spread of the stream's event step over the three seeds, per layer
    parts, ok, complete = [], True, True
    for s in SIZES:
        g = st[st["size"] == s]
        if g.label.nunique() < 3:
            complete = False
            continue
        spread = g.groupby("layer").t_event.apply(lambda x: float(np.ptp(logstep(x.values))))
        share = float(np.mean(spread <= 0.3))
        parts.append(f"{s}: {int((spread <= 0.3).sum())} of {len(spread)} ({share:.0%})")
        ok &= bool(share >= 0.7)
    rows.append(row("T1", "stream velocity event step (t = 8): spread over 3 seeds <= 0.3 decades", "; ".join(parts),
                    ">= 70% of layers in each size", ok, complete))

    # T2: 410M, stream layers 17-23, steps after 33k: largest velocity in (83k, 113k], loss flat
    g = vel[(vel["size"] == "410m") & (vel.comp == "stream") & vel.layer.between(17, 23) & (vel.step_a >= 33000)]
    loss = sc[(sc["size"] == "410m") & (sc.comp == "model") & (sc.quantity == "loss")]
    parts, good = [], 0
    for lb in MOVIE_SEEDS:
        gl = g[g.label == lb]
        if not len(gl):
            continue
        peak = gl.loc[gl.groupby("layer").velocity.idxmax()].step_b
        n = int(((peak > 83000) & (peak <= 113000)).sum())
        ll = loss[loss.label == lb].set_index("step").value
        dl = abs(ll.get(113000, np.nan) - ll.get(83000, np.nan))
        parts.append(f"{lb}: {n} of {len(peak)} layers, loss change {dl:.3f}")
        good += int(n >= 4 and dl < 0.05)
    rows.append(row("T2", "410M, layers 17-23, after 33k: largest stream velocity in (83k, 113k], loss change < 0.05",
                    "; ".join(parts), ">= 4 of 7 layers in >= 2 of 3 seeds", good >= 2, len(parts) == 3))

    # T3: induction half-change against the nearest attention-write event
    at = vev[vev.comp == "attn"]
    ind = sev[sev.quantity == "induction"].set_index(["size", "label"]).t_half if len(sev) else pd.Series(dtype=float)
    dist = []
    for s, lb in runs:
        e = at[(at["size"] == s) & (at.label == lb)].t_event.values
        h = ind.get((s, lb), np.nan)
        dist.append(float(np.min(np.abs(logstep(e) - logstep(h)))) if len(e) and np.isfinite(h) else np.nan)
    n = int(np.sum(np.array(dist) <= 0.3))
    rows.append(row("T3", "induction half-change step within 0.3 decades of an attention-write velocity event",
                    f"{n} of {len(runs)} runs (distances {', '.join(f'{x:.2f}' for x in dist)})", ">= 6 of 9 runs", n >= 6, nine,
                    note="loose by construction: any of L layers may match"))

    # T4: frequent before rare
    h = sev[sev.quantity.isin(["loss_frequent", "loss_rare"])].pivot_table(index=["size", "label"], columns="quantity", values="t_half") if len(sev) else pd.DataFrame()
    h = h[h.index.get_level_values("size").isin(SIZES)] if len(h) else h
    n = int((h["loss_frequent"] < h["loss_rare"]).sum()) if len(h) and {"loss_frequent", "loss_rare"} <= set(h.columns) else 0
    rows.append(row("T4", "half-change step: loss on frequent next tokens earlier than on rare ones", f"{n} of {len(h)} runs",
                    "9 of 9 runs", n == 9, nine and len(h) == 9))

    # T5: stream event after the loss event (median over layers)
    lf = sev[sev.quantity == "loss"].set_index(["size", "label"]).t_fast if len(sev) else pd.Series(dtype=float)
    lag = []
    for s, lb in runs:
        e = st[(st["size"] == s) & (st.label == lb)].t_event.values
        lag.append(float(np.median(logstep(e) - logstep(lf.get((s, lb), np.nan)))) if len(e) else np.nan)
    n = int(np.sum(np.array(lag) > 0))
    rows.append(row("T5", "median over layers of (stream velocity event - loss event), decades",
                    f"{n} of {len(runs)} runs > 0 (lags {', '.join(f'{x:+.2f}' for x in lag)})", "> 0 in >= 7 of 9 runs", n >= 7, nine))
    return rows


# ---------------------------------------------------------------- M8e
def m8e(data, out, draws=3, steps=(8000, 83000, 143000)):
    import pg_followup as F
    from pg_common import modes
    df = F.index_files(data)
    df = df[df.step.isin(steps) & np.array([is_main_seed(a, b) for a, b in zip(df["size"], df.label)], bool)]
    rows = []
    for (size, step), g in df.groupby(["size", "step"]):
        band = {}                                   # label -> dict(kind -> [layer][draw] -> N x 8)
        for r in g.itertuples():
            z = np.load(r.path)
            if "obs_vecs" not in z.files:
                continue
            H = z["tok"]
            Lp1, N, d = H.shape
            b = dict(obs=[], unobs=[], rand=[], rest=[], r=[])
            for l in range(Lp1):
                pr = F.participation_ratio(z["obs_eigs"][l])
                rr = int(np.clip(round(pr) if np.isfinite(pr) else 1, 1, z["obs_vecs"].shape[-1]))
                Hl = H[l].astype(np.float64)

                def top(X):
                    return modes(X.astype(np.float32), bw=1.0, prep="center_unit", device=F.DEVICE, k=F.TOP[1])[1][:, 1:]

                Ho, Hu = F.split_observed(Hl, z["obs_vecs"][l].astype(np.float64), rr)
                b["obs"].append([top(Ho)]); b["unobs"].append([top(Hu)]); b["r"].append(rr)
                ra, re_ = [], []
                for k in range(draws):
                    rng = np.random.default_rng([20261123, zlib.crc32(f"{size}/{r.label}/{step}/{l}/{k}".encode())])
                    Hr, Hc = F.split_observed(Hl, rng.standard_normal((d, rr)), rr)
                    ra.append(top(Hr)); re_.append(top(Hc))
                b["rand"].append(ra); b["rest"].append(re_)
            band[r.label] = b
            print(f"m8e {size} {r.label} step{step}: {Lp1} layers", flush=True)
        labels = sorted(band)
        if len(labels) < 2:
            continue
        pairs = list(itertools.combinations(labels, 2))
        N = band[labels[0]]["obs"][0][0].shape[0]
        for l in range(len(band[labels[0]]["obs"])):
            q = dict(size=size, step=step, layer=l, n_seeds=len(labels), r_mean=float(np.mean([band[x]["r"][l] for x in labels])))
            for kind, name in (("obs", "R_obs"), ("unobs", "R_unobs"), ("rand", "R_rand"), ("rest", "R_rand_rest")):
                q[name] = F.pair_mean([F.cc_top(u, v, N) for a, b in pairs for u, v in zip(band[a][kind][l], band[b][kind][l])])
            rows.append(q)
    t = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    t.to_csv(os.path.join(out, "m8e_random_part.csv"), index=False)
    sc = []
    for size, step, lo, hi, need, id_ in (("410m", 143000, 17, 23, 5, "M8e"), ("410m", 8000, 5, 13, 7, "M8e-8k (exploratory)")):
        g = t[(t["size"] == size) & (t.step == step) & t.layer.between(lo, hi)] if len(t) else t
        d = (g.R_obs - g.R_rand).values if len(g) else np.zeros(0)
        n = int((d > 0).sum())
        sc.append(row(id_, f"{size} step {step}, layers {lo}-{hi}: R_obs - R_rand (observed part minus a random part of the same dimension)",
                      f"{n} of {len(d)} > 0" + (f"; median difference {np.median(d):+.3f}" if len(d) else ""),
                      f"> 0 in >= {need} of {hi - lo + 1}", n >= need, len(d) == hi - lo + 1))
    sc = pd.DataFrame(sc)
    sc.to_csv(os.path.join(out, "m8e_scorecard.csv"), index=False)
    print(sc.to_string(index=False))
    return t, sc


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--tl", help="folder with the timeline tables")
    ap.add_argument("--out", required=True)
    ap.add_argument("--m8e", action="store_true")
    ap.add_argument("--draws", type=int, default=3)
    a = ap.parse_args()
    if a.m8e:
        m8e(a.data[0], a.out, a.draws)
        return
    os.makedirs(a.out, exist_ok=True)
    sc = pd.read_csv(os.path.join(a.tl, "tl_scalars.csv"))
    seed = pd.read_csv(os.path.join(a.tl, "tl_seed.csv"))
    vel = grid_velocity(a.data)
    vev, sev = velocity_events(vel), scalar_events(sc)
    vel.to_csv(os.path.join(a.out, "grid_velocity.csv"), index=False)
    vev.to_csv(os.path.join(a.out, "grid_velocity_events.csv"), index=False)
    sev.to_csv(os.path.join(a.out, "grid_scalar_events.csv"), index=False)
    card = pd.DataFrame(score_C(seed, sc) + score_T(vel, vev, sev, sc))
    card.to_csv(os.path.join(a.out, "scorecard_CT.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 110)
    print(card.to_string(index=False))
    # exploratory: 70M on all checkpoints, velocity per 1,000 steps after step 1000
    fine = grid_velocity(a.data, grid=list(range(1000, 144000, 1000)), comps=("stream", "attn", "mlp", "logit"), per_decade=False)
    fine = fine[fine["size"] == "70m"]
    fine.to_csv(os.path.join(a.out, "fine_velocity_70m.csv"), index=False)
    print(f"grid velocity rows {len(vel)}; fine 70M rows {len(fine)}; written to {a.out}")


if __name__ == "__main__":
    main()
