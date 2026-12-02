"""Stage B v7 analysis (21 Nov 2026): how every measured quantity evolves over pre-training, and when it changes.
Reads the <name>.parts.npz and <name>.jac.npz files of pg_collect.py (--parts / --jac / --preset movie).

  python pg_timeline.py --data /workspace/pg/stageB /workspace/pg/movie --out /workspace/pg/timeline

Tables written to --out (long format; comp = stream | attn | mlp | logit | block | win_a_b; layer -1 = whole model):
  tl_scalars.csv     size, label, step, layer, comp, quantity, value
      geometry: dse_t1, dse_t4, top_eig, pr, norm, cos, I_t*, O_t* (agreement with the embedding / the logits),
                novel_t* (1 - agreement of a write with the stream entering its block)
      loss:     loss, loss_frequent, loss_medium, loss_rare (by frequency of the next token in the probe), induction
      modes:    s1 (top gain), n_modes (participation ratio of the squared gains), coherent, jitter, coupling, leak,
                captured (1 - leak), energy; span (blocks sharing the whole-depth supermodes);
                chain_coupling (consecutive blocks, in the manner of Aubry et al.), coupling_mean / coupling_next
                (write modes of one component onto read modes of later / next-block components, 0 = chance)
  tl_velocity.csv    geometric velocity between consecutive checkpoints of a run: (1 - A_t) per decade of steps
  tl_seed.csv        agreement between seeds at the same step: A_t per component; carriers (token functions);
                     coupling graph (correlation of the two graphs' edge weights)
  tl_modes.csv       carrier tracking between consecutive checkpoints: subspace overlap, crossings, avoided crossings
  tl_floor.csv       noise floor: one checkpoint measured twice with different random probes (carrier overlap, false
                     crossings / avoided crossings, token-function overlap, relative difference of the top gains)
  tl_events.csv      per series: step of half change, step of fastest change, monotonicity
  tl_timing.csv      per size and quantity: median event step over seeds, spread over seeds (decades), lag behind the loss
Symbols: A_t = kernel agreement at diffusion time t (pg_parts.agreement, chance-corrected)."""
import argparse
import glob
import itertools
import os
import re
from functools import lru_cache

import numpy as np
import pandas as pd

from pg_common import is_main_seed
from pg_parts import T_SCALES, agreement, dse

NAME = re.compile(r"pythia-([\w.]+?)_(.+)_step(\d+)\.(parts|jac|jacB)\.npz$")


def index(folders):
    rows = {}
    for folder in folders:
        for f in glob.glob(os.path.join(folder, "pythia-*_step*.*.npz")):
            m = NAME.match(os.path.basename(f))
            if m:
                rows.setdefault((m.group(1), m.group(2), int(m.group(3))), {})[m.group(4)] = f
    return rows


@lru_cache(maxsize=24)
def load(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def logstep(s):
    return np.log10(np.asarray(s, float) + 1.0)


# ---------------------------------------------------------------- per-checkpoint scalars
def comp_modes(z, comp, layer):
    if comp == "logit":
        return z["w_logit"], z["U_logit"]
    return z[f"w_{comp}"][layer], z[f"U_{comp}"][layer]


def components(z):
    L = z["w_attn"].shape[0]
    out = [("stream", l) for l in range(L + 1)]
    out += [(c, l) for l in range(L) for c in ("attn", "mlp")]
    return out + [("logit", -1)]


def freq_bands(tok_next, tokens):
    """Tercile (0 frequent, 1 medium, 2 rare) of each next token by its count in the probe documents."""
    counts = np.bincount(tokens.reshape(-1), minlength=int(tokens.max()) + 1)
    c = np.where(tok_next >= 0, counts[np.clip(tok_next, 0, len(counts) - 1)], -1)
    ok = c >= 0
    lo, hi = np.quantile(c[ok], [1 / 3, 2 / 3])
    return np.where(~ok, -1, np.where(c > hi, 0, np.where(c > lo, 1, 2)))


def parts_scalars(z, bands):
    rows = []
    L = z["w_attn"].shape[0]
    emb = comp_modes(z, "stream", 0)
    lg = comp_modes(z, "logit", -1)
    for comp, l in components(z):
        w, U = comp_modes(z, comp, l)
        q = dict(dse_t1=dse(w, 1), dse_t4=dse(w, 4), top_eig=float(w[1]))
        if comp != "logit":
            q["pr"] = float(z[f"pr_{comp}"][l])
        if comp in ("attn", "mlp"):
            q["norm"], q["cos"] = float(z[f"norm_{comp}"][l]), float(z[f"cos_{comp}"][l])
        for t in T_SCALES:
            q[f"I_t{t}"] = agreement(w, U, *emb, t)
            q[f"O_t{t}"] = agreement(w, U, *lg, t)
            if comp in ("attn", "mlp"):
                q[f"novel_t{t}"] = 1 - agreement(w, U, *comp_modes(z, "stream", l), t)
        rows += [dict(layer=l, comp=comp, quantity=k, value=v) for k, v in q.items()]
    tl = z["tok_loss"]
    g = dict(loss=np.nanmean(tl), induction=float(z["induction"]))
    if bands is not None:
        for b, name in enumerate(("loss_frequent", "loss_medium", "loss_rare")):
            g[name] = np.nanmean(tl[bands == b]) if (bands == b).any() else np.nan
    return rows + [dict(layer=-1, comp="model", quantity=k, value=float(v)) for k, v in g.items()]


def jac_names(z):
    """(comp, layer, key) for every component present in a .jac file (v7: attn, mlp, block, windows; v7.1: attn, mlp, win)."""
    L = int(z["L"])
    names = [(c, l, f"{c}_{l}") for l in range(L) for c in ("attn", "mlp", "block") if f"{c}_{l}_S" in z]
    wins = sorted({k.rsplit("_", 1)[0] for k in z if k.startswith("win_") and k.endswith("_S")})
    return names + [(w, -1, w) for w in wins]


def jac_scalars(z):
    rows = []
    L, d, K = int(z["L"]), int(z["d"]), int(z["K"])
    for comp, l, key in jac_names(z):
        S = z[f"{key}_S"].astype(np.float64)
        sp = z[f"{key}_split"]
        q = dict(s1=S[0], n_modes=(S ** 2).sum() ** 2 / (S ** 4).sum(), coherent=sp[0], jitter=sp[1], coupling=sp[2], leak=sp[3],
                 captured=1 - sp[3], energy=float(z[f"{key}_total"]))
        rows += [dict(layer=l, comp=comp, quantity=k, value=float(v)) for k, v in q.items()]
    for l in range(L):
        if f"adjoint_check_{l}" in z:
            rows.append(dict(layer=l, comp="block", quantity="adjoint_check", value=float(z[f"adjoint_check_{l}"])))
            rows.append(dict(layer=l, comp="block", quantity="exact_derivatives", value=float(z["exact"]) if "exact" in z else 0.0))
        if f"block_{l}_chain_coupling" in z:
            rows.append(dict(layer=l, comp="block", quantity="chain_coupling", value=float(z[f"block_{l}_chain_coupling"])))
    C = coupling_graph(z)
    rows.append(dict(layer=-1, comp="model", quantity="coupling_mean", value=float(np.nanmean(C))))
    rows.append(dict(layer=-1, comp="model", quantity="coupling_next", value=float(np.nanmean(
        [C[i, j] for i in range(len(C)) for j in range(len(C)) if j // 2 == i // 2 + 1]))))
    key = f"win_0_{L}"
    if f"{key}_V" in z:   # span of the whole-depth supermodes: how many blocks' own carriers they are built from
        VW = z[f"{key}_V"].astype(np.float64)
        ref = "block" if "block_0_V" in z else "mlp"
        s = np.array([((z[f"{ref}_{l}_V"].astype(np.float64).T @ VW) ** 2).sum() / K for l in range(L)])
        s = np.clip(s - K / d, 0, None)
        rows.append(dict(layer=-1, comp=key, quantity="span", value=float(s.sum() ** 2 / max((s ** 2).sum(), 1e-30))))
        rows += [dict(layer=l, comp=key, quantity="share_of_block", value=float(s[l])) for l in range(L)]
    return rows


def coupling_graph(z):
    """C[a, b] = |V_b^T U_a|_F^2 / K - K/d for nodes (layer, attn|mlp) in depth order: how much of what a writes lands on
    what b reads (0 = chance). Only pairs with b in a later block are kept (the rest is NaN)."""
    L, d, K = int(z["L"]), int(z["d"]), int(z["K"])
    nodes = [(l, c) for l in range(L) for c in ("attn", "mlp")]
    C = np.full((len(nodes), len(nodes)), np.nan)
    for i, (la, ca) in enumerate(nodes):
        U = z[f"{ca}_{la}_U"].astype(np.float64)
        for j, (lb, cb) in enumerate(nodes):
            if lb > la:
                C[i, j] = ((z[f"{cb}_{lb}_V"].astype(np.float64).T @ U) ** 2).sum() / K - K / d
    return C


def fn_overlap(Fa, Fb):
    """Chance-corrected overlap of two sets of token functions [n, K] (centred): |Qa^T Qb|_F^2 / K."""
    def basis(F):
        F = F - F.mean(0)
        return np.linalg.qr(F)[0]
    if Fa.shape[1] >= Fa.shape[0] - 1:                    # as many functions as tokens: the overlap is 1 by construction
        return float("nan")
    Qa, Qb = basis(np.asarray(Fa, np.float64)), basis(np.asarray(Fb, np.float64))
    K, n = Qa.shape[1], Qa.shape[0]
    x, c = ((Qa.T @ Qb) ** 2).sum() / K, K / (n - 1)
    return float((x - c) / (1 - c))


def track(Sa, Va, Sb, Vb, keep=0.8, near=0.2):
    """Carriers of one component at two consecutive checkpoints of the same run (same coordinates).
    Returns subspace overlap, the number of crossings (two carriers keep their identity, overlap >= keep, and swap
    rank) and of avoided-crossing candidates (two carriers with gains within `near` of each other whose identities mix:
    neither keeps `keep`, but the pair's plane is kept), and the smallest relative gap between neighbouring gains."""
    Va, Vb = np.asarray(Va, np.float64), np.asarray(Vb, np.float64)
    K = Va.shape[1]
    O = (Va.T @ Vb) ** 2                                   # O[i, j] = overlap of old carrier i with new carrier j
    sub = float(O.sum() / K)
    match = O.argmax(1)
    kept = O.max(1) >= keep
    cross = sum(1 for i, j in itertools.combinations(range(K), 2)
                if kept[i] and kept[j] and match[i] != match[j] and (match[i] - match[j]) * (i - j) < 0)
    avoided = 0
    for i in range(K - 1):
        gap = abs(Sa[i] - Sa[i + 1]) / max(Sa[i], 1e-30)
        if gap <= near and not kept[i] and not kept[i + 1]:
            plane = O[np.ix_([i, i + 1], [i, i + 1])].sum() / 2
            avoided += int(plane >= keep)
    gaps = np.abs(np.diff(Sa[:K])) / np.maximum(Sa[:K - 1], 1e-30)
    return sub, int(cross), int(avoided), float(gaps.min())


# ---------------------------------------------------------------- events
def events(steps, values):
    """One series over training. Returns the step of half change (first crossing of the midpoint between the first and
    last value, interpolated on the log-step axis), the step of fastest change (largest |dq / d log10 step|, placed at
    the later checkpoint of the interval), the size of that rate, and monotonicity |last - first| / total variation
    (1 = monotone; small = the half-change step means little)."""
    s, v = np.asarray(steps, float), np.asarray(values, float)
    ok = np.isfinite(v)
    s, v = s[ok], v[ok]
    if len(s) < 3:
        return dict(t_half=np.nan, t_fast=np.nan, rate=np.nan, mono=np.nan, change=np.nan)
    x = logstep(s)
    rate = np.diff(v) / np.diff(x)
    i = int(np.argmax(np.abs(rate)))
    tv = np.abs(np.diff(v)).sum()
    change = v[-1] - v[0]
    half, t_half = v[0] + change / 2, np.nan
    for j in range(len(v) - 1):
        if (v[j] - half) * (v[j + 1] - half) <= 0 and v[j] != v[j + 1]:
            xx = x[j] + (half - v[j]) / (v[j + 1] - v[j]) * (x[j + 1] - x[j])
            t_half = 10 ** xx - 1
            break
    return dict(t_half=float(t_half), t_fast=float(s[i + 1]), rate=float(rate[i]), mono=float(abs(change) / tv) if tv > 0 else np.nan,
                change=float(change))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-steps", nargs="*", type=int, default=None, help="steps for the seed comparison (default: all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    idx = index(a.data)
    probe = next((os.path.join(f, "_probe.npz") for f in a.data if os.path.exists(os.path.join(f, "_probe.npz"))), None)
    bands = None
    runs = sorted({k[:2] for k in idx})
    print(f"{len(idx)} checkpoints, {len(runs)} runs", flush=True)

    # 1. scalars
    rows = []
    for (size, label, step), f in sorted(idx.items()):
        meta = dict(size=size, label=label, step=step)
        if "parts" in f:
            z = load(f["parts"])
            if bands is None and probe:
                bands = freq_bands(z["tok_next"], np.load(probe)["tokens"])
            rows += [dict(meta, **r) for r in parts_scalars(z, bands)]
        if "jac" in f:
            rows += [dict(meta, **r) for r in jac_scalars(load(f["jac"]))]
    sc = pd.DataFrame(rows)
    sc.to_csv(os.path.join(a.out, "tl_scalars.csv"), index=False)

    # 2. velocity and carrier tracking along each run
    vel, trk = [], []
    for size, label in runs:
        steps = sorted(s for (sz, lb, s) in idx if (sz, lb) == (size, label))
        for s0, s1 in zip(steps[:-1], steps[1:]):
            f0, f1 = idx[(size, label, s0)], idx[(size, label, s1)]
            dec = float(logstep(s1) - logstep(s0))
            meta = dict(size=size, label=label, step_a=s0, step_b=s1)
            if "parts" in f0 and "parts" in f1:
                z0, z1 = load(f0["parts"]), load(f1["parts"])
                for comp, l in components(z0):
                    for t in T_SCALES:
                        A = agreement(*comp_modes(z0, comp, l), *comp_modes(z1, comp, l), t)
                        vel.append(dict(meta, layer=l, comp=comp, t=t, A=A, velocity=(1 - A) / dec))
            if "jac" in f0 and "jac" in f1:
                j0, j1 = load(f0["jac"]), load(f1["jac"])
                for comp, l, key in jac_names(j0):
                    sub, cr, av, gap = track(j0[f"{key}_S"], j0[f"{key}_V"], j1[f"{key}_S"], j1[f"{key}_V"])
                    trk.append(dict(meta, layer=l, comp=comp, subspace=sub, turnover=(1 - sub) / dec, crossings=cr, avoided=av, min_gap=gap))
    vel, trk = pd.DataFrame(vel), pd.DataFrame(trk)
    vel.to_csv(os.path.join(a.out, "tl_velocity.csv"), index=False)
    trk.to_csv(os.path.join(a.out, "tl_modes.csv"), index=False)

    # 2b. noise floor of the carriers: the same checkpoint measured twice with different random probes
    floor = []
    for (size, label, step), f in sorted(idx.items()):
        if "jac" in f and "jacB" in f:
            j0, j1 = load(f["jac"]), load(f["jacB"])
            for comp, l, key in jac_names(j1):
                sub, cr, av, gap = track(j0[f"{key}_S"], j0[f"{key}_V"], j1[f"{key}_S"], j1[f"{key}_V"])
                floor.append(dict(size=size, label=label, step=step, layer=l, comp=comp, subspace=sub, crossings=cr, avoided=av,
                                  fn_overlap=fn_overlap(j0[f"{key}_f_in"], j1[f"{key}_f_in"]),
                                  gain_rel_diff=float(np.abs(j0[f"{key}_S"][:8] - j1[f"{key}_S"][:8]).max() / j0[f"{key}_S"][0])))
    pd.DataFrame(floor).to_csv(os.path.join(a.out, "tl_floor.csv"), index=False)

    # 3. seeds at the same step
    seed = []
    by = {}
    for (size, label, step) in idx:
        if is_main_seed(size, label) and (a.seed_steps is None or step in a.seed_steps):
            by.setdefault((size, step), []).append(label)
    for (size, step), labels in sorted(by.items()):
        if len(labels) < 2:
            continue
        pairs = list(itertools.combinations(sorted(labels), 2))
        meta = dict(size=size, step=step, n_pairs=len(pairs))
        fs = {lb: idx[(size, lb, step)] for lb in labels}
        if all("parts" in fs[lb] for lb in labels):
            z0 = load(fs[labels[0]]["parts"])
            for comp, l in components(z0):
                for t in T_SCALES:
                    v = [agreement(*comp_modes(load(fs[x]["parts"]), comp, l), *comp_modes(load(fs[y]["parts"]), comp, l), t) for x, y in pairs]
                    seed.append(dict(meta, layer=l, comp=comp, quantity=f"A_t{t}", value=float(np.nanmean(v)), sd=float(np.nanstd(v))))
        if all("jac" in fs[lb] for lb in labels):
            j0 = load(fs[labels[0]]["jac"])
            for comp, l, key in jac_names(j0):
                for which in ("f_in", "f_out", "gain"):
                    v = [fn_overlap(load(fs[x]["jac"])[f"{key}_{which}"], load(fs[y]["jac"])[f"{key}_{which}"]) for x, y in pairs]
                    seed.append(dict(meta, layer=l, comp=comp, quantity=f"carriers_{which}", value=float(np.mean(v)), sd=float(np.std(v))))
            graphs = {lb: coupling_graph(load(fs[lb]["jac"])) for lb in labels}
            m = np.isfinite(graphs[labels[0]])
            v = [np.corrcoef(graphs[x][m], graphs[y][m])[0, 1] for x, y in pairs]
            seed.append(dict(meta, layer=-1, comp="model", quantity="coupling_graph_corr", value=float(np.mean(v)), sd=float(np.std(v))))
            seed.append(dict(meta, layer=-1, comp="model", quantity="coupling_mean", sd=np.nan,
                             value=float(np.mean([np.nanmean(g) for g in graphs.values()]))))
    pd.DataFrame(seed).to_csv(os.path.join(a.out, "tl_seed.csv"), index=False)

    # 4. events per series, then timing per quantity
    ev = []
    for key, g in sc.groupby(["size", "label", "layer", "comp", "quantity"]):
        g = g.sort_values("step")
        ev.append(dict(zip(["size", "label", "layer", "comp", "quantity"], key), n=len(g), **events(g.step.values, g.value.values)))
    if len(vel):
        for key, g in vel.groupby(["size", "label", "layer", "comp", "t"]):
            g = g.sort_values("step_b")
            i = int(np.nanargmax(g.velocity.values)) if np.isfinite(g.velocity.values).any() else 0
            ev.append(dict(zip(["size", "label", "layer", "comp"], key[:4]), quantity=f"velocity_t{key[4]}", n=len(g), t_half=np.nan,
                           t_fast=float(g.step_b.values[i]), rate=float(g.velocity.values[i]), mono=np.nan, change=np.nan))
    ev = pd.DataFrame(ev)
    ev.to_csv(os.path.join(a.out, "tl_events.csv"), index=False)
    tim = []
    if len(ev):
        loss_fast = ev[(ev.quantity == "loss")].set_index(["size", "label"]).t_fast
        for key, g in ev[ev.n >= 5].groupby(["size", "layer", "comp", "quantity"]):
            x = logstep(g.t_fast.values)
            lag = [logstep(r.t_fast) - logstep(loss_fast.get((r["size"], r.label), np.nan)) for _, r in g.iterrows()]
            tim.append(dict(zip(["size", "layer", "comp", "quantity"], key), seeds=len(g), t_fast_median=float(10 ** np.nanmedian(x) - 1),
                            spread_decades=float(np.nanmax(x) - np.nanmin(x)), lag_decades=float(np.nanmedian(lag)),
                            t_half_median=float(np.nanmedian(g.t_half.values)), mono=float(np.nanmedian(g.mono.values))))
    pd.DataFrame(tim).to_csv(os.path.join(a.out, "tl_timing.csv"), index=False)
    print(f"scalars {len(sc)}  velocity {len(vel)}  tracking {len(trk)}  seed rows {len(seed)}  events {len(ev)}  timing {len(tim)}")


if __name__ == "__main__":
    main()
