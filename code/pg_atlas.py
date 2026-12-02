"""Part 1, analysis: the band-resolved provenance atlas, and gate G1.

For each size, checkpoint, probe view (tok / mean / last) and layer, from the diffusion modes of every
seed (pg_common.modes, on centred unit-norm activations):
  R          seed reproducibility: mean chance-corrected overlap of the same band across main seeds
  S_self     stability: overlap of a band with itself across two 80% subsamples of the probe (seed 0)
  I          input share: overlap with the same seed's layer-0 modes (top modes up to the band end)
  O          output share: overlap with the same seed's last-layer modes
  R_learned  seed agreement after removing each seed's layer-0 modes (what is learned and shared)
  I_free / I_freq   overlap with modes of MODEL-FREE input descriptors built from token ids only: token identity plus
             local context bag, and token log-frequency (Lee: Pythia's untied embeddings need not agree across seeds;
             Li: early geometry is frequency-driven)
  R_beyond_free     seed agreement after removing the model-free identity modes (the same subspace for every seed)
  I_init     overlap with the SAME run's step-0 modes at the same layer (what the untrained network already imposes)
  R_data / R_weight / R_both (160M only): seed 0 vs data-seed, vs corrected weight-seed, vs full seed
  R_outlier (410M only): seed 0 vs the outlier seeds 3 and 4
plus per layer (not per band): RDM consistency (Mehrer), linear CKA, RankMe and alpha-ReQ (Li).
Bands: cut at the largest eigengap in each octave of the seed-averaged spectrum ('gap'), and the toy's
fixed 8-mode bands ('fixed').

Free share F (needs 70M in the same folder): overlap of a 160M/410M band with the top modes of 70M
seeds at the same relative depth, final checkpoint only. Gate G1 is then printed.

  python pg_atlas.py --data /workspace/pg/atlas --out /workspace/pg/atlas_results
  python pg_atlas.py --data /tmp/pg_test --out /tmp/pg_test_res --offline-test
"""
import argparse
import glob
import json
import os
import re
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from pg_common import (FIXED_BANDS, LAYERS, OUTLIER_RUNS, chance_corrected, eigengap_bands, input_descriptors, is_main_seed,
                       linear_cka, modes, overlap, rankme_alpha, rankme_alpha_from_eigs, rdm_consistency)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
K_KEEP = 600


def index_files(folder):
    rows = []
    for f in glob.glob(os.path.join(folder, "pythia-*_step*.npz")):
        m = re.match(r"pythia-(\w+?)_(.+)_step(\d+)\.npz", os.path.basename(f))
        if m:
            rows.append(dict(size=m.group(1), label=m.group(2), step=int(m.group(3)), path=f))
    return pd.DataFrame(rows)


def eig(H, prep, bw):
    w, U = modes(H, bw=bw, prep=prep, device=DEVICE, k=min(K_KEEP, H.shape[0]))
    return w.astype(np.float64), U.astype(np.float64)


def residual(U, U0):
    """Orthonormal basis of U with span(U0) projected out (what is not explained by the input modes)."""
    if U0.shape[1] == 0:
        return U
    V = U - U0 @ (U0.T @ U)
    q, r = np.linalg.qr(V)
    keep = np.abs(np.diag(r)) > 1e-6
    return q[:, keep]


def pair_mean(vals):
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def subsample_modes(H, prep, bw, rng, frac=0.8):
    """Modes of two random 80% subsamples of the probe, restricted to their shared points."""
    N = H.shape[0]
    a = np.sort(rng.choice(N, int(frac * N), replace=False))
    b = np.sort(rng.choice(N, int(frac * N), replace=False))
    common = np.intersect1d(a, b)
    _, Ua = eig(H[a], prep, bw)
    _, Ub = eig(H[b], prep, bw)
    return Ua[np.searchsorted(a, common)], Ub[np.searchsorted(b, common)], len(common)


def stability(sub, band):
    """Overlap of a band with itself between the two subsamples (Davis-Kahan-type reliability)."""
    Ua, Ub, n = sub
    if n < band[1] + 5 or band[1] > Ua.shape[1]:
        return float("nan")
    qa, _ = np.linalg.qr(Ua[:, band[0]:band[1]])
    qb, _ = np.linalg.qr(Ub[:, band[0]:band[1]])
    return chance_corrected(overlap(qa, qb), (band[1] - band[0]) / n)


def free_modes(folder, args):
    """Diffusion modes of the model-free input descriptors (token identity + local context; token frequency)."""
    path = os.path.join(folder, "_probe.npz")
    if not os.path.exists(path):
        return {}
    p = np.load(path)
    desc = input_descriptors(p["tokens"], {"doc": p["doc"], "pos": p["pos"]})
    out = {}
    for view, d in desc.items():
        out[view] = {"ident": eig(d["ident"].astype(np.float32), "center_unit", args.bw)[1],
                     "freq": eig(d["freq"].astype(np.float32), "zscore", args.bw)[1]}
    return out


def analyse_size(df_size, size, args, rng, free=None):
    rows, layer_rows = [], []
    free = free or {}
    step0 = {r.label: r.path for r in df_size[df_size["step"] == 0].itertuples()}
    init_cache = {}

    def init_modes(label, view, layer):
        """Modes of the SAME run at step 0, same layer (what an untrained network already imposes)."""
        key = (label, view, layer)
        if key not in init_cache:
            init_cache[key] = eig(np.load(step0[label])[view][layer].astype(np.float32), args.prep, args.bw)[1].astype(np.float32)
        return init_cache[key]

    for step, df_step in sorted(df_size.groupby("step"), key=lambda x: x[0]):
        data = {r.label: np.load(r.path) for r in df_step.itertuples()}
        labels = list(data)
        main = [l for l in labels if is_main_seed(size, l)]
        if len(main) < 2:
            print(f"{size} step{step}: fewer than 2 main seeds, skipped")
            continue
        for view in args.views:
            arrays = {l: data[l][view].astype(np.float32) for l in labels}
            n_layers = arrays[main[0]].shape[0]
            N = arrays[main[0]].shape[1]
            nmax = min(N // 2, K_KEEP - 1)
            cache = {}

            def get(label, layer):
                key = (label, layer)
                if key not in cache:
                    cache[key] = eig(arrays[label][layer], args.prep, args.bw)
                return cache[key]

            for layer in range(n_layers):
                specs = {l: get(l, layer) for l in labels}
                w_mean = np.mean([specs[l][0] for l in main], axis=0)
                bands = [("gap",) + b for b in eigengap_bands(w_mean, nmax)] + \
                        [("fixed",) + b for b in FIXED_BANDS if b[1] <= nmax]
                # per-layer summaries
                pairs = list(combinations(main, 2))
                lr = dict(size=size, step=step, view=view, layer=layer, n_main=len(main))
                if not args.skip_rdm:
                    lr["rdm_r2"] = pair_mean([rdm_consistency(arrays[a][layer], arrays[c][layer]) for a, c in pairs[:args.max_pairs]])
                    lr["cka"] = pair_mean([linear_cka(arrays[a][layer].astype(np.float64), arrays[c][layer].astype(np.float64)) for a, c in pairs[:args.max_pairs]])
                if view in ("last", "mean"):
                    ra = [rankme_alpha(arrays[l][layer]) for l in main]
                    lr["rankme"] = float(np.mean([x[0] for x in ra])); lr["alpha_req"] = float(np.nanmean([x[1] for x in ra]))
                if view == "tok" and "cov_eigs" in data[main[0]].files:      # all-token spectrum (about 261k samples)
                    ra = [rankme_alpha_from_eigs(data[l]["cov_eigs"][layer]) for l in main]
                    lr["rankme_all"] = float(np.mean([x[0] for x in ra])); lr["rankme_all_sd"] = float(np.std([x[0] for x in ra]))
                    lr["alpha_all"] = float(np.nanmean([x[1] for x in ra])); lr["alpha_all_sd"] = float(np.nanstd([x[1] for x in ra]))
                layer_rows.append(lr)
                sub = subsample_modes(arrays[main[0]][layer], args.prep, args.bw, rng) if args.stability else None
                for kind, b0, b1 in bands:
                    m = b1 - b0
                    row = dict(size=size, step=step, view=view, layer=layer, kind=kind, b0=b0, b1=b1,
                               eig_lo=float(w_mean[b1 - 1]), eig_hi=float(w_mean[b0]))
                    ovl = lambda a, c: chance_corrected(overlap(specs[a][1][:, b0:b1], specs[c][1][:, b0:b1]), m / N)
                    row["R"] = pair_mean([ovl(a, c) for a, c in pairs])
                    U0 = {l: get(l, 0)[1][:, 1:b1] for l in labels}
                    UL = {l: get(l, n_layers - 1)[1][:, 1:b1] for l in labels}
                    row["I"] = pair_mean([chance_corrected(overlap(specs[l][1][:, b0:b1], U0[l]), (b1 - 1) / N) for l in main])
                    row["O"] = pair_mean([chance_corrected(overlap(specs[l][1][:, b0:b1], UL[l]), (b1 - 1) / N) for l in main])
                    if layer > 0:
                        res = {l: residual(specs[l][1][:, b0:b1], U0[l]) for l in main}
                        row["R_learned"] = pair_mean([chance_corrected(overlap(res[a], res[c]), res[c].shape[1] / N)
                                                      for a, c in pairs if res[a].shape[1] and res[c].shape[1]])
                        row["learned_dim"] = float(np.mean([res[l].shape[1] for l in main]))
                    else:
                        row["R_learned"], row["learned_dim"] = 0.0, 0.0
                    # input baselines that do not depend on the seed's own (untied) embedding matrix
                    for tag, name in (("I_free", "ident"), ("I_freq", "freq")):
                        Uf = free.get(view, {}).get(name)
                        if Uf is not None and Uf.shape[0] == N:
                            row[tag] = pair_mean([chance_corrected(overlap(specs[l][1][:, b0:b1], Uf[:, 1:b1]), (b1 - 1) / N) for l in main])
                    Uf = free.get(view, {}).get("ident")
                    if Uf is not None and Uf.shape[0] == N and layer > 0:
                        resf = {l: residual(specs[l][1][:, b0:b1], Uf[:, 1:b1]) for l in main}
                        row["R_beyond_free"] = pair_mean([chance_corrected(overlap(resf[a], resf[c]), resf[c].shape[1] / N)
                                                          for a, c in pairs if resf[a].shape[1] and resf[c].shape[1]])
                    if step > 0 and step0:
                        seeds0 = [l for l in main if l in step0][:args.init_seeds]
                        row["I_init"] = pair_mean([chance_corrected(overlap(specs[l][1][:, b0:b1], init_modes(l, view, layer)[:, 1:b1].astype(np.float64)), (b1 - 1) / N)
                                                   for l in seeds0])
                    if size == "160m" and "seed0" in labels:
                        for tag, prefix in (("R_data", "data-seed"), ("R_weight", "weight-seed"), ("R_both", "seed")):
                            others = [l for l in labels if l.startswith(prefix) and l != "seed0" and (prefix != "seed" or l in main)]
                            row[tag] = pair_mean([ovl("seed0", l) for l in others])
                    if size == "410m" and "seed0" in labels:
                        outl = [l for l in labels if (size, l) in OUTLIER_RUNS]
                        row["R_outlier"] = pair_mean([ovl("seed0", l) for l in outl])
                    if sub is not None:
                        row["S_self"] = stability(sub, (b0, b1))
                    rows.append(row)
            print(f"{size} step{step} view {view}: {n_layers} layers, {len(labels)} runs ({len(main)} main)", flush=True)
    return rows, layer_rows


def free_share(df, args, bands=None):
    """F: overlap of 160M/410M bands with 70M seeds' top modes at the same relative depth (final step).
    With `bands` (the atlas table), F is computed at the atlas's own band edges (cut on the seed-mean spectrum), so every
    atlas band gets an F and gate G1 can test all of them. Without it, bands are cut on seed 0's own spectrum, whose
    edges mostly differ from the atlas's (17 Nov 2026: only 4 of 49 bands at 410M layer 23 matched)."""
    rows = []
    if "70m" not in set(df["size"]):
        return rows
    step = int(df[df["size"] == "70m"]["step"].max())
    small = df[(df["size"] == "70m") & (df["step"] == step)]
    small = {r.label: np.load(r.path) for r in small.itertuples() if is_main_seed("70m", r.label)}
    for size in ("160m", "410m"):
        big = df[(df["size"] == size) & (df["step"] == step) & (df["label"] == "seed0")]
        if big.empty:
            continue
        T = np.load(big.iloc[0]["path"])
        for view in args.views:
            Tv = T[view]
            Sv = {l: small[l][view] for l in small}
            n_big = Tv.shape[0] - 1
            n_small = next(iter(Sv.values())).shape[0] - 1
            for layer in range(1, n_big + 1):
                sl = int(round(layer * n_small / n_big))
                if bands is not None:
                    sel = bands[(bands["size"] == size) & (bands["step"] == step) & (bands["view"] == view) & (bands["layer"] == layer)]
                    if sel.empty:
                        continue
                w, U = eig(Tv[layer].astype(np.float32), args.prep, args.bw)
                N = U.shape[0]
                small_modes = {l: eig(Sv[l][sl].astype(np.float32), args.prep, args.bw)[1] for l in Sv}
                if bands is not None:
                    edges = list(zip(sel["kind"], sel["b0"].astype(int), sel["b1"].astype(int)))
                else:
                    edges = [("gap",) + b for b in eigengap_bands(w, min(N // 2, K_KEEP - 1))] + \
                            [("fixed",) + b for b in FIXED_BANDS if b[1] <= min(N // 2, K_KEEP - 1)]
                for kind, b0, b1 in edges:
                    F = pair_mean([chance_corrected(overlap(U[:, b0:b1], Us[:, 1:b1]), (b1 - 1) / N) for Us in small_modes.values()])
                    rows.append(dict(size=size, step=step, view=view, layer=layer, small_layer=sl, kind=kind, b0=b0, b1=b1, F=F))
    return rows


def gate_g1(bands, free, args):
    """G1: is there a band in the teacher's matched layers (410M, penultimate block and 2/3 depth) that is
    learned and shared (R_learned >= 0.3), not free (F <= 0.5) and stable (S_self >= 0.5)?"""
    if bands.empty or not len(free):
        print("G1: needs 410M and 70M results at the final checkpoint")
        return None
    free = pd.DataFrame(free)
    step = int(free["step"].max())
    n = LAYERS["410m"]
    report = []
    for layer in (n - 1, int(round(2 * n / 3))):
        for view in args.views:
            b = bands[(bands["size"] == "410m") & (bands["step"] == step) & (bands["layer"] == layer) & (bands["view"] == view) & (bands["kind"] == "gap")]
            f = free[(free["size"] == "410m") & (free["layer"] == layer) & (free["view"] == view) & (free["kind"] == "gap")]
            m = b.merge(f[["b0", "b1", "F"]], on=["b0", "b1"], how="left")
            if "S_self" not in m:
                m["S_self"] = np.nan
            ok = m[(m["R_learned"] >= 0.3) & (m["F"] <= 0.5) & ((m["S_self"] >= 0.5) | m["S_self"].isna())]
            report.append(dict(layer=layer, view=view, n_bands=len(m), passing=ok[["b0", "b1", "R", "R_learned", "F", "S_self"]].to_dict("records")))
    passed = any(r["passing"] for r in report)
    print("\nGATE G1:", "PASS (run Part 2 in full, including the band arm)" if passed else
          "FAIL (run only the Steindl replication, Gram and input controls)")
    for r in report:
        print(f"  410M layer {r['layer']} view {r['view']}: {len(r['passing'])} of {r['n_bands']} bands pass")
    return dict(passed=passed, report=report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", nargs="*", default=None)
    ap.add_argument("--views", nargs="*", default=["tok", "mean", "last"])
    ap.add_argument("--prep", default="center_unit", choices=["center_unit", "center", "zscore"])
    ap.add_argument("--bw", type=float, default=1.0, help="kernel bandwidth multiplier (robustness: 0.5, 2)")
    ap.add_argument("--max-pairs", type=int, default=10, help="seed pairs for RDM/CKA per layer")
    ap.add_argument("--init-seeds", type=int, default=3, help="seeds used for the step-0 (untrained network) share I_init")
    ap.add_argument("--skip-rdm", action="store_true")
    ap.add_argument("--no-stability", dest="stability", action="store_false")
    ap.add_argument("--offline-test", action="store_true")
    ap.add_argument("--free-only", action="store_true",
                    help="recompute only the free share F (at the atlas's band edges) and gate G1 from an existing bands table")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = index_files(a.data)
    if df.empty:
        raise SystemExit(f"no checkpoint files in {a.data}")
    if a.sizes:
        df = df[df["size"].isin(a.sizes)]
    tag = f"{a.prep}_bw{a.bw:g}"
    if a.free_only:
        bands = pd.read_csv(os.path.join(a.out, f"bands_{tag}.csv"))
        old = os.path.join(a.out, f"free_{tag}.csv")
        if os.path.exists(old) and not os.path.exists(old.replace(".csv", "_seed0edges.csv")):
            os.rename(old, old.replace(".csv", "_seed0edges.csv"))      # keep the old table for comparison
        finish(df, a, tag, bands, None)
        return
    all_rows, all_layers = [], []
    free_m = free_modes(a.data, a)
    flags = "-".join(a.views) + ("" if a.stability else "_nostab") + ("_nordm" if a.skip_rdm else "")
    for size, d in df.groupby("size"):   # resumable: each finished size is saved, and reused on a rerun
        part = os.path.join(a.out, f"_part_{tag}_{flags}_{size}.pkl")
        if os.path.exists(part):
            r, l = pd.read_pickle(part)
            print(f"{size}: reusing {part}", flush=True)
        else:
            r, l = analyse_size(d, size, a, np.random.default_rng(0), free_m)
            pd.to_pickle((r, l), part)
        all_rows += r; all_layers += l
    bands = pd.DataFrame(all_rows); layers = pd.DataFrame(all_layers)
    bands.to_csv(os.path.join(a.out, f"bands_{tag}.csv"), index=False)
    layers.to_csv(os.path.join(a.out, f"layers_{tag}.csv"), index=False)
    finish(df, a, tag, bands, layers)


def finish(df, a, tag, bands, layers):
    """Free share F at the atlas's own band edges, then gate G1."""
    free = free_share(df, a, bands)
    pd.DataFrame(free).to_csv(os.path.join(a.out, f"free_{tag}.csv"), index=False)
    g = gate_g1(bands, free, a)
    if g is not None:
        json.dump(g, open(os.path.join(a.out, f"gate_G1_{tag}.json"), "w"), indent=1, default=float)
    n_layers = "" if layers is None else f"{len(layers)} layer rows, "
    print(f"wrote {len(bands)} band rows, {n_layers}{len(free)} free-share rows to {a.out}")


if __name__ == "__main__":
    main()
