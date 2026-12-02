"""Stage B follow-up analysis (plan v5 and its 19 Nov 2026 addendum). Reads the Stage B collector output
(pg_collect.py --preset stageB) and writes per-seed tables, the M1-M8 tables, the gate and a scorecard.

Notation (all vectors are columns):
  N            number of probe token positions (2048; token view only)
  H            N x d activations of one run at one layer; prepared = centred, each row scaled to unit length
  U            N x K diffusion modes of H (pg_common.modes, bandwidth 1), column 0 the trivial mode
  band 1-9     columns 1..8 of U ("top band"); P = U_b U_b^T is its N x N projector
  overlap(A,B) = ||A^T B||_F^2 / dim(A); cc(x, c) = (x - c) / (1 - c), chance c = 8 / N for the top band
  R            mean cc-overlap of the top band between two main seeds, averaged over all pairs (as in pg_atlas)
  R_s          the same, seed s against every other main seed
  I_s, O_s     cc-overlap of seed s's top band with its own layer-0 / last-layer top band
  F            cc-overlap of a 160M/410M seed's top band with a 70M seed's top band at the same relative depth
  surplus      R - F (top band); cumulative version uses modes 1..c-1 for both R and F
  d_obs        participation ratio (sum w)^2 / sum w^2 of the observer spectrum w (collector obs_eigs)
  C(l, l')     depth covariance of seed differences (M7): mean over seeds of <P_s(l) - Pbar(l), P_s(l') - Pbar(l')>,
               with Pbar the seed-mean projector and <A, B> the sum of entrywise products. Its diagonal equals
               ((S-1)/S) * 8 * (1 - mean pairwise overlap), i.e. the atlas's 1 - R up to the chance correction.
  xi           correlation length of seed differences along depth, in layers (M7)

Stage 1 (modes; GPU if available) caches U per checkpoint, and the observed / unobserved split modes (M8).
Stage 2 (tables; CPU) reads only the cache and the small arrays in the collector files.

  python pg_followup.py --data /workspace/pg/stageB --cache /workspace/pg/stageB_modes --out /workspace/pg/stageB_res \
      --part1 bands_center_unit_bw1.csv
  python pg_followup.py --selftest            # synthetic data with planted answers (no collector output needed)
"""
import argparse
import glob
import json
import os
import re
import time
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from pg_common import (LAYERS, chance_corrected, is_main_seed, modes, overlap, prepare, rankme_alpha_from_eigs)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
K = 140                                  # modes kept (cumulative bands up to 137)
TOP = (1, 9)                             # top band
CUM_ENDS = [9, 17, 25, 41, 73, 137]      # cumulative band ends (modes 1..c-1)
KNN_K = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
SIZE_ORDER = ["14m", "31m", "70m", "160m", "410m", "1b", "1.4b"]
OBS_STEPS = [8000, 83000, 143000]


# ------------------------------------------------------------------ indexing and stage 1
def index_files(folder):
    rows = []
    for f in glob.glob(os.path.join(folder, "pythia-*_step*.npz")):
        m = re.match(r"pythia-([\w.]+?)_(.+)_step(\d+)\.npz$", os.path.basename(f))
        if m:
            rows.append(dict(size=m.group(1), label=m.group(2), step=int(m.group(3)), path=f))
    return pd.DataFrame(rows, columns=["size", "label", "step", "path"])


def cache_path(cache, size, label, step):
    return os.path.join(cache, f"modes_{size}_{label}_step{step:06d}.npz")


def participation_ratio(w):
    w = np.clip(np.asarray(w, np.float64), 0, None)
    return float(w.sum() ** 2 / max((w ** 2).sum(), 1e-300)) if np.isfinite(w).all() and w.sum() > 0 else float("nan")


def split_observed(H, V, r):
    """Observed part H V_r (N x r) and unobserved part H (I - V_r V_r^T) (N x d) of activations H (N x d)."""
    Q, _ = np.linalg.qr(np.asarray(V[:, :r], np.float64))
    Hd = np.asarray(H, np.float64)
    Ho = Hd @ Q
    return Ho, Hd - Ho @ Q.T


def dse(w, t=1):
    """Diffusion spectral entropy (Liao et al.): -sum a log a, a_i = |w_i|^t / sum_j |w_j|^t, over ALL eigenvalues."""
    a = np.abs(np.asarray(w, np.float64)) ** t
    if not np.isfinite(a).all() or a.sum() <= 0:
        return float("nan")
    a = a / a.sum(); a = a[a > 0]
    return float(-(a * np.log(a)).sum())


def top_pcs(H, k=TOP[1] - 1):
    """Scores (N x k, zero-padded if rank < k) of H on its top-k principal components (GPU when available)."""
    X = torch.as_tensor(np.asarray(H, np.float32), device=DEVICE, dtype=torch.float32 if DEVICE == "cuda" else torch.float64)
    X = X - X.mean(0)
    w, V = torch.linalg.eigh(X.T @ X)
    S = (X @ V.flip(1)[:, :k]).cpu().numpy().astype(np.float32)
    out = np.zeros((X.shape[0], k), np.float32); out[:, :S.shape[1]] = S
    return out


def cca_mean(X, Y, k, gamma=0.1):
    """Mean of the top-k canonical correlations, ridge gamma on the covariances of z-scored features (Horoi et al. 2024)."""
    X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64)
    X = (X - X.mean(0)) / (X.std(0) + 1e-8); Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-8); n = len(X)
    Sxx = X.T @ X / n + gamma * np.eye(X.shape[1]); Syy = Y.T @ Y / n + gamma * np.eye(Y.shape[1]); Sxy = X.T @ Y / n

    def isqrt(S):
        w, V = np.linalg.eigh(S); return (V / np.sqrt(np.clip(w, 1e-12, None))) @ V.T

    s = np.linalg.svd(isqrt(Sxx) @ Sxy @ isqrt(Syy), compute_uv=False)
    return float(np.mean(s[:min(k, len(s))]))


def cca_pair(Pa, Pb, ra, rb):
    """M8b-CCA for one seed pair: dimension-matched (SVCCA-style) CCA on the first k stored principal components,
    k = min(8, r_a, r_b), the same k for the observed and the unobserved part. Without matching, two INDEPENDENT
    Gaussian matrices with 512 rows give a mean top-8 canonical correlation of 0.09 at 8 columns and 0.73 at 120."""
    k = int(max(1, min(TOP[1] - 1, ra, rb)))
    return cca_mean(Pa[:, :k], Pb[:, :k], k)


def stage_modes(df, args):
    os.makedirs(args.cache, exist_ok=True)
    t0, done = time.time(), 0
    for r in df.sort_values(["size", "step", "label"]).itertuples():
        target = cache_path(args.cache, r.size, r.label, r.step)
        if os.path.exists(target):
            continue
        z = np.load(r.path)
        H = z["tok"]
        Lp1, N = H.shape[0], H.shape[1]
        k = min(K, N)
        W = np.zeros((Lp1, k), np.float32)
        Wall = np.zeros((Lp1, N), np.float32)        # v6: the full spectrum, for M10 (DSE)
        U = np.zeros((Lp1, N, k), np.float32)
        for l in range(Lp1):
            w, u = modes(H[l].astype(np.float32), bw=1.0, prep="center_unit", device=DEVICE, k=k, full_w=True)
            W[l], U[l], Wall[l] = w[:k], u, w
        extra = {}
        if "obs_vecs" in z.files and r.step in OBS_STEPS and is_main_seed(r.size, r.label):
            Uo = np.zeros((Lp1, N, TOP[1]), np.float32)
            Uu = np.zeros((Lp1, N, TOP[1]), np.float32)
            rr = np.zeros(Lp1, int)
            Po = np.zeros((Lp1, N, TOP[1] - 1), np.float32)     # v6: top principal components of each part (M8b-CCA)
            Pu = np.zeros((Lp1, N, TOP[1] - 1), np.float32)
            for l in range(Lp1):
                pr = participation_ratio(z["obs_eigs"][l])
                rr[l] = int(np.clip(round(pr) if np.isfinite(pr) else 1, 1, z["obs_vecs"].shape[-1]))
                Ho, Hu = split_observed(H[l].astype(np.float64), z["obs_vecs"][l].astype(np.float64), rr[l])
                Uo[l] = modes(Ho.astype(np.float32), bw=1.0, prep="center_unit", device=DEVICE, k=TOP[1])[1]
                Uu[l] = modes(Hu.astype(np.float32), bw=1.0, prep="center_unit", device=DEVICE, k=TOP[1])[1]
                Po[l], Pu[l] = top_pcs(Ho), top_pcs(Hu)
            extra = dict(U_obs=Uo, U_unobs=Uu, obs_r=rr, P_obs=Po, P_unobs=Pu)
        tmp = target + ".tmp.npz"
        np.savez(tmp, U=U, w=W, w_all=Wall, **extra)
        os.replace(tmp, target)
        done += 1
        print(f"modes {r.size} {r.label} step{r.step}: {Lp1} layers  ({(time.time() - t0) / done:.1f}s each)", flush=True)


# ------------------------------------------------------------------ small helpers
def cc_top(A, B, N):
    return chance_corrected(overlap(A, B), A.shape[1] / N)


def pair_mean(vals):
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def half_time(steps, x):
    """First step (linear interpolation) at which series x has covered half of its total change from steps[0] to
    steps[-1]. NaN if the total change is a rise or smaller than 0.02 in size."""
    x = np.asarray(x, float)
    total = x[-1] - x[0]
    if not np.isfinite(total) or total > -0.02:
        return float("nan")
    target = x[0] + total / 2
    for i in range(1, len(x)):
        if x[i] <= target:
            f = (x[i - 1] - target) / max(x[i - 1] - x[i], 1e-12)
            return float(steps[i - 1] + f * (steps[i] - steps[i - 1]))
    return float(steps[-1])


def window_share(steps, x, width=10000):
    """Largest change of x inside any window of `width` steps, as a share of the total change (first to last)."""
    steps, x = np.asarray(steps), np.asarray(x, float)
    total = abs(x[-1] - x[0])
    if total < 1e-9:
        return float("nan")
    best = 0.0
    for i in range(len(steps)):
        for j in range(i + 1, len(steps)):
            if steps[j] - steps[i] <= width:
                best = max(best, abs(x[j] - x[i]))
    return float(best / total)


def split_test(values):
    """Two-cluster test on sorted log values: largest consecutive gap >= half the range, both sides >= 2 seeds."""
    v = np.sort(np.log(np.asarray(values, float)))
    if len(v) < 4 or v[-1] - v[0] <= 0:
        return False, float("nan")
    gaps = np.diff(v)
    i = int(np.argmax(gaps))
    share = float(gaps[i] / (v[-1] - v[0]))
    return bool(share >= 0.5 and i + 1 >= 2 and len(v) - i - 1 >= 2), share


# ------------------------------------------------------------------ M7: depth covariance
def gram_tensor(Us):
    """Us: [S, L+1, N, m] top-band bases. Returns g[a, l, b, l'] = ||U_a(l)^T U_b(l')||_F^2."""
    S, Lp1, N, m = Us.shape
    A = np.transpose(Us, (2, 0, 1, 3)).reshape(N, S * Lp1 * m).astype(np.float64)
    G = (A.T @ A).reshape(S, Lp1, m, S, Lp1, m)
    return (G ** 2).sum(axis=(2, 5))


def depth_cov(g, idx=None):
    """C(l, l') from the gram tensor; idx = seed indices (bootstrap resample, repeats allowed)."""
    S = g.shape[0]
    idx = np.arange(S) if idx is None else np.asarray(idx)
    gi = g[np.ix_(idx, np.arange(g.shape[1]), idx, np.arange(g.shape[3]))]
    n = len(idx)
    own = np.einsum("alam->lm", gi) / n
    return own - gi.sum(axis=(0, 2)) / n ** 2


def green(L, xi):
    """Covariance of a string pinned at 0 and L with restoring force (correlation length xi); xi=inf: Brownian bridge."""
    l = np.arange(L + 1, dtype=float)
    a, b = np.minimum.outer(l, l), np.maximum.outer(l, l)
    if not np.isfinite(xi):
        return a * (L - b) / L
    with np.errstate(over="ignore", invalid="ignore"):
        if L / xi > 300:   # deep bulk: exp(-|l-l'|/xi) shape, pinned ends
            return 0.5 * xi * (np.exp(-(b - a) / xi) - np.exp(-(a + b) / xi)) * (1 - np.exp(-2 * (L - b) / xi))
        return np.sinh(a / xi) * np.sinh((L - b) / xi) / np.sinh(L / xi)


def corr(C):
    d = np.sqrt(np.clip(np.diag(C), 1e-300, None))
    return C / np.outer(d, d)


XI_GRID = np.exp(np.linspace(np.log(0.25), np.log(200), 300))


def fit_xi(C, lo=1, hi=None):
    """Fit the off-diagonal correlations of C over bulk layers lo..hi (default 1..L-1) with the pinned-string family.
    Returns xi_hat, SSE at xi_hat, SSE of the Brownian bridge (xi = inf), and xi of a stationary exp(-|dl|/xi) fit."""
    L = C.shape[0] - 1
    hi = L - 1 if hi is None else hi
    sel = np.arange(lo, hi + 1)
    if len(sel) < 3:
        return dict(xi=float("nan"), sse=float("nan"), sse_bridge=float("nan"), xi_exp=float("nan"))
    rho = corr(C)[np.ix_(sel, sel)]
    iu = np.triu_indices(len(sel), 1)
    y = rho[iu]

    def sse_for(M):
        r = corr(M)[np.ix_(sel, sel)][iu] - y
        return float(r @ r)

    sses = np.array([sse_for(green(L, xi)) for xi in XI_GRID])
    i = int(np.argmin(sses))
    dl = np.abs(np.subtract.outer(sel, sel))[iu]
    sse_exp = np.array([float(((np.exp(-dl / xi) - y) ** 2).sum()) for xi in XI_GRID])
    return dict(xi=float(XI_GRID[i]), sse=float(sses[i]), sse_bridge=sse_for(green(L, np.inf)),
                xi_exp=float(XI_GRID[int(np.argmin(sse_exp))]))


def ladder(C, lo=1, hi=None):
    L = C.shape[0] - 1
    hi = L - 1 if hi is None else hi
    sel = np.arange(lo, hi + 1)
    w, V = np.linalg.eigh(C[np.ix_(sel, sel)])
    w, V = w[::-1], V[:, ::-1]
    sines = []
    for n in (1, 2, 3):
        s = np.sin(n * np.pi * sel / L)
        sines.append(float(abs(V[:, n - 1] @ s) / (np.linalg.norm(s) + 1e-12)) if len(sel) >= n else float("nan"))
    return w, sines


# Calibrated null (added 19 Nov after the self-test): projector overlaps saturate when seeds differ a lot, which
# shortens the apparent correlation length. A planted Brownian bridge (no restoring force) at the overlap level seen
# in 410M (about 0.6-0.85) reads as xi about 13-27 and lambda1/lambda2 about 3.0-3.9 instead of xi = inf and 4.
# So every M7 statistic is compared with the same statistic on simulated data at MATCHED amplitude, same S, L, N.
def simulate_bases(S, L, N, cov, eps, rng, J=32, m=8):
    """Top-band bases U_s(l) = orth(U0 + eps * sum_j z_sj(l) E_j), z_s.j a Gaussian process along depth with covariance
    cov. Returns [S, L+1, N, m]."""
    U0 = np.linalg.qr(rng.standard_normal((N, m)))[0]
    E = rng.standard_normal((J, N, m)) * np.sqrt(m / N)
    w, V = np.linalg.eigh(cov + 1e-9 * np.eye(L + 1))
    root = V * np.sqrt(np.clip(w, 0, None))
    Z = np.einsum("lk,skj->slj", root, rng.standard_normal((S, L + 1, J)))
    B = U0[None, None] + eps * np.einsum("slj,jnm->slnm", Z, E)
    return np.linalg.qr(B)[0]


def bulk_overlap(g, lo=1, hi=None):
    """Mean raw overlap (g / m) between different seeds, averaged over bulk layers lo..hi."""
    S, Lp1 = g.shape[0], g.shape[1]
    hi = Lp1 - 2 if hi is None else hi
    off = ~np.eye(S, dtype=bool)
    vals = [g[:, l, :, l][off].mean() for l in range(lo, hi + 1)]
    return float(np.mean(vals)) / 8.0


def calibrate_eps(S, L, N, cov, target, rng, iters=14):
    lo, hi = np.log(1e-4), np.log(1.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        ov = bulk_overlap(gram_tensor(simulate_bases(S, L, N, cov, np.exp(mid), rng)))
        lo, hi = (mid, hi) if ov > target else (lo, mid)
    return float(np.exp(0.5 * (lo + hi)))


def null_stats(S, L, N, target, rng, reps=40, xi_true=np.inf):
    cov = green(L, xi_true)
    eps = calibrate_eps(S, L, N, cov, target, rng)
    xs, rs = [], []
    for _ in range(reps):
        C = depth_cov(gram_tensor(simulate_bases(S, L, N, cov, eps, rng)))
        xs.append(fit_xi(C)["xi"])
        w, _ = ladder(C)
        rs.append(w[0] / w[1] if len(w) > 1 and w[1] > 0 else np.nan)
    return np.array(xs), np.array(rs), eps


XI_CAL_GRID = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]


def calibrated_xi(xi_obs, S, L, N, target, rng, reps=8):
    """Planted xi whose median estimate, at the observed amplitude, equals the observed estimate (log interpolation)."""
    if not np.isfinite(xi_obs):
        return float("nan")
    med = [float(np.median(null_stats(S, L, N, target, rng, reps=reps, xi_true=x)[0])) for x in XI_CAL_GRID]
    med = np.maximum.accumulate(np.array(med))           # estimates rise with the planted value
    if xi_obs <= med[0]:
        return XI_CAL_GRID[0]
    if xi_obs >= med[-1]:
        return float("inf")
    return float(np.exp(np.interp(np.log(xi_obs), np.log(med + 1e-12), np.log(XI_CAL_GRID))))


def m7_for(g, L, n_boot, rng):
    C = depth_cov(g)
    fit = fit_xi(C)
    w, sines = ladder(C)
    row = dict(L=L, S=g.shape[0], xi=fit["xi"], xi_exp=fit["xi_exp"], sse_xi=fit["sse"], sse_bridge=fit["sse_bridge"],
               lam1_lam2=float(w[0] / w[1]) if len(w) > 1 and w[1] > 0 else float("nan"),
               lam_norm="|".join(f"{x / w[0]:.3f}" for x in w[:5]), sine1=sines[0], sine2=sines[1], sine3=sines[2])
    xs, rs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, g.shape[0], g.shape[0])
        if len(set(idx)) < 3:
            continue
        Cb = depth_cov(g, idx)
        xs.append(fit_xi(Cb)["xi"])
        wb, _ = ladder(Cb)
        rs.append(wb[0] / wb[1] if len(wb) > 1 and wb[1] > 0 else np.nan)
    if xs:
        row.update(xi_lo=float(np.nanpercentile(xs, 5)), xi_hi=float(np.nanpercentile(xs, 95)),
                   ratio_lo=float(np.nanpercentile(rs, 5)), ratio_hi=float(np.nanpercentile(rs, 95)))
    row["bulk_overlap"] = bulk_overlap(g)
    return row, C


def m7_null(row, N, rng, reps, with_cal):
    """Adds the matched-amplitude null (plain accumulation) and, optionally, the calibrated xi to an M7 row."""
    S, L, target = int(row["S"]), int(row["L"]), row["bulk_overlap"]
    xs, rs, eps = null_stats(S, L, N, target, rng, reps=reps)
    row.update(null_eps=eps, null_xi_p05=float(np.nanpercentile(xs, 5)), null_xi_med=float(np.nanmedian(xs)),
               null_ratio_p05=float(np.nanpercentile(rs, 5)), null_ratio_med=float(np.nanmedian(rs)),
               p_xi=float(np.mean(xs <= row["xi"])), p_ratio=float(np.mean(rs <= row["lam1_lam2"])))
    if with_cal:
        row["xi_cal"] = calibrated_xi(row["xi"], S, L, N, target, rng)
    return row


# ------------------------------------------------------------------ M5: connectivity
def knn_curve(H, ks=KNN_K):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    X = prepare(H, "center_unit").numpy()
    S = X @ X.T
    np.fill_diagonal(S, -np.inf)
    N = X.shape[0]
    ks = [min(k, N - 2) for k in ks]
    kmax = max(ks)
    order = np.argpartition(-S, kmax, axis=1)[:, :kmax]
    order = np.take_along_axis(order, np.argsort(-np.take_along_axis(S, order, 1), axis=1), 1)
    out = []
    for k in ks:
        rows = np.repeat(np.arange(N), k)
        A = coo_matrix((np.ones(N * k), (rows, order[:, :k].reshape(-1))), shape=(N, N)).tocsr()
        M = A.multiply(A.T)
        _, lab = connected_components(M, directed=False)
        out.append(float(np.bincount(lab).max() / N))
    return out


def k_crit(fracs, ks=KNN_K, level=0.5):
    for i, f in enumerate(fracs):
        if f >= level:
            if i == 0:
                return float(ks[0])
            f0 = fracs[i - 1]
            t = (level - f0) / max(f - f0, 1e-12)
            return float(np.exp(np.log(ks[i - 1]) + t * (np.log(ks[i]) - np.log(ks[i - 1]))))
    return float("nan")


# ------------------------------------------------------------------ stage 2
def load_cache(args, size, label, step):
    return np.load(cache_path(args.cache, size, label, step))


def stage_tables(df, args):
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    perseed, layers, surplus, m7rows, m8rows, knnrows = [], [], [], [], [], []
    tops = {}   # (size, step) -> {label: [L+1, N, 8]}
    for (size, step), d in sorted(df.groupby(["size", "step"]), key=lambda x: (SIZE_ORDER.index(x[0][0]) if x[0][0] in SIZE_ORDER else 99, x[0][1])):
        labels = sorted(d.label)
        main = [l for l in labels if is_main_seed(size, l)]
        cz = {l: load_cache(args, size, l, step) for l in labels}
        raw = {r.label: np.load(r.path) for r in d.itertuples()}
        U = {l: cz[l]["U"] for l in labels}
        Lp1, N = U[labels[0]].shape[0], U[labels[0]].shape[1]
        L = Lp1 - 1
        top = {l: U[l][:, :, TOP[0]:TOP[1]] for l in labels}
        tops[(size, step)] = top
        # per seed, per layer
        for l in labels:
            z = raw[l]
            for layer in range(Lp1):
                others = [o for o in main if o != l]
                rk, al = rankme_alpha_from_eigs(z["cov_eigs"][layer])
                ce = z["cov_eigs"][layer].astype(np.float64)
                row = dict(size=size, label=l, main=l in main, step=step, layer=layer, L=L,
                           R_s=pair_mean([cc_top(top[l][layer], top[o][layer], N) for o in others]) if others else float("nan"),
                           I_s=cc_top(top[l][layer], U[l][0][:, 1:TOP[1]], N),
                           O_s=cc_top(top[l][layer], U[l][L][:, 1:TOP[1]], N),
                           rankme_all=rk, alpha_all=al, top_eig_frac=float(ce[0] / max(ce.sum(), 1e-300)),
                           doc_loss=float(np.mean(z["doc_loss"])))
                if "lens_loss" in z.files:
                    row["lens_loss"] = float(np.mean(z["lens_loss"][layer]))
                if "obs_eigs" in z.files:
                    row["d_obs"] = participation_ratio(z["obs_eigs"][layer])
                if "w_all" in cz[l].files:                     # v6: M10 (t = 1 registered, t = 2 side table)
                    row["dse1"] = dse(cz[l]["w_all"][layer], 1)
                    row["dse2"] = dse(cz[l]["w_all"][layer], 2)
                perseed.append(row)
        # per layer (main seeds)
        pairs = list(combinations(main, 2))
        for layer in range(Lp1):
            row = dict(size=size, step=step, layer=layer, L=L, n_main=len(main),
                       R=pair_mean([cc_top(top[a][layer], top[b][layer], N) for a, b in pairs]) if pairs else float("nan"),
                       I=pair_mean([cc_top(top[l][layer], U[l][0][:, 1:TOP[1]], N) for l in (main or labels)]),
                       O=pair_mean([cc_top(top[l][layer], U[l][L][:, 1:TOP[1]], N) for l in (main or labels)]))
            for c in CUM_ENDS:
                if c <= U[labels[0]].shape[2]:
                    row[f"Rcum{c}"] = pair_mean([cc_top(U[a][layer][:, 1:c], U[b][layer][:, 1:c], N) for a, b in pairs]) if pairs else float("nan")
            layers.append(row)
        # M7 depth covariance (seeded sizes only)
        if len(main) >= 3 and Lp1 >= 5:
            Us = np.stack([top[l] for l in main])
            g = gram_tensor(Us)
            m7, C = m7_for(g, L, args.boot, rng)
            if step in args.m7_null_steps:
                m7 = m7_null(m7, N, rng, args.null_reps, with_cal=(step == 8000))
            m7rows.append(dict(size=size, step=step, **m7))
            np.save(os.path.join(args.out, f"m7_cov_{size}_step{step:06d}.npy"), C)
        # M8 observed / unobserved split
        if all("U_obs" in cz[l].files for l in main) and len(main) >= 2:
            for layer in range(Lp1):
                ro = pair_mean([cc_top(cz[a]["U_obs"][layer][:, 1:], cz[b]["U_obs"][layer][:, 1:], N) for a, b in pairs])
                ru = pair_mean([cc_top(cz[a]["U_unobs"][layer][:, 1:], cz[b]["U_unobs"][layer][:, 1:], N) for a, b in pairs])
                row = dict(size=size, step=step, layer=layer, L=L, R_obs=ro, R_unobs=ru,
                           r_mean=float(np.mean([cz[l]["obs_r"][layer] for l in main])))
                if all("P_obs" in cz[l].files for l in main):    # v6: M8b-CCA
                    r_ = {l: int(cz[l]["obs_r"][layer]) for l in main}
                    row["CCA_obs"] = pair_mean([cca_pair(cz[a]["P_obs"][layer], cz[b]["P_obs"][layer], r_[a], r_[b]) for a, b in pairs])
                    row["CCA_unobs"] = pair_mean([cca_pair(cz[a]["P_unobs"][layer], cz[b]["P_unobs"][layer], r_[a], r_[b]) for a, b in pairs])
                m8rows.append(row)
        # M5 connectivity (main seeds, up to args.knn_seeds of them)
        if step in args.knn_steps:
            for l in main[:args.knn_seeds] if main else labels[:1]:
                H = raw[l]["tok"]
                for layer in range(Lp1):
                    fr = knn_curve(H[layer].astype(np.float32))
                    knnrows.append(dict(size=size, label=l, step=step, layer=layer, L=L, k_crit=k_crit(fr),
                                        **{f"frac_k{k}": f for k, f in zip(KNN_K, fr)}))
        print(f"tables {size} step{step}: {len(labels)} runs ({len(main)} main), {Lp1} layers", flush=True)
    # free share and surplus (needs 70M at the same step)
    for (size, step), top in tops.items():
        if size not in ("160m", "410m") or ("70m", step) not in tops:
            continue
        small = {l: t for l, t in tops[("70m", step)].items() if is_main_seed("70m", l)}
        big = {l: t for l, t in top.items() if is_main_seed(size, l)}
        Ub = {l: load_cache(args, size, l, step)["U"] for l in big}
        Us = {l: load_cache(args, "70m", l, step)["U"] for l in small}
        Lb, Ls = next(iter(big.values())).shape[0] - 1, next(iter(small.values())).shape[0] - 1
        N = next(iter(big.values())).shape[1]
        for layer in range(1, Lb + 1):
            sl = int(round(layer * Ls / Lb))
            row = dict(size=size, step=step, layer=layer, small_layer=sl,
                       F=pair_mean([cc_top(big[a][layer], small[b][sl], N) for a in big for b in small]))
            for c in CUM_ENDS:
                if c <= next(iter(Ub.values())).shape[2]:
                    row[f"Fcum{c}"] = pair_mean([cc_top(Ub[a][layer][:, 1:c], Us[b][sl][:, 1:c], N) for a in Ub for b in Us])
            surplus.append(row)
    out = {}
    for name, rows in (("perseed", perseed), ("layers", layers), ("free", surplus), ("m7_depth", m7rows),
                       ("m8_observer", m8rows), ("m5_knn", knnrows)):
        t = pd.DataFrame(rows)
        t.to_csv(os.path.join(args.out, f"followup_{name}.csv"), index=False)
        out[name] = t
    return out


# ------------------------------------------------------------------ zones, gate, scorecard
def zones(layers, perseed):
    rows = []
    for (size, step), t in layers.groupby(["size", "step"]):
        t = t.sort_values("layer")
        L = int(t.L.iloc[0])
        I, O, R = t.I.values, t.O.values, t.R.values
        reach50 = next((l for l in range(1, L + 1) if I[l] < 0.5), np.nan)
        reach25 = next((l for l in range(1, L + 1) if I[l] < 0.25), np.nan)
        out_reach = 0
        for l in range(L, -1, -1):
            if O[l] > 0.5:
                out_reach += 1
            else:
                break
        interior_io = [l for l in range(1, L) if I[l] < 0.25 and O[l] < 0.5]
        interior_r = [l for l in interior_io if np.isfinite(R[l]) and R[l] >= 0.7]
        rows.append(dict(size=size, step=step, L=L, input_reach50=reach50, input_reach25=reach25, output_reach=out_reach,
                         interior_io=len(interior_io), interior_io_layers=",".join(map(str, interior_io)),
                         interior_R=len(interior_r) if np.isfinite(R[1:L]).any() else np.nan,
                         interior_R_layers=",".join(map(str, interior_r))))
    return pd.DataFrame(rows)


def typical(perseed, size, step, layer, label="seed0"):
    t = perseed[(perseed["size"] == size) & (perseed.step == step) & (perseed.layer == layer) & perseed["main"]]
    if label not in set(t.label) or len(t) < 3:
        return False
    rk = t.set_index("label").rankme_all
    rs = t.set_index("label").R_s
    return bool(rk.min() < rk[label] < rk.max() and rs[label] > rs.min())


def gate(layers, free, perseed):
    final = 143000
    t = layers[(layers["size"] == "410m")].merge(free[free["size"] == "410m"][["step", "layer", "F"]], on=["step", "layer"])
    res = {}
    for step in (final, 83000):
        s = t[t.step == step].copy()
        s["surplus"] = s.R - s.F
        ok = s[(s.R >= 0.6)]
        ok = ok[[typical(perseed, "410m", step, int(l)) for l in ok.layer]] if len(ok) else ok
        res[step] = ok.sort_values("surplus", ascending=False).head(1)
    best_final = res[final]
    best_83 = res[83000]
    s_final = float(best_final.surplus.iloc[0]) if len(best_final) else float("nan")
    s_83 = float(best_83.surplus.iloc[0]) if len(best_83) else float("nan")
    use_83 = (not np.isfinite(s_final) or s_final < 0.2) and np.isfinite(s_83) and s_83 >= 0.2
    ck = 83000 if use_83 else final
    chosen = best_83 if use_83 else best_final
    s = t[t.step == ck]
    early = s[s.layer <= int(s.L.max()) // 3].sort_values("F", ascending=False).head(1)
    return dict(teacher_checkpoint=ck,
                teacher_layer=int(chosen.layer.iloc[0]) if len(chosen) else None,
                teacher_surplus=float(chosen.surplus.iloc[0]) if len(chosen) else None,
                teacher_R=float(chosen.R.iloc[0]) if len(chosen) else None,
                free_control_layer=int(early.layer.iloc[0]) if len(early) else None,
                free_control_F=float(early.F.iloc[0]) if len(early) else None,
                surplus_final_best=s_final, surplus_83k_best=s_83,
                rule="layer maximising top-band R - F with R >= 0.6 and seed 0 typical; final unless the surplus "
                     "(>= 0.2) exists only at 83k; control = early layer (<= depth/3) with highest F")


def verdict(value, ok, bad=None):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "NO DATA"
    if ok:
        return "PASS"
    if bad is None or bad:
        return "FAIL"
    return "UNDECIDED"


def scorecard(T, part1=None):
    ps, ly, fr, m7, m8, kn = (T[k] for k in ("perseed", "layers", "free", "m7_depth", "m8_observer", "m5_knn"))
    sc = []
    final = 143000
    big = ps[(ps["size"] == "410m") & ps["main"]] if len(ps) else ps
    # M1 seed 0 typical; rank split
    if len(big):
        f = big[(big.step == final) & big.layer.between(5, 16)]
        n_l = f.layer.nunique()
        nt = sum(typical(ps, "410m", final, l) for l in range(5, 17))
        splits = [split_test(g.rankme_all.values)[0] for _, g in f.groupby("layer")]
        sc.append(dict(id="M1a", test="410M final, layers 5-16: seed 0 neither min nor max RankMe and not lowest R_s",
                       value=f"{nt} of {n_l}", threshold=">= 10 of 12", verdict=verdict(float(n_l) if n_l == 12 else float("nan"), nt >= 10)))
        ns = int(np.sum(splits))
        sc.append(dict(id="M1b", test="410M final, layers 5-16: two-cluster split of RankMe across main seeds",
                       value=f"{ns} of {len(splits)}", threshold=">= 6 of 12", verdict=verdict(float(n_l) if n_l == 12 else float("nan"), ns >= 6)))
        # M2 sharpness (83k-113k), B1 (O before R)
        win = [83000, 88000, 93000, 98000, 103000, 108000, 113000]
        l23 = ly[(ly["size"] == "410m") & (ly.layer == 23) & ly.step.isin(win)].sort_values("step")
        share = window_share(l23.step.values, l23.R.values) if len(l23) == len(win) else float("nan")
        sc.append(dict(id="M2", test="410M layer 23, R: largest change inside 10k steps / change 83k-113k",
                       value=round(share, 3), threshold=">= 0.6", verdict=verdict(share, share >= 0.6)))
        b1_steps = [53000, 63000, 73000, 83000, 88000, 93000, 98000, 103000, 108000, 113000]
        for layer in (23, 20):
            n_ok, n_def = 0, 0
            for lab, g in big[(big.layer == layer) & big.step.isin(b1_steps)].groupby("label"):
                g = g.sort_values("step")
                if len(g) < len(b1_steps):
                    continue
                tO, tR = half_time(g.step.values, g.O_s.values), half_time(g.step.values, g.R_s.values)
                if np.isfinite(tO) and np.isfinite(tR):
                    n_def += 1
                    n_ok += tO <= tR
            sc.append(dict(id=f"B1-L{layer}", test=f"410M layer {layer}, per seed: half-drop of O_s at or before half-drop of R_s (53k-113k)",
                           value=f"{n_ok} of {n_def}", threshold=">= 75% of seeds with both drops",
                           verdict=verdict(n_def if n_def else float("nan"), n_def > 0 and n_ok >= 0.75 * n_def)))
        # B3 logit lens
        if "lens_loss" in big:
            n_ok, n_tot = 0, 0
            for lab, g in big[big.step.isin([83000, 113000])].groupby("label"):
                a = g[(g.step == 83000) & g.layer.between(17, 23)].lens_loss.mean()
                b = g[(g.step == 113000) & g.layer.between(17, 23)].lens_loss.mean()
                fa = g[g.step == 83000].doc_loss.mean(); fb = g[g.step == 113000].doc_loss.mean()
                if np.isfinite(a) and np.isfinite(b):
                    n_tot += 1
                    n_ok += (b > a) and (fb < fa)
            sc.append(dict(id="B3/M6", test="410M per seed: mean logit-lens loss of layers 17-23 rises 83k->113k while the model loss falls",
                           value=f"{n_ok} of {n_tot}", threshold=">= 75% of seeds",
                           verdict=verdict(n_tot if n_tot else float("nan"), n_tot > 0 and n_ok >= 0.75 * n_tot)))
    # M3 surplus at 83k
    if len(fr):
        s = ly.merge(fr[["size", "step", "layer", "F"]], on=["size", "step", "layer"])
        s83 = s[(s["size"] == "410m") & (s.step == 83000) & s.layer.between(11, 16)]
        n = int(((s83.R - s83.F) >= 0.2).sum())
        sc.append(dict(id="M3", test="410M at 83k, layers 11-16: top-band R - F >= 0.2", value=f"{n} of {len(s83)}",
                       threshold=">= 4 of 6", verdict=verdict(len(s83) or float("nan"), n >= 4)))
    # M4 zones
    z = zones(ly, ps)
    zf = z[z.step == final].set_index("size")
    if {"1b", "1.4b"} <= set(zf.index):
        a, b = zf.loc["1b", "interior_io"], zf.loc["1.4b", "interior_io"]
        sc.append(dict(id="M4a", test="final step, interior free of both boundaries (I < 0.25, O < 0.5): 1B (16 layers) narrower than 1.4B (24)",
                       value=f"{a} vs {b}", threshold="1B < 1.4B", verdict=verdict(float(a), a < b)))
    six = [s for s in ("14m", "31m", "70m") if s in zf.index]
    if six:
        widths = [zf.loc[s, "interior_R"] for s in six]
        none = all((not np.isfinite(w)) or w == 0 for w in widths)
        sc.append(dict(id="M4b", test="final step, 6-layer models (14M, 31M, 70M): no interior with R >= 0.7",
                       value=",".join(f"{s}:{w}" for s, w in zip(six, widths)), threshold="all 0",
                       verdict=verdict(float(len(six)), none)))
    seeded = [s for s in ("70m", "160m", "1b", "410m", "1.4b") if s in zf.index]
    if len(seeded) >= 3:
        Ls = [int(zf.loc[s, "L"]) for s in seeded]
        frac = [zf.loc[s, "input_reach50"] / zf.loc[s, "L"] for s in seeded]
        from scipy.stats import spearmanr
        rho = float(spearmanr(Ls, frac).correlation)
        sc.append(dict(id="B2", test="final step: input reach (first layer with I < 0.5) / depth falls with depth",
                       value=round(rho, 3), threshold="Spearman < 0", verdict=verdict(rho, rho < 0)))
    # M5 connectivity (exploratory null)
    if len(kn):
        med = kn.groupby(["size", "step", "layer"]).k_crit.median().reset_index()
        sc.append(dict(id="M5", test="k_crit (mutual kNN, largest cluster >= 0.5) by size, mid layer, final step (exploratory; null expected)",
                       value="; ".join(f"{s}:{med[(med['size'] == s) & (med.step == final) & (med.layer == int(LAYERS.get(s, 6)) // 2)].k_crit.mean():.2f}"
                                       for s in SIZE_ORDER if s in set(med["size"])), threshold="read only", verdict="EXPLORATORY"))
    # M7
    if len(m7):
        def get(size, step, col):
            t = m7[(m7["size"] == size) & (m7.step == step)]
            return float(t[col].iloc[0]) if len(t) and col in t else float("nan")
        xi, p5, med = get("410m", 8000, "xi"), get("410m", 8000, "null_xi_p05"), get("410m", 8000, "null_xi_med")
        sc.append(dict(id="M7b", test="410M at 8k: correlation length xi of seed differences along depth vs the matched-amplitude "
                                      "plain-accumulation null (same seeds, layers, tokens, mean overlap)",
                       value=f"xi {xi:.2f}; null 5th pct {p5:.2f}, median {med:.2f}",
                       threshold="xi < null 5th pct: PASS; xi >= null median: FAIL; else UNDECIDED",
                       verdict=verdict(p5, xi < p5, xi >= med)))
        r, rp5, rmed = get("410m", 8000, "lam1_lam2"), get("410m", 8000, "null_ratio_p05"), get("410m", 8000, "null_ratio_med")
        sc.append(dict(id="M7c", test="410M at 8k: ladder lambda1 / lambda2 of C over layers 1-23 vs the same null",
                       value=f"{r:.3f}; null 5th pct {rp5:.3f}, median {rmed:.3f}",
                       threshold="ratio < null 5th pct: PASS (flat top); ratio >= null median: FAIL; else UNDECIDED",
                       verdict=verdict(rp5, r < rp5, r >= rmed)))
        x4, x1 = get("410m", 8000, "xi_cal"), get("160m", 8000, "xi_cal")
        q = x4 / x1 if np.isfinite(x4) and np.isfinite(x1) and x1 > 0 else float("nan")
        sc.append(dict(id="M7d", test="8k: calibrated xi(410M) / calibrated xi(160M) (depth ratio 2; calibration = planted xi "
                                      "giving the observed estimate at the observed amplitude)",
                       value=f"{q:.3f} ({x4:.2f} / {x1:.2f})",
                       threshold="< 1.5 PASS (fixed length in layers); > 1.7 FAIL (scales with depth); else UNDECIDED",
                       verdict=verdict(q, q < 1.5, q > 1.7)))
    # M2b (optional --lr-timing data): late-zone half-drop step by size; an absolute-LR threshold predicts 410M first
    zone = {"70m": [4], "160m": [7, 8, 9, 10], "410m": list(range(17, 24))}
    t_half = {}
    for size, lys in zone.items():
        t = ly[(ly["size"] == size) & ly.layer.isin(lys) & (ly.step >= 83000)].groupby("step").R.mean()
        if len(t) >= 4:
            t_half[size] = half_time(t.index.values, t.values)
    if len(t_half) == 3:
        order_ok = t_half["410m"] < t_half["160m"] < t_half["70m"]
        sc.append(dict(id="M2b", test="late-zone R half-drop step after 83k (70M L4; 160M L7-10; 410M L17-23)",
                       value="; ".join(f"{k}:{v:.0f}" for k, v in t_half.items()), threshold="410M < 160M < 70M",
                       verdict=verdict(min(t_half.values()), order_ok)))
    # M8b-d, M8b-CCA M9, M10a-b: thresholds written 20-21 Nov before any Stage B data
    sc += scorecard_v6(ps, m8, final)
    # identity with Part 1
    if part1 is not None:
        if "view" in part1:      # full Part 1 bands table; else the shipped extract part1_R_top_band.csv
            part1 = part1[(part1.view == "tok") & (part1.kind == "fixed") & (part1.b0 == 1) & (part1.b1 == 9)]
        p = part1[["size", "step", "layer", "R"]]
        j = ly.merge(p, on=["size", "step", "layer"], suffixes=("", "_part1"))
        d = float(np.nanmax(np.abs(j.R - j.R_part1))) if len(j) else float("nan")
        sc.append(dict(id="CHECK", test="R (top band) re-measured vs the Part 1 atlas at shared size/step/layer",
                       value=f"max |diff| {d:.4f} over {len(j)} rows", threshold="< 0.02", verdict=verdict(d, d < 0.02)))
    return pd.DataFrame(sc), z


def scorecard_v6(ps, m8, final=143000):
    sc = []
    late, bulk = list(range(17, 24)), list(range(5, 14))

    def m8at(step, lys):
        if not len(m8):
            return m8
        return m8[(m8["size"] == "410m") & (m8.step == step) & m8.layer.isin(lys)].sort_values("layer")

    t = m8at(final, late)
    if len(t):
        d = (t.R_obs - t.R_unobs).values; n = int((d > 0).sum())
        sc.append(dict(id="M8b", test="410M final, layers 17-23: R_obs - R_unobs (observed minus free part)",
                       value=f"{n} of {len(d)} > 0; mean {np.mean(d):+.3f}", threshold="> 0 in >= 5 of 7 and mean >= 0.05",
                       verdict=verdict(float(len(d)) if len(d) == 7 else float("nan"), n >= 5 and np.mean(d) >= 0.05)))
        if "CCA_obs" in t:
            dc = (t.CCA_obs - t.CCA_unobs).values; nc = int((dc > 0).sum())
            sc.append(dict(id="M8b-CCA", test="410M final, layers 17-23: dimension-matched CCA, observed minus free part",
                           value=f"{nc} of {len(dc)} > 0; mean {np.nanmean(dc):+.3f}", threshold="> 0 in >= 5 of 7",
                           verdict=verdict(float(len(dc)) if len(dc) == 7 and np.isfinite(dc).all() else float("nan"), nc >= 5)))
    a, b = m8at(83000, late), m8at(final, late)
    if len(a) == 7 and len(b) == 7:
        x = float(np.mean((b.R_unobs.values - a.R_unobs.values) - (b.R_obs.values - a.R_obs.values)))
        sc.append(dict(id="M8c", test="410M layers 17-23, 83k -> 143k: change in R_unobs minus change in R_obs (layer mean)",
                       value=f"{x:+.3f}", threshold="<= -0.03 (the free part loses more agreement)", verdict=verdict(x, x <= -0.03)))
    t = m8at(8000, bulk)
    if len(t):
        n = int((t.R_obs > t.R_unobs).sum())
        sc.append(dict(id="M8d", test="410M 8k, layers 5-13: R_obs - R_unobs", value=f"{n} of {len(t)} > 0",
                       threshold="> 0 in >= 7 of 9", verdict=verdict(float(len(t)) if len(t) == 9 else float("nan"), n >= 7)))
    # M9: seed-mean top-eigenvalue share of the activation covariance, last quarter of layers, 143k / 8k
    if len(ps):
        main = ps[ps["main"]]
        ratios = {}
        for size in ("70m", "160m", "410m", "1b", "1.4b"):
            g = main[main["size"] == size]
            if not len(g):
                continue
            L = int(g.L.iloc[0]); lys = [l for l in range(1, L + 1) if l >= int(np.ceil(0.75 * L))]
            v = {s: g[(g.step == s) & g.layer.isin(lys)].top_eig_frac.mean() for s in (8000, final)}
            ratios[size] = v[final] / v[8000] if np.isfinite(v[8000]) and v[8000] > 0 else float("nan")
        ok = (all(ratios.get(s, np.nan) >= 1.5 for s in ("70m", "160m", "410m"))
              and all(ratios.get(s, np.nan) < 1.2 for s in ("1b", "1.4b")))
        have = len(ratios) == 5 and all(np.isfinite(list(ratios.values())))
        sc.append(dict(id="M9", test="top-eigenvalue share (seed mean, last quarter of layers), 143k / 8k",
                       value="; ".join(f"{k} {v:.2f}" for k, v in ratios.items()),
                       threshold=">= 1.5 in 70M, 160M, 410M and < 1.2 in 1B, 1.4B", verdict=verdict(1.0 if have else float("nan"), ok)))
        # M10: diffusion spectral entropy (t = 1), seed mean, 410M
        if "dse1" in main:
            g = main[main["size"] == "410m"].groupby(["step", "layer"]).dse1.mean()

            def at(step, lys):
                return np.array([g.get((step, l), np.nan) for l in lys])

            lo, hi = at(83000, late), at(113000, late)
            n = int(np.sum(hi < lo))
            sc.append(dict(id="M10a", test="410M layers 17-23: DSE (t = 1, seed mean) at 113k vs 83k",
                           value=f"lower at 113k in {n} of 7; mean change {np.nanmean(hi - lo):+.3f}", threshold="lower in >= 5 of 7",
                           verdict=verdict(1.0 if np.isfinite(lo).all() and np.isfinite(hi).all() else float("nan"), n >= 5)))
            e8, e83 = at(8000, bulk), at(83000, bulk)
            n = int(np.sum(e83 > e8))
            sc.append(dict(id="M10b", test="410M layers 5-13: DSE (t = 1, seed mean) at 83k vs 8k",
                           value=f"higher at 83k in {n} of 9; mean change {np.nanmean(e83 - e8):+.3f}", threshold="higher in >= 7 of 9",
                           verdict=verdict(1.0 if np.isfinite(e8).all() and np.isfinite(e83).all() else float("nan"), n >= 7)))
            if "dse2" in main:
                g2 = main[main["size"] == "410m"].groupby(["step", "layer"]).dse2.mean()
                s2 = lambda st, lys: np.array([g2.get((st, l), np.nan) for l in lys])
                sc.append(dict(id="M10-t2", test="side table, not scored: same two comparisons at t = 2",
                               value=f"a: lower in {int(np.sum(s2(113000, late) < s2(83000, late)))} of 7; "
                                     f"b: higher in {int(np.sum(s2(83000, bulk) > s2(8000, bulk)))} of 9",
                               threshold="-", verdict="EXPLORATORY"))
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--cache")
    ap.add_argument("--out")
    ap.add_argument("--part1", default=None, help="Part 1 bands table (bands_center_unit_bw1.csv) for the identity check")
    ap.add_argument("--stage", choices=["all", "modes", "tables"], default="all")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--null-reps", type=int, default=40, help="M7 matched-amplitude null replicates")
    ap.add_argument("--m7-null-steps", type=int, nargs="*", default=[8000, 83000, 143000])
    ap.add_argument("--knn-seeds", type=int, default=4)
    ap.add_argument("--knn-steps", type=int, nargs="*", default=[8000, 83000, 113000, 143000])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        from pg_followup_selftest import run_all
        run_all()
        return
    df = index_files(a.data)
    print(f"{len(df)} checkpoints in {a.data}", flush=True)
    if a.stage in ("all", "modes"):
        stage_modes(df, a)
    if a.stage in ("all", "tables"):
        T = stage_tables(df, a)
        part1 = pd.read_csv(a.part1) if a.part1 and os.path.exists(a.part1) else None
        sc, z = scorecard(T, part1)
        z.to_csv(os.path.join(a.out, "followup_zones.csv"), index=False)
        sc.to_csv(os.path.join(a.out, "scorecard_stageB.csv"), index=False)
        try:
            g = gate(T["layers"], T["free"], T["perseed"])
        except Exception as error:   # e.g. no 410M final step in a partial run
            g = {"error": f"{type(error).__name__}: {error}"}
        with open(os.path.join(a.out, "gate_stageB.json"), "w") as f:
            json.dump(g, f, indent=1, default=float)
        pd.set_option("display.width", 220, "display.max_colwidth", 120)
        print(sc.to_string(index=False))
        print("gate:", json.dumps(g, default=float))


if __name__ == "__main__":
    main()
