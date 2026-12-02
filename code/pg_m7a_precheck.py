"""M7a pre-check (run 19 Nov 2026: python pg_m7a_precheck.py results/atlas_results/bands_center_unit_bw1.csv results/m7a_precheck.csv).
M7a pre-check on existing Part 1 tables (no new data).
Profile v(l) = 1 - R(l), fixed band 1-9, token view, centre+unit, bw 1, layers 0..L.
Model: v(l) = a + b * G_xi(l),  G_xi(l) = sinh(l/xi) sinh((L-l)/xi) / sinh(L/xi)
  (variance of a pinned string with restoring force, correlation length xi layers; xi -> inf gives the
   parabola l(L-l)/L of pure accumulation pinned at both ends). a, b by least squares; xi by grid.
Reports xi_hat, SSE at xi_hat vs xi -> inf, delta AIC (positive favours finite xi), and an asymmetric
exploratory fit v = a + b (1-exp(-l/xi_in)) (1-exp(-(L-l)/xi_out))."""
import sys
import numpy as np
import pandas as pd

b = pd.read_csv(sys.argv[1])
b = b[(b.view == "tok") & (b.kind == "fixed") & (b.b0 == 1) & (b.b1 == 9)]
grid = np.exp(np.linspace(np.log(0.3), np.log(300), 400))


def G(l, L, xi):
    l = np.asarray(l, float)
    with np.errstate(over="ignore"):
        if L / xi > 600:
            return np.minimum(1 - np.exp(-2 * l / xi), 1 - np.exp(-2 * (L - l) / xi)) * xi / 2  # asymptotic
        return np.sinh(l / xi) * np.sinh((L - l) / xi) / np.sinh(L / xi)


def lsq(X, y):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    return coef, float(r @ r)


def aic(sse, n, k):
    return n * np.log(max(sse, 1e-12) / n) + 2 * k


rows = []
for (size, step), s in b.groupby(["size", "step"]):
    if step < 1000:
        continue
    s = s.sort_values("layer")
    l = s.layer.values.astype(float); L = l.max(); y = 1 - s.R.values; n = len(y)
    best = (np.inf, None, None)
    for xi in grid:
        X = np.c_[np.ones(n), G(l, L, xi)]
        coef, sse = lsq(X, y)
        if coef[1] > 0 and sse < best[0]:
            best = (sse, xi, coef)
    Xp = np.c_[np.ones(n), l * (L - l) / L]
    _, sse_inf = lsq(Xp, y)
    asym = (np.inf, None, None)
    for xa in grid[::8]:
        for xb in grid[::8]:
            X = np.c_[np.ones(n), (1 - np.exp(-l / xa)) * (1 - np.exp(-(L - l) / xb))]
            coef, sse = lsq(X, y)
            if coef[1] > 0 and sse < asym[0]:
                asym = (sse, xa, xb)
    rows.append(dict(size=size, step=step, L=int(L), n=n, xi=best[1], sse_xi=best[0], sse_bridge=sse_inf,
                     dAIC=aic(sse_inf, n, 2) - aic(best[0], n, 3),
                     xi_in=asym[1], xi_out=asym[2], dAIC_asym=aic(sse_inf, n, 2) - aic(asym[0], n, 4)))
out = pd.DataFrame(rows)
out.to_csv(sys.argv[2], index=False)
pd.set_option("display.width", 200)
print(out.round(3).to_string(index=False))
