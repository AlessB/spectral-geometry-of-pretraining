"""Offline tests of pg_followup.py with planted answers (no collector output, no GPU, no internet).

  python pg_followup.py --selftest     (or: python pg_followup_selftest.py)

Each check prints PASS/FAIL; the run ends with FOLLOWUP SELF-TEST PASSED or raises."""
import numpy as np
import pandas as pd

import pg_followup as F

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def planted_bases(S, L, N, cov, J=16, eps=0.05, seed=0):
    """Top-band bases U_s(l) (N x 8) whose seed differences follow a Gaussian process along depth with covariance
    `cov` ((L+1) x (L+1)): U_s(l) = orth(U0 + eps * sum_j z_sj(l) E_j)."""
    rng = np.random.default_rng(seed)
    U0 = np.linalg.qr(rng.standard_normal((N, 8)))[0]
    E = [rng.standard_normal((N, 8)) / np.sqrt(N) * np.sqrt(8) for _ in range(J)]
    A = cov + 1e-9 * np.eye(L + 1)
    w, V = np.linalg.eigh(A)
    root = V * np.sqrt(np.clip(w, 0, None))
    out = np.zeros((S, L + 1, N, 8))
    for s in range(S):
        Z = root @ rng.standard_normal((L + 1, J))
        for l in range(L + 1):
            B = U0 + eps * sum(Z[l, j] * E[j] for j in range(J))
            out[s, l] = np.linalg.qr(B)[0]
    return out


def test_m7():
    L, N, S = 24, 300, 8
    # 1. diagonal identity: diag C = ((S-1)/S) * 8 * (1 - mean pairwise overlap)
    Us = planted_bases(S, L, N, F.green(L, 4.0), seed=1)
    g = F.gram_tensor(Us)
    C = F.depth_cov(g)
    ov = np.array([[np.mean([g[a, l, b, l] / 8 for a in range(S) for b in range(S) if a != b])] for l in range(L + 1)])[:, 0]
    want = (S - 1) / S * 8 * (1 - ov)
    check("M7 diagonal identity", np.allclose(np.diag(C), want, atol=1e-10), f"max err {np.max(np.abs(np.diag(C) - want)):.1e}")
    # 2. planted correlation lengths are recovered, bridge is told apart
    rng = np.random.default_rng(5)
    for xi_true in (2.0, 4.0):
        est = []
        for rep in range(3):
            Us = planted_bases(S, L, N, F.green(L, xi_true), seed=10 + rep + int(10 * xi_true))
            est.append(F.fit_xi(F.depth_cov(F.gram_tensor(Us)))["xi"])
        med = float(np.median(est))
        check(f"M7 planted xi = {xi_true}: recovered within x1.5", xi_true / 1.5 <= med <= xi_true * 1.5, f"estimates {np.round(est, 2)}")
    est, ratios = [], []
    for rep in range(3):   # small amplitude (mean overlap about 0.95): the plain estimator reads a bridge correctly
        Us = planted_bases(S, L, N, F.green(L, np.inf), J=64, eps=0.003, seed=40 + rep)
        C = F.depth_cov(F.gram_tensor(Us))
        est.append(F.fit_xi(C)["xi"])
        w, _ = F.ladder(C)
        ratios.append(w[0] / w[1])
    check("M7 planted bridge, small amplitude: xi >= L", np.median(est) >= L, f"estimates {np.round(est, 1)}")
    check("M7 planted bridge, small amplitude: lambda1/lambda2 > 3", np.median(ratios) > 3, f"ratios {np.round(ratios, 2)}")
    ratios = []
    for rep in range(3):
        Us = planted_bases(S, L, N, F.green(L, 3.0), seed=60 + rep)
        w, sines = F.ladder(F.depth_cov(F.gram_tensor(Us)))
        ratios.append(w[0] / w[1])
    check("M7 planted xi = 3: lambda1/lambda2 < 2", np.median(ratios) < 2, f"ratios {np.round(ratios, 2)}")
    # 3. bootstrap interval brackets the truth
    Us = planted_bases(S, L, N, F.green(L, 3.0), seed=77)
    row, _ = F.m7_for(F.gram_tensor(Us), L, 200, rng)
    check("M7 bootstrap 90% interval contains planted xi = 3", row["xi_lo"] <= 3 <= row["xi_hi"],
          f"xi {row['xi']:.2f} [{row['xi_lo']:.2f}, {row['xi_hi']:.2f}]")


def test_m7_calibrated():
    """Realistic amplitude (mean overlap 0.75, as in 410M mid-depth): the plain estimator is biased, the matched null
    is not. A planted bridge must not PASS; a planted xi = 3 must PASS; calibrated xi recovers the planted value."""
    L, N, S, target = 24, 512, 8, 0.75
    rng = np.random.default_rng(11)
    verdicts = {"bridge": [], "xi3": []}
    for kind, xi in (("bridge", np.inf), ("xi3", 3.0)):
        eps = F.calibrate_eps(S, L, N, F.green(L, xi), target, rng)
        for rep in range(5):
            g = F.gram_tensor(F.simulate_bases(S, L, N, F.green(L, xi), eps, rng))
            row, _ = F.m7_for(g, L, 0, rng)
            row = F.m7_null(row, N, rng, reps=30, with_cal=False)
            verdicts[kind].append((row["xi"] < row["null_xi_p05"], row["lam1_lam2"] < row["null_ratio_p05"],
                                   round(row["xi"], 1), round(row["null_xi_p05"], 1), round(row["bulk_overlap"], 2)))
    nb = sum(v[0] or v[1] for v in verdicts["bridge"])
    n3 = sum(v[0] and v[1] for v in verdicts["xi3"])
    check("M7 calibrated: planted bridge at overlap 0.75 passes M7b or M7c in <= 1 of 5", nb <= 1, str(verdicts["bridge"]))
    check("M7 calibrated: planted xi = 3 at overlap 0.75 passes M7b and M7c in >= 4 of 5", n3 >= 4, str(verdicts["xi3"]))
    eps = F.calibrate_eps(S, L, N, F.green(L, 3.0), target, rng)
    g = F.gram_tensor(F.simulate_bases(S, L, N, F.green(L, 3.0), eps, rng))
    row, _ = F.m7_for(g, L, 0, rng)
    cal = F.calibrated_xi(row["xi"], S, L, N, row["bulk_overlap"], rng, reps=6)
    check("M7 calibrated xi recovers planted 3 within x1.5 at overlap 0.75", 2 <= cal <= 4.5, f"raw {row['xi']:.2f} -> calibrated {cal:.2f}")


def test_split_and_timing():
    ok, share = F.split_test([200, 210, 230, 250, 20, 22, 25, 27])
    check("M1 split detected in planted two-cluster RankMe", ok, f"gap share {share:.2f}")
    ok2, share2 = F.split_test(np.exp(np.random.default_rng(3).normal(5, 0.2, 8)))
    check("M1 no split in one-cluster RankMe", not ok2, f"gap share {share2:.2f}")
    ok3, _ = F.split_test([200, 210, 230, 250, 255, 260, 265, 20])
    check("M1 single outlier is not a split", not ok3)
    steps = np.array([53000, 63000, 73000, 83000, 88000, 93000, 98000, 103000, 108000, 113000])
    O = np.where(steps < 70000, 0.66, 0.40)
    R = np.where(steps < 95000, 0.76, 0.45)
    tO, tR = F.half_time(steps, O), F.half_time(steps, R)
    check("B1 half-drop timing: planted O before R", tO < tR, f"tO {tO:.0f}, tR {tR:.0f}")
    check("B1 half-drop of a flat series is undefined", np.isnan(F.half_time(steps, np.full(len(steps), 0.5))))
    win = np.array([83000, 88000, 93000, 98000, 103000, 108000, 113000])
    step_drop = np.where(win < 96000, 0.74, 0.46)
    lin = np.linspace(0.74, 0.46, len(win))
    check("M2 step drop: window share 1", abs(F.window_share(win, step_drop) - 1) < 1e-9)
    check("M2 linear drop: window share 1/3", abs(F.window_share(win, lin) - 1 / 3) < 1e-9)


def test_knn():
    rng = np.random.default_rng(0)
    one = rng.standard_normal((400, 20)).astype(np.float32)
    fr = F.knn_curve(one)
    check("M5 one blob connects at small k", F.k_crit(fr) <= 6, f"k_crit {F.k_crit(fr):.2f}")
    two = np.r_[rng.standard_normal((200, 20)) + 8, rng.standard_normal((200, 20)) - 8].astype(np.float32)
    fr2 = F.knn_curve(two)
    check("M5 two separated blobs never exceed 0.55", max(fr2) <= 0.55, f"max frac {max(fr2):.2f}")


def test_gate():
    rows, free, ps = [], [], []
    for step in (83000, 143000):
        for layer in range(25):
            R = 0.8 if layer < 17 else 0.45
            Fv = 0.7 if layer < 9 else 0.35
            if layer == 14:
                R, Fv = 0.85, 0.3
            rows.append(dict(size="410m", step=step, layer=layer, L=24, R=R, I=0.1, O=0.2))
            free.append(dict(size="410m", step=step, layer=layer, F=Fv + (0.05 if layer == 6 else 0)))
            for s in range(8):
                ps.append(dict(size="410m", label=f"seed{s}", main=True, step=step, layer=layer,
                               rankme_all=100 + 10 * s if s else 135, R_s=R + 0.01 * s if s else R + 0.035))
    g = F.gate(pd.DataFrame(rows), pd.DataFrame(free), pd.DataFrame(ps))
    check("gate picks the planted teacher layer (14), final checkpoint, control layer 6",
          g["teacher_layer"] == 14 and g["teacher_checkpoint"] == 143000 and g["free_control_layer"] == 6, str(g))


def test_split_observed():
    rng = np.random.default_rng(2)
    H = rng.standard_normal((50, 12))
    V = np.linalg.qr(rng.standard_normal((12, 12)))[0]
    Ho, Hu = F.split_observed(H, V, 4)
    back = Ho @ np.linalg.qr(V[:, :4])[0].T + Hu
    check("M8 observed + unobserved parts add back to H", np.allclose(back, H))
    check("M8 unobserved part orthogonal to observed directions", np.allclose(Hu @ V[:, :4], 0, atol=1e-10))


def test_v6():
    """v6 additions: full spectrum and DSE (M10), dimension-matched CCA (M8b-CCA), scorecard rows M8b-d, M9, M10."""
    import os, tempfile, types
    from pg_common import modes
    rng = np.random.default_rng(6)
    H = rng.standard_normal((40, 10))
    w8, U8 = modes(H, k=8)
    wf, Uf = modes(H, k=8, full_w=True)
    check("v6 modes(full_w): all N eigenvalues, same top 8 and same eigenvectors", len(wf) == 40 and np.allclose(wf[:8], w8)
          and np.allclose(np.abs(Uf), np.abs(U8)))
    check("v6 DSE of eigenvalues (1, 1, 1, 0, ...) is log 3", abs(F.dse(np.r_[1, 1, 1, np.zeros(20)]) - np.log(3)) < 1e-12)
    C3 = np.repeat(np.eye(3) * 10, 30, axis=0) + 0.01 * rng.standard_normal((90, 3))
    w3, _ = modes(C3, bw=0.05, k=8, full_w=True)
    check("v6 DSE of three tight, far-apart clusters through the operator ~ log 3", abs(F.dse(w3) - np.log(3)) < 0.05, f"{F.dse(w3):.3f}")
    N = 512
    lo8 = F.cca_pair(F.top_pcs(rng.standard_normal((N, 8))), F.top_pcs(rng.standard_normal((N, 8))), 4, 4)
    lo120 = F.cca_pair(F.top_pcs(rng.standard_normal((N, 120))), F.top_pcs(rng.standard_normal((N, 120))), 4, 4)
    check("v6 matched CCA: independent noise gives the same low value at 8 and 120 columns", abs(lo8 - lo120) < 0.05 and lo120 < 0.2,
          f"{lo8:.3f} vs {lo120:.3f}")
    S3 = 5 * rng.standard_normal((N, 3))
    Xa = np.c_[S3 @ rng.standard_normal((3, 3)), rng.standard_normal((N, 117))]
    Xb = np.c_[S3 @ rng.standard_normal((3, 3)), rng.standard_normal((N, 117))]
    hi = F.cca_pair(F.top_pcs(Xa), F.top_pcs(Xb), 3, 3)
    check("v6 matched CCA: a shared 3-dim signal inside 120 dims is found (ridge caps it near 0.91)", hi > 0.8, f"{hi:.3f}")
    # stage_modes end to end on two fake checkpoints: caches hold w_all, P_obs, P_unobs with the right shapes
    tmp = tempfile.mkdtemp(prefix="pgv6_")
    rows = []
    for lab in ("seed1", "seed2"):
        p = os.path.join(tmp, f"pythia-410m_{lab}_step143000.npz")
        V = np.stack([np.linalg.qr(rng.standard_normal((12, 6)))[0] for _ in range(3)]).astype(np.float16)
        np.savez(p, tok=rng.standard_normal((3, 30, 12)).astype(np.float16), obs_vecs=V,
                 obs_eigs=np.tile([5.0, 3.0, 1.0, 0.1, 0.01, 0.0], (3, 1)))
        rows.append(dict(size="410m", label=lab, step=143000, path=p))
    args = types.SimpleNamespace(cache=os.path.join(tmp, "cache"))
    F.stage_modes(pd.DataFrame(rows), args)
    z = np.load(F.cache_path(args.cache, "410m", "seed1", 143000))
    check("v6 cache: w_all (L+1, N) with w = its first k; P_obs / P_unobs (L+1, N, 8)",
          z["w_all"].shape == (3, 30) and np.allclose(z["w_all"][:, :z["w"].shape[1]], z["w"])
          and z["P_obs"].shape == (3, 30, 8) and z["P_unobs"].shape == (3, 30, 8))
    # scorecard rows on planted tables
    late, bulk = range(17, 24), range(5, 14)

    def tables(good):
        s = 1 if good else -1
        m8 = [dict(size="410m", step=143000, layer=l, R_obs=0.5 + s * 0.1, R_unobs=0.5, CCA_obs=0.6 + s * 0.05, CCA_unobs=0.6) for l in late]
        m8 += [dict(size="410m", step=83000, layer=l, R_obs=0.6 + s * 0.1, R_unobs=0.6 + 0.1 * s, CCA_obs=0.6, CCA_unobs=0.6) for l in late]
        m8 += [dict(size="410m", step=8000, layer=l, R_obs=0.5 + s * 0.1, R_unobs=0.5) for l in bulk]
        ps = []
        for size, L, ratio in (("70m", 6, 2.0), ("160m", 12, 2.0), ("410m", 24, 2.0), ("1b", 16, 1.0), ("1.4b", 24, 1.0)):
            r = ratio if good else 1.0 / ratio + 0.3 * (size in ("1b", "1.4b"))
            for step in (8000, 83000, 113000, 143000):
                for l in range(L + 1):
                    d1 = 3.0
                    if size == "410m" and l in late and step == 113000:
                        d1 = 3.0 - 0.2 * s
                    if size == "410m" and l in bulk and step in (83000, 113000, 143000):
                        d1 = 3.0 + 0.2 * s
                    ps.append(dict(size=size, label="seed1", main=True, step=step, layer=l, L=L,
                                   top_eig_frac=0.1 * (r if step == 143000 else 1.0), dse1=d1, dse2=d1))
        return pd.DataFrame(ps), pd.DataFrame(m8)

    for good in (True, False):
        ps, m8 = tables(good)
        sc = pd.DataFrame(F.scorecard_v6(ps, m8))
        v = dict(zip(sc.id, sc.verdict))
        want = "PASS" if good else "FAIL"
        ids = ["M8b", "M8b-CCA", "M8c", "M8d", "M9", "M10a", "M10b"]
        check(f"v6 scorecard rows on planted {'passing' if good else 'failing'} tables: all {want}",
              all(v.get(i) == want for i in ids), str({i: v.get(i) for i in ids}))


def run_all():
    test_m7()
    test_m7_calibrated()
    test_split_and_timing()
    test_knn()
    test_gate()
    test_split_observed()
    test_v6()
    bad = [n for n, ok in RESULTS if not ok]
    if bad:
        raise SystemExit(f"FOLLOWUP SELF-TEST FAILED: {bad}")
    print(f"FOLLOWUP SELF-TEST PASSED ({len(RESULTS)} checks)")


if __name__ == "__main__":
    run_all()
