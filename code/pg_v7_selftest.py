"""Offline planted-answer checks for Stage B v7 (pg_parts.py, pg_jac.py). No internet, no GPU.
  python pg_v7_selftest.py        must end with V7 SELF-TEST PASSED"""
import tempfile

import numpy as np
import torch

import pg_jac as J
import pg_parts as P
from pg_common import load_model, modes, probe_views, tiny_offline_model

OK = []


def check(name, cond, info=""):
    OK.append(bool(cond))
    print(("ok   " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""), flush=True)


def test_agreement():
    rng = np.random.default_rng(0)
    N = 300
    lab = np.repeat(np.arange(3), N // 3)
    C = rng.standard_normal((3, 5)) * 4
    X = C[lab] + 0.3 * rng.standard_normal((N, 5))

    def m(Z, k=60):
        return modes(Z, k=k, full_w=True)

    wa, Ua = m(X)
    Q = np.linalg.qr(rng.standard_normal((5, 5)))[0]
    wb, Ub = m(3.0 * X @ Q + 7.0)                       # rotated, rescaled, shifted coordinates: the same geometry
    check("A_t = 1 for the same cloud in rotated, rescaled, shifted coordinates",
          all(abs(P.agreement(wa, Ua, wb, Ub, t) - 1) < 1e-6 for t in P.T_SCALES))
    wc, Uc = m(rng.standard_normal((N, 5)))
    wd, Ud = m(rng.standard_normal((N, 5)))
    a = [P.agreement(wc, Uc, wd, Ud, t) for t in P.T_SCALES]
    check("A_t ~ 0 for two unrelated clouds (chance-corrected)", all(abs(x) < 0.05 for x in a), str(np.round(a, 3)))
    # same three groups, embedded by another 'seed' in 100 dims with its own within-group noise:
    # coarse scales agree, fine scales do not; and there is no dimension bias (5 dims against 100 dims)
    C2 = rng.standard_normal((3, 100)) * 4
    Y = C2[lab] + 0.3 * rng.standard_normal((N, 100))
    we, Ue = m(Y)
    a = [P.agreement(wa, Ua, we, Ue, t) for t in P.T_SCALES]
    check("same groups, different fine structure and dimension: A rises with t and is > 0.9 at t = 32",
          a[0] < a[-1] and a[-1] > 0.9, str(np.round(a, 3)))
    check("retained share of the stored modes is ~1 at t >= 2", all(P.retained(wa, 60, t) > 0.99 for t in P.T_SCALES))
    check("DSE of eigenvalues (1, 1, 1, 0, ...) = log 3", abs(P.dse(np.r_[1, 1, 1, np.zeros(9)]) - np.log(3)) < 1e-12)


def tiny(layers=3, hidden=32, step=1000, repo="EleutherAI/pythia-70m"):
    return load_model(tiny_offline_model(repo, step, tempfile.mkdtemp(), hidden=hidden, layers=layers), "cpu", torch.float32)


def dense_block_jac(r, l, comp, i):
    """Exact d x d Jacobian of component comp of block l at the last token of document i (reverse mode)."""
    delta = torch.zeros_like(r.h[l][:, -1], requires_grad=True)
    out = r.block(l, delta)[comp][i]
    return torch.stack([torch.autograd.grad(out[o], delta, retain_graph=True)[0][i] for o in range(out.shape[0])])


def test_jacobian():
    torch.manual_seed(0)
    model = tiny()
    for p in model.parameters():
        p.requires_grad_(False)
    ids = torch.randint(0, 1000, (5, 24))
    r = J.Replay(model, ids)
    L, d = len(r.layers), r.h[0].shape[-1]
    with torch.no_grad():
        full = model(ids, output_hidden_states=True).hidden_states
    out, a, mw = r._run(1, r.h[1])
    check("replaying one block reproduces the model's own next hidden state", torch.allclose(out, full[2], atol=1e-5))
    w = r.block(1)
    par = bool(getattr(model.config, "use_parallel_residual", True))
    check("block write = attention write + MLP write at the token", torch.allclose(w["block"], w["attn"] + w["mlp"], atol=1e-5),
          f"parallel residual {par}")
    V = torch.randn(d, 3)
    worst = 0.0
    for comp in ("attn", "mlp", "block"):
        fd = J._jvp(lambda dl: r.block(1, dl), r.h[1][:, -1], V)[comp]                 # [3, n, d]
        for i in (0, 3):
            ex = dense_block_jac(r, 1, comp, i) @ V                                    # [d, 3]
            worst = max(worst, float((fd[:, i].T - ex).norm() / ex.norm()))
    check("central-difference J v equals the exact Jacobian times v (all three components)", worst < 2e-2, f"rel err {worst:.1e}")
    # a perturbation at the last token changes no other token, so a window is the exact chain prod (I + J_block)
    v = torch.randn(d, 1)
    fd = J._jvp(lambda dl: {"w": r.window(0, L, dl)}, r.h[0][:, -1], v)["w"][0]        # [n, d]
    i = 2
    x = v[:, 0].clone()
    for l in range(L):
        x = x + dense_block_jac(r, l, "block", i) @ x
    err = float((fd[i] - x).norm() / x.norm())
    check("window response = product of (I + J_block) along the token's own path", err < 3e-2, f"rel err {err:.1e}")
    # the full collector on the tiny model: shapes, and the four shares add to 1
    toks = np.random.default_rng(1).integers(0, 1000, size=(12, 40))
    rec = J.collect_jac(model, toks, "cpu", n_docs=12, T=40, K=8, q=24, chunk=5)
    ac = max(rec[f"adjoint_check_{l}"] for l in range(L))
    check("collector: forward and reverse mode agree (adjoint check)", ac < 1e-4, f"{ac:.1e}")
    check("collector: exact derivatives in use (forward mode, plain attention)", rec["exact"] == 1)
    r2 = J.Replay(model, ids)
    v1 = torch.randn(d)
    ex = r2.block_jvp(1, v1)
    worst = max(float((ex[c][i] - dense_block_jac(r2, 1, c, i) @ v1).norm() / (dense_block_jac(r2, 1, c, i) @ v1).norm())
                for c in ("attn", "mlp") for i in (0, 3))
    check("forward-mode J v equals the exact Jacobian times v", worst < 1e-4, f"rel err {worst:.1e}")
    s = rec["mlp_1_split"]
    check("collector: fields present, four-way split sums to 1, coherent > 0",
          rec["attn_0_U"].shape == (d, 8) and rec["win_0_3_f_in"].shape == (12, 8) and abs(s.sum() - 1) < 1e-9 and s[0] > 0,
          str(np.round(s, 3)))


def test_analyse_planted():
    """J(x) = sum_k g_k(x) u_k v_k^T with known carriers and gains, plus a small unstructured part."""
    g = torch.Generator().manual_seed(3)
    d, n, K, q = 48, 400, 4, 24
    U0 = torch.linalg.qr(torch.randn(d, K, generator=g))[0]
    V0 = torch.linalg.qr(torch.randn(d, K, generator=g))[0]
    mean_gain = torch.tensor([4.0, 3.0, 2.0, 1.5])
    gains = mean_gain + 0.5 * torch.randn(n, K, generator=g)                    # jitter variance 0.25 per carrier
    noise = 0.05 * torch.randn(n, d, d, generator=g)
    Jx = torch.einsum("dk,nk,ek->nde", U0, gains, V0) + noise                   # [n, d, d]
    omega = torch.randn(d, q, generator=g)
    JO = torch.einsum("nde,eq->qnd", Jx, omega)
    rec = J._analyse(JO, omega, lambda Q: torch.einsum("nde,dq->eq", Jx, Q) / n,
                     lambda V: torch.einsum("nde,ek->knd", Jx, V), torch.randn(n, d, generator=g), torch.randn(n, d, generator=g), K)
    U, V = torch.tensor(rec["U"]).float(), torch.tensor(rec["V"]).float()
    ou, ov = float(((U0.T @ U) ** 2).sum() / K), float(((V0.T @ V) ** 2).sum() / K)
    check("planted carriers recovered (output and input subspaces)", ou > 0.98 and ov > 0.98, f"{ou:.3f} {ov:.3f}")
    tot = float((Jx ** 2).sum((1, 2)).mean())
    want = np.array([float((mean_gain ** 2).sum()), float(gains.var(0, unbiased=False).sum()), 0.0, 0.0]) / tot
    want[3] = 1 - want[:2].sum()
    got = rec["split"]
    check("planted split: coherent and jitter shares match, coupling ~ 0", abs(got[0] - want[0]) < 0.05 and abs(got[1] - want[1]) < 0.02
          and abs(got[2]) < 0.02, f"got {np.round(got, 3)} want {np.round(want, 3)}")
    check("planted singular values of the mean Jacobian", np.allclose(rec["S"][:K], mean_gain.numpy(), rtol=0.03), str(np.round(rec["S"][:K], 2)))
    check("gain functions returned per token", np.corrcoef(rec["gain"][:, 0], gains[:, 0].numpy())[0, 1] > 0.98)


def test_parts():
    model = tiny(layers=2, hidden=32)
    toks = np.random.default_rng(2).integers(0, 1000, size=(20, 140))
    views = probe_views(toks)
    res = P.collect_parts(model, toks, views, "cpu", batch=8, k=20)
    N = len(views["doc"])
    check("parts: shapes", res["U_stream"].shape == (3, N, 20) and res["w_attn"].shape == (2, N) and res["U_logit"].shape == (N, 20))
    # the stored stream modes are the modes of the model's own hidden states
    with torch.no_grad():
        hs = model(torch.as_tensor(toks), output_hidden_states=True).hidden_states
    X = hs[1][torch.as_tensor(views["doc"]), torch.as_tensor(views["pos"])].numpy()
    w, U = modes(X, k=20, full_w=True)
    a = P.agreement(w, U, res["w_stream"][1], res["U_stream"][1].astype(np.float64), 2)
    check("parts: stored stream modes (float16) match a direct computation to 0.5%", abs(a - 1) < 5e-3, f"{a:.5f}")
    check("parts: token losses finite where a next token exists, induction score finite",
          np.isfinite(res["tok_loss"][views["pos"] + 1 < 140]).all() and np.isfinite(res["induction"]))


def test_timeline():
    import pg_timeline as T
    steps = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 4000, 8000])
    v = 1 / (1 + np.exp(-(T.logstep(steps) - T.logstep(100)) * 6))          # a sigmoid in log-step centred at step 100
    e = T.events(steps, v)
    check("events: half-change step of a planted sigmoid at step 100", 80 < e["t_half"] < 125 and e["t_fast"] in (128, 64) and e["mono"] > 0.99,
          f"t_half {e['t_half']:.0f} t_fast {e['t_fast']:.0f}")
    rng = np.random.default_rng(4)
    V = np.linalg.qr(rng.standard_normal((40, 6)))[0]
    S = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    sub, cr, av, gap = T.track(S, V, S, V)
    check("tracking: identical carriers -> overlap 1, no events", abs(sub - 1) < 1e-9 and cr == 0 and av == 0)
    sub, cr, av, gap = T.track(S, V, S[[1, 0, 2, 3, 4, 5]], V[:, [1, 0, 2, 3, 4, 5]])
    check("tracking: two carriers swap rank and keep their identity -> one crossing", cr == 1 and av == 0)
    c = np.cos(np.pi / 4)
    Vm = V.copy()
    Vm[:, 2], Vm[:, 3] = c * (V[:, 2] + V[:, 3]), c * (V[:, 2] - V[:, 3])    # carriers 3 and 4 mix by 45 degrees
    S2 = np.array([6.0, 5.0, 3.1, 3.0, 2.0, 1.0])
    sub, cr, av, gap = T.track(S2, V, S2, Vm)
    check("tracking: two near-degenerate carriers mix inside their plane -> one avoided-crossing candidate", av == 1 and cr == 0 and sub > 0.999)
    n = 200
    F = rng.standard_normal((n, 5))
    check("token functions: same span in another basis -> 1; unrelated -> ~0",
          abs(T.fn_overlap(F, F @ rng.standard_normal((5, 5))) - 1) < 1e-9 and abs(T.fn_overlap(F, rng.standard_normal((n, 5)))) < 0.05)


if __name__ == "__main__":
    test_timeline()
    test_agreement()
    test_jacobian()
    test_analyse_planted()
    test_parts()
    print(f"{sum(OK)} of {len(OK)} checks passed")
    print("V7 SELF-TEST PASSED" if all(OK) else "V7 SELF-TEST FAILED")
