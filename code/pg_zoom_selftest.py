"""Planted-answer checks for the permutation-probe measure of pg_zoom.py (no model)."""
import numpy as np
import pg_zoom as Z

ids = Z.perm_tokens(30000)
sets = Z.perm_sets(ids)
rng = np.random.default_rng(0)
emb = {t: rng.standard_normal(96) for t in np.unique(ids)}
bad = 0


def check(name, ok, value):
    global bad
    bad += not ok
    print(f"{'ok  ' if ok else 'BAD '} {name}: {value}")


assert ids.shape == (32, 128) and all(len(set(r[:64])) == 64 for r in ids) and (ids[:, :64] == ids[:, 64:]).all()
st = sets["second"]
assert len(st["seq"]) == 32 * 63 and (st["next"] == ids[st["seq"], st["pos"] + 1]).all()
cur = np.stack([emb[t] for t in st["current"]])
nxt = np.stack([emb[t] for t in st["next"]])
labs = [st[l] for l in Z.LABELS]
# 1. vectors that are the current token only: current = 1, next = chance
E, C = Z.alignment(cur, labs, "cpu")
check("current token only: C_140(current) = 1", abs(C[1, 1] - 1) < 0.02, C[1].round(3))
check("current token only: E_8(current) = 1", abs(E[1, 1] - 1) < 0.02, E[1].round(3))
check("current token only: C_140(next) at chance", abs(C[0, 1]) < 0.05, C[0].round(3))
# 2. current token plus a weak copy of the next token: next becomes readable from the top 140 modes, not yet from the energy
last = None
for eps in (0.0, 0.1, 0.2, 0.4, 0.8):
    X = cur + eps * nxt + 0.3 * rng.standard_normal(cur.shape)
    E, C = Z.alignment(X, labs, "cpu")
    print(f"     eps {eps}: C_140(next) {C[0, 1]:.3f}  C_64(next) {C[0, 0]:.3f}  E_2(next) {E[0, 0]:.3f}  E_8(next) {E[0, 1]:.3f}  C_140(current) {C[1, 1]:.3f}")
    if eps == 0.0:
        check("no next-token signal: C_140(next) at chance", abs(C[0, 1]) < 0.05, round(float(C[0, 1]), 3))
    if last is not None:
        check(f"C_140(next) grows with the planted strength (eps {eps})", C[0, 1] > last - 0.01, round(float(C[0, 1]), 3))
    last = C[0, 1]
check("strong next-token signal: C_140(next) > 0.25 (it saturates below 1 when two labellings share the top modes)", last > 0.25, round(float(last), 3))
# 3. pure noise: everything at chance
E, C = Z.alignment(rng.standard_normal(cur.shape), labs, "cpu")
check("noise: all C within 0.05 of chance", float(np.abs(C).max()) < 0.05, C.round(3).tolist())
# 4. learning-rate schedule and measurement steps
check("learning rate of updates 1, 2, 3, 1431", np.allclose([Z.lr_of_update(k) for k in (1, 2, 3, 1431)], [1e-3 / 1430, 1e-3 / 1430, 2e-3 / 1430, 1e-3]), "")
ms = Z.measure_steps(1200)
check("measurement steps include every released step up to 1,000", all(s in ms for s in (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000)) and len(ms) == 154, len(ms))
print("ZOOM SELF-TEST PASSED" if not bad else f"ZOOM SELF-TEST FAILED ({bad})")

# ---- onset rule and the B1 scorer on planted series
import pandas as pd
import pg_zoom_score as S

steps = np.array(Z.measure_steps(1200))
r2 = np.random.default_rng(3)
comps = [f"stream{l}" for l in range(7)] + [f"attn{l}" for l in range(6)] + [f"mlp{l}" for l in range(6)]


def planted(geo_at, loss_at, control_at=None):
    ramp = lambda at: np.clip((steps - at) / 200.0, 0, 1) if at else np.zeros(len(steps))
    df = pd.DataFrame(dict(step=steps, gap=8 * ramp(loss_at) + 0.002 * r2.standard_normal(len(steps)), loss_first=0.0, loss_second=0.0, probe_loss=0.0))
    C = {}
    for i, s in enumerate(steps):
        c = np.zeros((2, 3, len(comps), 2), np.float32)
        c[0, 1, 0, :] = 1.0                                             # positive control
        c[0, 0, :, :] = 0.002 * r2.standard_normal((len(comps), 2))
        c[1, 0, :, :] = 0.002 * r2.standard_normal((len(comps), 2))
        c[0, 0, 9, :] += 0.3 * ramp(geo_at)[i]                          # attn2 carries the next token
        c[0, 0, 4, :] += 0.1 * ramp(geo_at + 80 if geo_at else None)[i]
        if control_at:
            c[1, 0, 9, :] += 0.3 * ramp(control_at)[i]
        C[int(s)] = (c, None, comps)
    return df, C


for name, (g, l, c), want in (("geometry 100 steps early", (500, 600, None), ["PASS", "PASS", "PASS"]),
                              ("same time", (600, 600, None), ["PASS", "PASS", "FAIL"]),
                              ("geometry late", (700, 600, None), ["PASS", "PASS", "FAIL"]),
                              ("no geometry signal", (None, 600, None), ["PASS", "PASS", "FAIL"]),
                              ("leak on the first copy", (500, 600, 500), ["PASS", "FAIL", "PASS"])):
    rows, ser, info = S.score_induction(*planted(g, l, c))
    got = [r["verdict"] for r in rows]
    check(f"B1 scorer, {name}: {got} (onsets geometry {info['onsets']['attn2']}, loss {info['onset_gap']}, primary {info['primary']})", got == want, "")
check("half_step", S.half_step([0, 8, 16, 24], [0.0, 0.1, 0.6, 1.0]) == 16 and S.half_step([0, 8, 16], [5.0, 2.0, 1.0]) == 8, "")
print("ZOOM SELF-TEST PASSED (with scorer)" if not bad else f"ZOOM SELF-TEST FAILED ({bad})")
