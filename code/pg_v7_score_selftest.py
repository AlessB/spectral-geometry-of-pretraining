"""Planted-answer checks for pg_v7_score.py (no model, no data). Each prediction is given tables built to pass, then to fail."""
import numpy as np
import pandas as pd
import pg_v7_score as S

LAY = {"70m": 6, "160m": 12, "410m": 24}
G = S.MOVIE_STEPS


def tables(good):
    seed, sc, vel = [], [], []
    for s, L in LAY.items():
        for l in range(L + 1):   # stream: coarse agreement higher than fine (C3)
            for q, v in (("A_t2", 0.5), ("A_t8", 0.7), ("A_t32", 0.8 if good else 0.4)):
                seed.append(dict(size=s, step=143000, layer=l, comp="stream", quantity=q, value=v))
        low = int(0.6 * L) if good else 0
        for l in range(L):       # attention: below the stream (C1), lowest at depth 0.6 (C2)
            seed.append(dict(size=s, step=143000, layer=l, comp="attn", quantity="A_t8",
                             value=(0.3 if l == low else 0.5) if good else (0.3 if l == low else 0.9)))
        for lb in S.MOVIE_SEEDS:
            for l in range(L):   # C4
                sc.append(dict(size=s, label=lb, step=143000, layer=l, comp="mlp", quantity="novel_t8", value=0.6 if good else 0.2))
                sc.append(dict(size=s, label=lb, step=143000, layer=l, comp="attn", quantity="novel_t8", value=0.4))
            k = S.MOVIE_SEEDS.index(lb)
            for i, st in enumerate(G):   # loss drops at step 1000; frequent at 256, rare at 4000; induction at 2000
                x = np.log10(st + 1)
                sig = lambda c: 1 / (1 + np.exp(8 * (x - np.log10(c + 1))))
                vals = dict(loss=3 + 7 * sig(1000), induction=-3 * (1 - sig(2000)),
                            loss_frequent=2 + 6 * sig(256 if good else 8000), loss_rare=5 + 6 * sig(4000))
                sc += [dict(size=s, label=lb, step=st, layer=-1, comp="model", quantity=q, value=v) for q, v in vals.items()]
            for a, b in zip(G[:-1], G[1:]):
                # stream event at 3000 (after the loss event at 1000; T1, T5) or scattered over seeds and before the loss
                ev = 3000 if good else (4, 256, 512)[k]
                for l in range(L + 1):
                    v = 1.0 if b == ev else 0.1
                    if s == "410m" and 17 <= l <= 23 and b == (93000 if good else 53000):
                        v = 0.5          # T2: late bump, largest after 33k
                    vel.append(dict(size=s, label=lb, step_a=a, step_b=b, layer=l, comp="stream", A=0, velocity=v))
                for l in range(L):       # attention event at 2000 = induction half-change (T3), or at 16
                    vel.append(dict(size=s, label=lb, step_a=a, step_b=b, layer=l, comp="attn", A=0,
                                    velocity=1.0 if b == (2000 if good else 16) else 0.1))
    return pd.DataFrame(seed), pd.DataFrame(sc), pd.DataFrame(vel)


bad = 0
for good in (True, False):
    seed, sc, vel = tables(good)
    card = pd.DataFrame(S.score_C(seed, sc) + S.score_T(vel, S.velocity_events(vel), S.scalar_events(sc), sc))
    want = "PASS" if good else "FAIL"
    for r in card.itertuples():
        ok = r.verdict == want
        bad += not ok
        print(f"{'ok  ' if ok else 'BAD '} {r.id} planted {want}: got {r.verdict}   [{r.value}]")
print("SCORE SELF-TEST PASSED" if not bad else f"SCORE SELF-TEST FAILED ({bad})")
