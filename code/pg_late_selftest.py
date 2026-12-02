"""Planted-answer checks for pg_late.py: tables built so that every A row passes, then so that every row fails."""
import numpy as np
import pandas as pd
import pg_late as S


def build(good):
    sc, vel = [], []
    for i in range(3, 10):                      # 70M seeds 3-9
        cross = 50000 + 3000 * i if good else (95000 if i % 2 else 31000)
        jump = 60000 + 1000 * i
        for s in range(30000, 91000, 1000):
            sc.append(dict(size="70m", label=f"seed{i}", step=s, loss=3.0 + (0.06 if s == jump else 0.0), state=False,
                           O_final=0.95 if s < cross else 0.4, **{f"pr_{l}": 50.0 for l in range(7)}))
            if s > 30000:
                hot = s == (jump if good else jump + 9000)
                vel.append(dict(size="70m", label=f"seed{i}", step_a=s - 1000, step_b=s, logit=0.01, **{f"s{l}": (0.5 if hot else 0.02) for l in range(7)}))
    def run410(lb, lo, hi, jump=None, state=()):
        for s in range(lo, hi + 1000, 1000):
            pr = {f"pr_{l}": (5.0 if s in state and 6 <= l <= 15 else 200.0) for l in range(25)}
            row = dict(size="410m", label=lb, step=s, loss=2.3 + (0.4 if jump and s >= jump else 0.0), O_final=0.9, **pr)
            row["state"] = S.in_state(np.array([row[f"pr_{l}"] for l in range(25)]))
            sc.append(row)
    run410("seed4", 110000, 143000, jump=130000, state=range(118000, 126000, 1000) if good else ())
    run410("seed3", 50000, 90000, jump=78000, state=range(60000, 78000, 1000) if good else range(76000, 78000, 1000))
    run410("seed7", 45000, 120000, jump=None if good else 70000, state=range(50000, 75000, 1000))
    run410("seed8", 55000, 75000, state=range(62000, 64000, 1000))
    run410("seed0", 60000, 90000, state=() if good else (70000,))
    run410("seed1", 60000, 90000)
    return pd.DataFrame(sc), pd.DataFrame(vel)


bad = 0
for good in (True, False):
    card = S.score(*build(good))
    want = "PASS" if good else "FAIL"
    for r in card.itertuples():
        ok = r.verdict == want
        bad += not ok
        print(f"{'ok  ' if ok else 'BAD '} {r.id} planted {want}: got {r.verdict}   [{str(r.value)[:110]}]")
pr = np.full(25, 200.0); pr[9:13] = 5
assert not S.in_state(pr), "4 collapsed layers must not count"
pr[9:14] = 5
assert S.in_state(pr) and not S.in_state(np.full(7, 5.0))
print("LATE SELF-TEST PASSED" if not bad else f"LATE SELF-TEST FAILED ({bad})")
