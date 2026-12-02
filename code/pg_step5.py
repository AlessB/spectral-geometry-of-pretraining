"""Step 5 of the plan: sanity checks on the Part 1 atlas, then the gate G1 band choice for Step 11.
Reads only the CSV/JSON tables that `run_part1.sh analyse` wrote; changes nothing.

  python pg_step5.py                      # default --res /workspace/pg/atlas_results
Writes step5_summary.json next to the tables.
"""
import argparse
import glob
import json
import os
import subprocess

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--res", default="/workspace/pg/atlas_results")
ap.add_argument("--layer", type=int, default=23, help="410M penultimate layer (LAYERS['410m'] - 1)")
a = ap.parse_args()
RES = a.res
TAGS = ["center_unit_bw1", "center_unit_bw0.5", "center_unit_bw2", "zscore_bw1"]
KEY = ["size", "step", "view", "layer", "kind", "b0", "b1"]
out = {}


def flag(ok):
    return "looks OK" if ok else "LOOK CLOSER"


print("== 0. Is the analysis finished?")
running = subprocess.run(["pgrep", "-f", "pg_atlas.py"], capture_output=True).returncode == 0
parts = len(glob.glob(os.path.join(RES, "_part_*.pkl")))
print(f"  pg_atlas.py still running: {'YES' if running else 'no'} | saved size parts: {parts} of 12")
for t in TAGS:
    print(f"  {t:18s} bands table: {'yes' if os.path.exists(os.path.join(RES, f'bands_{t}.csv')) else 'not yet'}")
if not os.path.exists(os.path.join(RES, "bands_center_unit_bw1.csv")):
    raise SystemExit("The main pass has not finished: wait, then rerun this script.")

b = pd.read_csv(os.path.join(RES, "bands_center_unit_bw1.csv"))
f = pd.read_csv(os.path.join(RES, "free_center_unit_bw1.csv"))
last = int(b["step"].max())
g = b[b["kind"] == "gap"]
print(f"  main tables: {len(b)} band rows; sizes {sorted(b['size'].unique())}; final step {last}")

# ---------------------------------------------------------------- 1. stability above agreement
print("\n== 1. Stability S_self well above seed agreement R (final step, eigengap bands, layers > 0)")
fin = g[(g["step"] == last) & (g["layer"] > 0)].dropna(subset=["S_self"])
rows1 = []
for size, s in fin.groupby("size"):
    d = s["S_self"] - s["R"]
    stable = s[s["S_self"] >= 0.5]
    print(f"  {size:4s}: S_self > R in {np.mean(d > 0):4.0%} of {len(s)} bands | median S_self {s['S_self'].median():.2f}, "
          f"median R {s['R'].median():.2f}, median gap {d.median():+.2f} | stable bands (S_self >= 0.5): {len(stable)}")
    rows1.append(float(d.median()))
ok1 = bool(rows1) and min(rows1) > 0.1
print(f"  -> {flag(ok1)} (rough rule: median gap above 0.1 for every size)")
out["check1_median_gap_by_size"] = rows1

# ---------------------------------------------------------------- 2. step 0
print("\n== 2. Step 0 (untrained): R near zero except where the input share I is high (eigengap bands)")
z = g[g["step"] == 0]
lowR = []
for (size, view), s in z.groupby(["size", "view"]):
    hi = s["I"] >= 0.3
    lo = s[~hi]
    print(f"  {size:4s} {view:4s}: I < 0.3 -> median R {lo['R'].median():5.2f}, R > 0.3 in {int((lo['R'] > 0.3).sum()):3d} of {len(lo):3d} | "
          f"I >= 0.3 -> median R {s[hi]['R'].median():5.2f} (n={int(hi.sum())}) | Spearman(R, I) {s['R'].corr(s['I'], method='spearman'):.2f}")
    if len(lo):
        lowR.append(float(lo["R"].median()))
ok2 = bool(lowR) and max(lowR) < 0.1
print(f"  -> {flag(ok2)} (rough rule: median R below 0.1 wherever I < 0.3)")
out["check2_lowI_medianR"] = lowR

# ---------------------------------------------------------------- 3. outlier seeds at step 1000
print("\n== 3. 410M outlier seeds 3 and 4 look like the others at step 1000 (eigengap bands)")
ok3 = False
for step in (1000, last):
    o = g[(g["size"] == "410m") & (g["step"] == step)].dropna(subset=["R_outlier"])
    if o.empty:
        print(f"  step {step}: no R_outlier rows")
        continue
    d = o["R_outlier"] - o["R"]
    print(f"  step {step:6d}: median R {o['R'].median():.2f}, median R_outlier {o['R_outlier'].median():.2f}, "
          f"median difference {d.median():+.2f}, |difference| > 0.1 in {np.mean(d.abs() > 0.1):.0%} of {len(o)} bands")
    if step == 1000:
        ok3 = abs(float(d.median())) < 0.05
        out["check3_step1000_median_diff"] = float(d.median())
print(f"  -> {flag(ok3)} at step 1000 (rough rule: |median difference| below 0.05; the final step is shown for contrast, H4b)")

# ---------------------------------------------------------------- 4. gate G1 and the two bands
print("\n== 4. Gate G1 and the bands for Step 11")
gp = os.path.join(RES, "gate_G1_center_unit_bw1.json")
gate = json.load(open(gp)) if os.path.exists(gp) else None
if gate:
    print(f"  GATE G1: {'PASS' if gate['passed'] else 'FAIL'}")
    for r in gate["report"]:
        print(f"    410M layer {r['layer']} view {r['view']}: {len(r['passing'])} of {r['n_bands']} bands pass")
    out["G1_passed"] = bool(gate["passed"])
L = a.layer
t = g[(g["size"] == "410m") & (g["step"] == last) & (g["layer"] == L) & (g["view"] == "tok")]
ft = f[(f["size"] == "410m") & (f["layer"] == L) & (f["view"] == "tok") & (f["kind"] == "gap")][["b0", "b1", "F"]]
m = t.merge(ft, on=["b0", "b1"], how="left")
nF = int(m["F"].notna().sum())
print(f"  410M layer {L}, token view, step {last}: {len(m)} eigengap bands; free share F known for {nF}"
      + ("" if nF == len(m) else "  <-- F missing for some bands: run  python pg_atlas.py --data /workspace/pg/atlas "
                                  "--out /workspace/pg/atlas_results --free-only  first"))
cols = [c for c in ["b0", "b1", "R", "S_self", "I", "R_learned", "R_beyond_free", "F"] if c in m]
with pd.option_context("display.width", 200, "display.max_rows", 200):
    print(m[cols].round(2).to_string(index=False))
sur = m[m["F"] <= 0.5].sort_values("R_learned", ascending=False)
fre = m[m["F"] >= 0.7].sort_values("R", ascending=False)
pick = {}
for name, d, rule in (("surplus", sur, "highest R_learned with F <= 0.5"), ("free", fre, "highest R with F >= 0.7")):
    if d.empty:
        print(f"  {name.upper()} band: none qualifies ({rule})")
        continue
    r = d.iloc[0]
    pick[name] = f"{int(r['b0'])}-{int(r['b1'])}"
    warn = "" if (pd.isna(r.get("S_self")) or r["S_self"] >= 0.5) else "  <-- S_self below 0.5: unstable, check before going on"
    print(f"  {name.upper()} band ({rule}): {pick[name]}  R {r['R']:.2f}, R_learned {r['R_learned']:.2f}, F {r['F']:.2f}, "
          f"S_self {r.get('S_self', float('nan')):.2f}{warn}")
out["layer"] = L
out["bands"] = pick

# ---------------------------------------------------------------- 5. robustness
print("\n== 5. Robustness: rank agreement of R with the main setting (bands with identical edges)")
for tg in TAGS[1:]:
    p = os.path.join(RES, f"bands_{tg}.csv")
    if not os.path.exists(p):
        print(f"  {tg:18s}: not finished yet")
        continue
    r = pd.read_csv(p)
    j = b.merge(r[KEY + ["R", "R_learned"]], on=KEY, suffixes=("", "_alt"))
    msg = f"  {tg:18s}: {len(j)} matched bands, Spearman R {j['R'].corr(j['R_alt'], method='spearman'):.2f}, " \
          f"R_learned {j['R_learned'].corr(j['R_learned_alt'], method='spearman'):.2f}"
    for name, bb in pick.items():
        b0, b1 = map(int, bb.split("-"))
        h = j[(j["size"] == "410m") & (j["step"] == last) & (j["layer"] == L) & (j["view"] == "tok") & (j["b0"] == b0) & (j["b1"] == b1)]
        msg += f" | {name} {bb}: " + (f"R {h['R_alt'].iloc[0]:.2f}, R_learned {h['R_learned_alt'].iloc[0]:.2f}" if len(h) else "edges differ here")
    print(msg)
    out[f"robust_{tg}"] = float(j["R"].corr(j["R_alt"], method="spearman")) if len(j) else None

print("\n== For Step 11")
if gate and gate["passed"] and len(pick) == 2:
    print(f"  bash run_part2.sh band {pick['surplus']} {pick['free']}")
elif gate and not gate["passed"]:
    print("  G1 failed: skip Step 11 (the band arm)")
else:
    print("  no complete pair of bands: check this output")
json.dump(out, open(os.path.join(RES, "step5_summary.json"), "w"), indent=1)
print(f"  (saved {os.path.join(RES, 'step5_summary.json')})")
