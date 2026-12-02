"""Part 2, pilot rule for the alignment weight lambda (fixed before the main runs, pre-registered):
for each loss family, take the LARGEST lambda whose final training cross-entropy in the 10% pilot is
within 1% of the task-only pilot. That is the most geometric pressure that does not cost the task.

  python pg_pick_lambda.py --runs /workspace/pg/pilot
"""
import argparse
import csv
import glob
import json
import os
import re


def final_ce(d):
    rows = list(csv.DictReader(open(os.path.join(d, "log.csv"))))
    return float(rows[-1]["ce"]) if rows else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/workspace/pg/pilot")
    ap.add_argument("--tolerance", type=float, default=0.01)
    a = ap.parse_args()
    base = [final_ce(d) for d in glob.glob(os.path.join(a.runs, "task_s0")) if os.path.exists(os.path.join(d, "run.json"))]
    if not base:
        raise SystemExit("run the task-only pilot first")
    base = base[0]
    picks = {}
    for d in glob.glob(os.path.join(a.runs, "*_lam*")):
        if not os.path.exists(os.path.join(d, "run.json")):
            continue
        m = re.match(r"(.+)_s0_lam([\d.e-]+)$", os.path.basename(d))
        cond, lam = m.group(1), float(m.group(2))
        ce = final_ce(d)
        ok = ce <= base * (1 + a.tolerance)
        picks.setdefault(cond, []).append((lam, ce, ok))
    out = {}
    for cond, v in picks.items():
        good = [lam for lam, ce, ok in v if ok]
        out[cond] = max(good) if good else min(lam for lam, _, _ in v)
        print(f"{cond}: task CE {base:.3f}; tried " + ", ".join(f"lambda {l:g} -> CE {c:.3f}{'' if ok else ' (too costly)'}" for l, c, ok in sorted(v)) + f"  => lambda {out[cond]:g}")
    json.dump(out, open(os.path.join(a.runs, "lambda.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
