"""Short read-out of the timeline tables: instrument checks and the stop-rule numbers.
  python pg_v7_report.py --tl /workspace/pg/timeline --check"""
import argparse
import os

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--tl", required=True)
ap.add_argument("--check", action="store_true")
a = ap.parse_args()
sc = pd.read_csv(os.path.join(a.tl, "tl_scalars.csv"))
seed = pd.read_csv(os.path.join(a.tl, "tl_seed.csv")) if os.path.getsize(os.path.join(a.tl, "tl_seed.csv")) > 2 else pd.DataFrame()
print("== checkpoints per run:")
print(sc.groupby(["size", "label"]).step.nunique().to_string())
adj = sc[sc.quantity == "adjoint_check"]
if len(adj):
    ex = sc[sc.quantity == "exact_derivatives"].value
    print(f"== derivatives: {'exact (forward mode)' if len(ex) and ex.min() == 1 else 'central differences (fallback) in some checkpoints'}")
    print(f"== adjoint check (forward vs reverse mode): max {adj.value.max():.1e} "
          f"-> {'PASS' if adj.value.max() < 1e-2 else 'FAIL: do not read the mode tables'}")
for size, g in sc[sc.quantity == "captured"].groupby("size"):
    last = g[g.step == g.step.max()]
    first = g[g.step == g.step.min()]
    for comp in ("attn", "mlp", "block"):
        v = last[last.comp == comp].groupby("layer").value.mean()
        v0 = first[first.comp == comp].groupby("layer").value.mean()
        if len(v):
            print(f"== {size} step {int(g.step.min())}, energy captured by the carriers, {comp}: median {v0.median():.2f}")
            print(f"== {size} final step, energy captured by the carriers, {comp}: median {v.median():.2f}, "
                  f"layers >= 0.20: {int((v >= 0.2).sum())} of {len(v)}")
if len(seed):
    fin = seed[seed.step == seed.groupby("size").step.transform("max")]
    for size, g in fin.groupby("size"):
        for q in ("A_t8",):
            p = g[g.quantity == q].pivot_table(index="layer", columns="comp", values="value")
            if {"stream", "attn", "mlp"} <= set(p.columns):
                d = (p[["attn", "mlp"]].sub(p["stream"], axis=0)).abs().dropna()
                print(f"== {size} final step, seed agreement {q}: stream {p['stream'].mean():.2f}, attn {p['attn'].mean():.2f}, "
                      f"mlp {p['mlp'].mean():.2f}; layers where a write differs from the stream by > 0.05: {int((d.max(axis=1) > 0.05).sum())} of {len(d)}")
        for q in ("carriers_f_in", "coupling_graph_corr"):
            v = g[g.quantity == q].value
            if len(v):
                print(f"== {size} final step, seeds: {q} mean {v.mean():.2f} (min {v.min():.2f}, max {v.max():.2f})")

fp = os.path.join(a.tl, "tl_floor.csv")
if os.path.exists(fp) and os.path.getsize(fp) > 2:
    fl = pd.read_csv(fp)
    trk = pd.read_csv(os.path.join(a.tl, "tl_modes.csv"))
    print(f"== noise floor (one checkpoint measured twice, {len(fl)} components): carrier overlap mean {fl.subspace.mean():.3f}, min {fl.subspace.min():.3f}; "
          f"false events per component: crossings {fl.crossings.mean():.2f}, avoided {fl.avoided.mean():.2f}; top gains differ by at most {fl.gain_rel_diff.max():.3f}")
    if len(trk):
        print(f"== between consecutive checkpoints ({len(trk)} component-intervals): carrier overlap mean {trk.subspace.mean():.3f}; "
              f"events per component-interval: crossings {trk.crossings.mean():.2f}, avoided {trk.avoided.mean():.2f}  (read only what exceeds the floor)")
