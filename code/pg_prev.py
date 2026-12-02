"""v8 step C: does a previous-token geometry appear before the induction loss, across the released 70M seeds?

  python pg_prev.py --out /workspace/pg/prev            # about 15 minutes; 30 released checkpoints, inference only
  python pg_prev.py --tiny --out /tmp/prev              # offline check of the script

Registered 26 November 2026, before reading any of these checkpoints (step B found the effect in seed 0 only).

Symbols. Permutation probe (pg_zoom.perm_tokens): 32 sequences, each a random order of 64 fixed token types, shown
twice. C(previous): share of the "same previous token" class structure captured by the top 140 diffusion modes of a
component, chance-corrected (0 = chance, 1 = full), on the FIRST copy (positions 1..62). Induction gap: loss on the
first copy minus loss on the second copy.

Prediction P1 (primary). At step 512, in at least 7 of the 9 seeds 1-9:
  max over the six attention writes of C(previous, first copy) >= 0.10, and the induction gap < 0.1.
  One change from the step B note, made before any data: the maximum over attention blocks replaces "block 2",
  because which block carries a mechanism differs between seeds (report, section 3). Block 2 alone is reported as P1b.
Prediction P2 (secondary). In at least 7 of 9 seeds, the same maximum is higher at step 512 than at step 256.
Reported without a verdict: every component at steps 256, 512, 1,000, and released seed 0 as the reference.
My odds: P1 60%, P2 75%.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from pg_zoom import perm_measure, tiny_model

STEPS = (256, 512, 1000)
SEEDS = ["seed0"] + [f"seed{i}" for i in range(1, 10)]


def repo(label):
    return "EleutherAI/pythia-70m" if label == "seed0" else f"EleutherAI/pythia-70m-{label}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for lb in (SEEDS[:2] if a.tiny else SEEDS):
        for s in ((256, 512) if a.tiny else STEPS):
            try:
                if a.tiny:
                    m = tiny_model(int(lb[4:])).float()
                else:
                    from transformers import GPTNeoXForCausalLM
                    m = GPTNeoXForCausalLM.from_pretrained(repo(lb), revision=f"step{s}").float()
                q = perm_measure(m.to(device).eval(), device)
            except Exception as e:
                print(f"FAILED {lb} step {s}: {type(e).__name__}: {str(e)[:150]}", flush=True)
                continue
            comps = [str(c) for c in q["comps"]]
            r = dict(label=lb, step=s, gap=float(q["gap"]))
            for ci, c in enumerate(comps):
                r[f"prev_{c}"] = float(q["C"][1, 2, ci, 1])     # first copy, previous token, C_140
                r[f"next2_{c}"] = float(q["C"][0, 0, ci, 1])    # second copy, next token, C_140
            r["prev_attn_max"] = max(r[f"prev_{c}"] for c in comps if c.startswith("attn"))
            r["prev_attn_argmax"] = max((c for c in comps if c.startswith("attn")), key=lambda c: r[f"prev_{c}"])
            rows.append(r)
            print(f"{lb} step {s}: gap {r['gap']:+.3f}  C(previous) attention max {r['prev_attn_max']:.3f} "
                  f"({r['prev_attn_argmax']})  block 2 {r.get('prev_attn2', float('nan')):.3f}", flush=True)
            del m
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.out, "prev_table.csv"), index=False)
    test = t[t.label != "seed0"]
    p512, p256 = test[test.step == 512].set_index("label"), test[test.step == 256].set_index("label")
    n = len(p512)
    hit1 = int(((p512.prev_attn_max >= 0.10) & (p512.gap < 0.1)).sum())
    hit1b = int(((p512.get("prev_attn2", pd.Series(dtype=float)) >= 0.10) & (p512.gap < 0.1)).sum()) if n else 0
    both = p512.index.intersection(p256.index)
    hit2 = int((p512.loc[both, "prev_attn_max"] > p256.loc[both, "prev_attn_max"]).sum())
    need = 9 if not a.tiny else 1
    card = pd.DataFrame([
        dict(id="P1", test="step 512: max over attention writes of C(previous, first copy) >= 0.10 and induction gap < 0.1",
             value=f"{hit1} of {n}", threshold=">= 7 of 9", verdict=("PASS" if hit1 >= 7 else "FAIL") if n == need else "n/a"),
        dict(id="P1b", test="same with the attention write of block 2 only", value=f"{hit1b} of {n}", threshold=">= 7 of 9",
             verdict=("PASS" if hit1b >= 7 else "FAIL") if n == need else "n/a"),
        dict(id="P2", test="max over attention writes of C(previous) higher at step 512 than at step 256",
             value=f"{hit2} of {len(both)}", threshold=">= 7 of 9", verdict=("PASS" if hit2 >= 7 else "FAIL") if len(both) == need else "n/a")])
    card.to_csv(os.path.join(a.out, "scorecard_prev.csv"), index=False)
    pd.set_option("display.width", 220, "display.max_colwidth", 110)
    print(card.to_string(index=False))
    print(t[["label", "step", "gap", "prev_attn_max", "prev_attn_argmax"] + [c for c in t.columns if c.startswith("prev_attn") and c[-1].isdigit()]]
          .round(3).to_string(index=False))
    print("PREV DONE")


if __name__ == "__main__":
    main()
