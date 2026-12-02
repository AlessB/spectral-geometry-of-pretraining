---
title: v9 item 4 predictions — the valley test on released checkpoints
date: 2026-11-29
status: registered before any checkpoint of this test was downloaded or any barrier computed
code: code/pg_valley.py (thresholds are constants at the top of the file), code/pg_valley_selftest.py
---

# Item 4: registered rows

Symbols are defined in the plan and at the top of `pg_valley.py`. In short: barrier B = the largest amount by which the loss on the straight line between two runs' weights exceeds the straight line between the two end losses (5 points, 256 probe sequences). Same-init pair = same initial weights, different data order.

**Runs (160M):** seed 0; data-seed 1–3 (seed 0's initial weights, new order); weight-seed 1 and 2 *corrected* (new initial weights, seed 0's order); seed 1 (all new). Steps 2,000; 4,000; 8,000; 16,000; 33,000; 63,000; 103,000; 143,000, plus step 0 for the instrument check. **70M:** seeds 0–3 at step 2,000.

**Pairs:** 6 same-init; 3 same-order (seed 0 with each corrected weight-seed, and the two weight-seeds with each other); 3 all-new (seed 0–seed 1, data-seed 1–weight-seed 1c, data-seed 2–weight-seed 2c); 6 pairs of 70M seeds.

| id | Test | Threshold | My probability |
|---|---|---|---|
| V0 (instrument) | a checkpoint paired with itself has barrier 0 | largest \|B\| < 0.001 | 99% |
| V0b (instrument) | at step 0, data-seed runs equal seed 0's weights; corrected weight-seed runs and seed 1 do not | relative distance < 1e-6 for data-seeds; > 1.0 for the others (two independent initialisations give about 1.41) | 90% |
| V1 | 160M same-init pairs at step 2,000 are in one valley | B < 0.05 in 6 of 6 | 80% |
| V2 | 70M different seeds at step 2,000 are not | B > 0.1 in 6 of 6 | 85% |
| V3 | 160M same-init pairs have left the shared valley by the end | mean B at 143,000 > 0.1 | 60% |
| V4 | same-init pairs have a lower barrier than new-init pairs (same-order and all-new together) at every step | 8 of 8 steps | 75% |
| V5 | sharing only the data order does not lower the barrier | at 143,000: \|B(same order) − B(all new)\| ≤ 0.2 × B(all new) | 65% |
| V6 | valley-exit step (first step with mean same-init B > 0.1) | is 16,000, 33,000 or 63,000 | 35% |

## Why V0b is there

The first release of the weight-seed runs was reported not to use new initial weights (EleutherAI/pythia issue 203, July 2026; arXiv 2610.30884, appendix A.4.1). Items 2 and 4 use the `-corrected` repositories. V0b checks this directly on the files, with the same kind of check as that appendix. **If V0b fails, V4 and V5 are not scored, and item 2's result has to be re-examined.**

## Rules

- Relative distance is taken over weight matrices and embeddings only (tensors with two or more axes).
- If a checkpoint is missing from the Hub, the row that needs it is reported as not scorable; no other step is substituted.
- No neuron relabelling is applied. A barrier between different initialisations therefore means "different valley or different labelling" (Entezari et al. 2022; Ainsworth et al. 2023).

## Exploratory (not scored)

- Barrier at α = 0.5 when only the attention weights, only the MLP weights, or only the rest are interpolated (after Adilova, Fischer and Jaggi 2023).
- Barrier against the geometry distance 1 − A_8 for the same pairs and steps.
- The dip below the end losses at the midpoint, as seen in item 3.

---

# Note of 30 Nov 2026: the first run is void (loading fault); thresholds unchanged

- The first run (files in `data/laptop_v9d/`, left as written) scored every checkpoint at a loss of about 11 or more (70M at step 2,000: 11.05; 160M at 143,000: 15–23). A model that has learned nothing scores about 10.8, and these checkpoints should score about 2.5–4. So the weights were not read correctly, and **no barrier from that run means anything**. Its scorecard is not counted.
- Cause, as far as I can tell: I built an empty model and copied the stored tensors in with `strict=False`, which hides tensors that fail to match by name. I have not confirmed which tensors were skipped.
- Why the checks missed it: V0 only tested that a checkpoint paired with itself gives barrier 0, which is true for a broken model too; and the self-test used random stand-in models, whose loss is high anyway.
- Fix: checkpoints are now loaded by the library's own loader (`from_pretrained` on the local folder), weights are copied with `strict=True`, and the run stops if any end loss is above 6.
- **New instrument row V0c:** every end loss is below 6.0. V0b (initial weights) was computed from the raw stored tensors and is unaffected.
- V1–V6: thresholds and probabilities unchanged. I saw the void numbers, but they carry no information about the real barriers.
- The re-run writes to a new folder (`results_v2`), so the void files are not overwritten.
