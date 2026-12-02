---
title: v9 results — one trunk, thin tubes, and a memory of the start
date: 2026-11-27
plan and predictions: predictions/seeds-across-training.md (rows X1-X5, R1-R4, registered before the data)
data: data/results_v9/pg_v9_results.tgz (xseed_pairs.csv, xseed_lag.csv, joint_70m_*.npz, dec160.csv, scorecards, logs)
cost: about 1.5 h on an RTX PRO 4000 (about $0.90)
---

# v9 items 1 and 2: results

All numbers below were recomputed from the result files with the registered scorer (pg_xseed.score_item_1 and score_item_2). They match the pod's output.

## Scorecard: 6 of 10 passed

| id | test | value | verdict |
|---|---|---|---|
| X1 | trunk peak of the final stream in [256, 2000] | 21 of 21 pairs, all at step 256 | PASS |
| X2 | final stream agrees less at 143k than at 2k | 13 of 21 (needed 18) | FAIL |
| X3a | attention writes branch before the stream | attention 4,000; stream never | PASS |
| X3b | MLP writes branch before the stream | MLP 78,000; stream never | PASS |
| X4 | late tubes: same seed 10k apart > two seeds at the same step | 7 of 7 | PASS |
| X5 | instrument: pseudotime rises era by era | 10 of 10 (τ 0.30–0.70) | PASS |
| R1 | 160M: shared initial weights stand out at step 256 | 2 of 3 | FAIL |
| R2 | initial-weight memory halves from 256 to 8,000 | it grows: 0.112 → 0.168 | FAIL |
| R3 | data-order memory at the end ≤ 0.05 | −0.007 | PASS |
| R4 | initial-weight memory at the end > 0.02 | 0.004 | FAIL |

## Item 1: 70M, 10 seeds, 154 steps (1,540 checkpoints; 138,600 agreements)

**Mean agreement between seeds, by part** (45 pairs):

| step | final stream | logits | stream layers 1–6 | MLP writes | attention writes |
|---|---|---|---|---|---|
| 0 | 0.62 | 0.61 | 0.66 | 0.65 | 0.84 |
| 64 | 0.63 | 0.63 | 0.68 | 0.64 | 0.93 |
| 256 | 0.97 | 0.97 | 0.90 | 0.87 | 0.77 |
| 2,000 | 0.95 | 0.95 | 0.86 | 0.71 | 0.54 |
| 8,000 | 0.95 | 0.95 | 0.84 | 0.56 | 0.52 |
| 33,000 | 0.94 | 0.95 | 0.87 | 0.54 | 0.51 |
| 143,000 | 0.94 | 0.66 | 0.71 | 0.49 | 0.48 |

- **Trunk.** Every pair of seeds agrees most at step 256. The final stream stays shared all the way: 0.94–0.97 from 256 to the end, and the mean change from 2k to 143k is −0.002 (X2 fails because nothing drifts there).
- **Branches.** The writes split, block by block:
  - attention 2 at 128, attention 3 and 4 at 1,000, attention 5 at 2,000;
  - MLP 2–4 at 3,000, MLP 1 at 46,000;
  - attention 0–1 and MLPs 0 and 5 never.

  Block 3 diverges most (attention minimum 0.17, MLP minimum 0.13). The middle blocks are where the circuits live (previous-token attention is in block 2 in 9 of 10 seeds).
- **Late drift lives in the logits and the middle of the stream:** logits 0.95 (33k) → 0.66 (143k), stream layers 1–6 0.87 → 0.71. This is the cross-seed face of the decoupling of step A: each seed's logit geometry leaves its final stream in its own way.
- **Tubes (X4).** The same seed 10,000 steps apart agrees at 0.94–0.97; two seeds at the same step agree at 0.91–0.93. Every seed has its own tube, but the tubes are thin.
- **Maps.** PHATE of the joint graph shows one early cluster (steps 0–1,000) fanning out into one arm per seed.
  - Faithfulness (in the spirit of Measure Before You Look): the stream map keeps a median 50% of each checkpoint's 10 nearest neighbours; half of the checkpoints have a local participation ratio ≤ 2.5, so a 2-D picture is fair for them.
  - The attention-2 map: 50% kept. The logit map: only 20% kept, so I don't read it.
  - Pseudotime puts the eras in order in every seed but orders steps within an era only loosely (τ 0.30–0.70).

## Item 2: 160M, initial weights vs data order (33 steps)

Memory = A_8(run sharing one part with seed 0, seed 0) − A_8(full new seed, seed 0), averaged over layers.

| step | attention writes, shared init | MLP writes, shared init | stream 1–12, shared init | largest shared-order value (all three) |
|---|---|---|---|---|
| 256 | 0.15 | 0.13 | 0.11 | 0.01 |
| 1,000 | 0.39 | 0.24 | 0.11 | 0.06 |
| 3,000 | 0.42 | 0.24 | 0.09 | 0.04 |
| 8,000 | 0.37 | 0.24 | 0.17 | 0.01 |
| 33,000 | 0.22 | 0.13 | 0.11 | 0.03 |
| 93,000 | 0.21 | 0.11 | −0.02 | 0.04 |
| 143,000 | 0.17 | 0.06 | 0.004 | 0.01 |

- **The initial weights are remembered.** The memory is strongest in the attention writes (peak 0.42 at step 3,000, still 0.17 at the end), then the MLP writes (0.23–0.25 from 1,000 to 8,000, 0.06 at the end), then the stream (0.17–0.18 at 8,000–13,000, within ±0.02 from 93,000).
- **The data order is not remembered.** A run with seed 0's data order but new initial weights is no closer to seed 0 than a fully new seed: the shared-order memory is never larger than 0.08 in size at any step, in any of the three parts.
- **Why R1, R2 and R4 failed.**
  - I chose step 256 from the Part 1 band measure, but at 256 every run agrees at about 0.97 (the trunk peak), so no shared start can stand out (R1).
  - The memory grows into mid-training instead of fading (R2).
  - In the stream it is gone at the end (R4). It survives at the end only in the attention writes, which R4 did not test.
- **Transient.** The logits show one large swing at 73k–93k (shared-init and shared-order values +0.25, then −0.36 and −0.12). It is a seed-specific logit event, not a memory, and it is not used.

## Physics reading

- The initial weights act like **quenched disorder**: they decide where the attention circuits sit, and that memory lasts the whole run.
- The data order acts like **noise**: it slowly erases the memory in the stream and the MLPs.
- **Early (to step 256)** all runs fall into one trunk: the unigram/bigram statistics are the same for everyone.
- **Then** each run builds its circuits in the middle blocks, in a place set partly by its initial weights.
- **Late**, every run sits in its own thin tube, inherited from neither its start nor its data order alone.
- Compare the toys: there, the initial weights decided the outcome almost completely (+0.99 with a new data order). In 160M they decide where the attention circuits sit, but not the late state.

## What this means for item 3 (spawning)

- The 160M data-seed runs are already "children spawned at step 0 with a new data order". Their attention memory (0.39–0.42 at 1k–4k) is the k = 0 reference.
- Item 3 asks how that memory grows when the copy is made later (k = 64, 256, 512, 1,000). Commit time = the k after which the child's memory reaches the same-seed level (the parent compared with itself 10,000 steps apart, 0.94–0.97 in the final stream).
- Item 3 should score the attention writes, not only the stream: that is where the memory lives.
