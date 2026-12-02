---
title: v9 item 5 (graph read-outs) — results
date: 2026-11-30
predictions: predictions/graph-readouts.md (registered before the modes were computed)
data: data/laptop_v9d/geom/ (geom_metrics.csv, scorecard_G.csv, logs); figure data data/laptop_v9d/geom/v9e_fig_logit_gap.csv
run: RTX 4070 laptop, 30 Nov 2026; modes of the 67 item-4 checkpoints, then pg_geom.py on the CPU; no cost
---

# v9 item 5: three graph read-outs and a behaviour check

## Verification

- `geom_metrics.csv`: 2,474 rows, one per checkpoint and component; all 7 runs of 160M at 9 steps, 70M seeds 0–3 at 2,000; no duplicates, no missing values.
- C1, W2, H1, T0 and W1 recomputed from `geom_metrics.csv` with the registered scorer: same values as `scorecard_G.csv`.
- **B1 is not yet verified from files.** It reads the per-token losses in `geom/tok_loss/`, which were not copied (only `*.csv` were). The numbers below are from the laptop's scorer output.
- A restart of the laptop during the modes step left one mode file empty (160M weight-seed 2c, step 103,000). It was moved to `results_v2/_to_delete/` and recomputed before the measure step. The save now forces the data to disk before renaming and re-reads the file.

## Registered scorecard: 5 of 6 passed

| Row | Prediction | Result | Verdict | My probability |
|---|---|---|---|---|
| T0 (instrument) | loss on the smooth modes of the final stream, z > 5 in all trained checkpoints | 60 of 60, smallest z 24.0 | PASS | 90% |
| W1 | loss smoother with depth, Spearman ≥ 0.8 in ≥ 6 of 7 runs (143,000) | 1 of 7 (0.71–0.80) | FAIL | 60% |
| C1 | spectral gap sees the start: memory ratio ≤ 0.8 | 0.52 (0.199 / 0.381) | PASS | 40% |
| W2 | loss wavelets see it | 0.38 (0.148 / 0.386) | PASS | 45% |
| H1 | persistent homology sees it | 0.66 (0.476 / 0.721) | PASS | 35% |
| B1 | behaviour does not see it: \|gap\| ≤ 0.02 | 0.965 vs 0.963, gap +0.001 | PASS (from the laptop output) | 50% |

Memory ratio = mean distance of the three same-start runs to seed 0, divided by that of the three new-start runs, over the 12 attention writes at steps 4,000 and 8,000, each read-out scaled by its spread over runs.

## Checks after the data (exploratory)

**Placebo.** Same calculation with weight-seed 1c as the reference, so the "same-start" group (the data-seed runs) shares nothing with it:

| Read-out | Real ratio | Placebo ratio |
|---|---|---|
| spectral gap | 0.52 | 0.98 |
| loss wavelets | 0.38 | 0.59 |
| persistent homology | 0.66 | 1.29 |

The gap and homology results are clean. The wavelet result is partly a property of the data-seed runs themselves (they are closer to everyone on this read-out), so W2's pass is weaker than its number suggests.

**Over training**, attention writes (gap / wavelets / homology):

| Steps | Gap | Wavelets | Homology |
|---|---|---|---|
| 2,000 | 0.39 | 0.67 | 0.55 |
| 16,000–33,000 | 0.50 | 0.38 | 0.63 |
| 63,000–103,000 | 0.77 | 0.78 | 0.74 |
| 143,000 | 1.11 | 0.84 | 1.21 |

The scalar read-outs lose the memory by the end; A_8 still sees 0.17 there (item 2). Each read-out compresses a graph to one to six numbers; A_8 compares whole operators.

**Smoothness of the loss is small everywhere** (0.004–0.026), but well above chance (T0). On the final stream the loss mostly varies between neighbouring tokens; the part that follows the graph is real but small. Smoothness rises with depth to the second-to-last stream layer (0.026 at 143,000) and drops at the last (0.006), which is why W1 failed.

## Not predicted: the logit graph splits late

Spectral gap of the logit token graph, 160M:

| Step | 63,000 | 103,000 | 143,000 |
|---|---|---|---|
| range over 7 runs | 0.76–0.81 | 0.33–0.75 | 0.03–0.29 |
| seed 0 | 0.76 | 0.33 | 0.03 |

- In every run, exactly one slow mode appears (λ₁ > 0.5): the logit geometry nearly splits into two groups of tokens. By Cheeger, the best cut's conductance is at most √(2 × 0.03) = 0.25 for seed 0.
- The 70M seeds at step 2,000 sit at 0.79.
- Same window as the late logit drift between seeds (item 1), the barrier jump (item 4) and the 70M mode collapse (step D). Seed 0 goes first and furthest here and also had the largest barrier jump in item 4.
- Open: which tokens fall on each side. That needs the per-token values of the slow mode, which are in the mode files.

## What it adds

- The "initial weights are remembered" result no longer rests on one instrument: the spectral gap and persistent homology see it, with clean placebos.
- Behaviour does not see it: the tokens the model gets right are the same for a shared start and a new start. This connects the geometry result to behaviour-level studies that find no lasting seed effect.
- A new late-training event in the logit geometry, consistent across runs.

## Limits

- One initialisation for the same-start runs; three runs per group; 160M.
- B1 not yet verified from files.
- Memory ratios at other steps and the placebo were computed after the data.
