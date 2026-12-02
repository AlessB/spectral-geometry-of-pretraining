---
title: v9 item 4 (valley test) — results
date: 2026-11-30
predictions: predictions/valley-test.md (registered before any download; note of 30 Nov marks the first run void)
data: data/laptop_v9d/results_v2/ (valley_losses.csv, valley_barriers.csv, valley_part_barriers.csv, scorecard_V.csv, logs); V0b from data/laptop_v9d/valley_init_check.csv
figure data: data/laptop_v9d/results_v2/v9d_fig_barrier_by_step.csv
run: RTX 4070 laptop, 29-30 Nov 2026, released checkpoints only (26.9 GB), no cost
---

# v9 item 4: what the valley test found

## Symbols

- **θ_A, θ_B:** the weights of two runs at the same step, each as one column vector.
- **L(α):** loss of the model with weights (1 − α)·θ_A + α·θ_B on 256 probe sequences of 256 tokens, α = 0, 0.25, 0.5, 0.75, 1.
- **Barrier B:** the largest amount by which L(α) exceeds the straight line between L(0) and L(1). Example: ends 2.9 and 3.1, midpoint 3.6, gives B = 0.6. B near 0 = one valley. Losses are in nats; a model that has learned nothing scores about 10.8.
- **Same-start pair:** same initial weights, different data order. **Same-order pair:** same data order, different initial weights.

## The first run was void

My first version read the checkpoints wrongly: every model scored a loss of 11 or more. None of its numbers are used. The loader was replaced by the library's own, a stop rule and an instrument row (V0c) were added, and the run was repeated into `results_v2`. End losses in the re-run are 3.48 (70M at 2,000) and 2.57–3.26 (160M), as they should be.

## Registered scorecard (recomputed from valley_barriers.csv; matches scorecard_V.csv)

| Row | Prediction | Result | Verdict | My probability |
|---|---|---|---|---|
| V0 (instrument) | self-pair barrier 0 | 0.00000 over 9 | PASS | 99% |
| V0b (instrument) | data-seed runs start from seed 0's weights; corrected weight-seed runs and seed 1 do not | 0.000; 1.414 | PASS | 90% |
| V0c (instrument) | every end loss < 6 | largest 3.483 | PASS | — |
| V1 | 160M same-start pairs at 2,000: B < 0.05 in 6 of 6 | 3 of 6 (0.046–0.071) | **FAIL** | 80% |
| V2 | 70M different seeds at 2,000: B > 0.1 in 6 of 6 | 6 of 6 (5.46–5.97) | PASS | 85% |
| V3 | same-start mean B > 0.1 at 143,000 | 5.10 | PASS | 60% |
| V4 | same-start B below new-start B at 8 of 8 steps | 8 of 8 | PASS | 75% |
| V5 | same order vs all new within 20% at 143,000 | 11.82 vs 11.23 (5%) | PASS | 65% |
| V6 | valley-exit step in {16,000; 33,000; 63,000} | 4,000 | **FAIL** | 35% |

4 of 6 scored rows passed; 3 of 3 instrument rows passed.

## The numbers

Mean barrier (range over pairs), 160M:

| Step | Same start, new order (6 pairs) | New start, same order (3) | New start, new order (3) | Same-start as share of new-start |
|---|---|---|---|---|
| 2,000 | 0.06 (0.05–0.07) | 5.99 | 6.11 | 1% |
| 4,000 | 0.25 (0.23–0.27) | 6.54 | 6.60 | 4% |
| 8,000 | 0.52 (0.49–0.55) | 6.74 | 6.56 | 8% |
| 16,000 | 0.86 (0.83–0.91) | 7.01 | 6.75 | 12% |
| 33,000 | 1.30 (1.25–1.35) | 7.13 | 7.24 | 18% |
| 63,000 | 1.97 (1.86–2.04) | 7.38 | 7.21 | 27% |
| 103,000 | 3.88 (2.91–5.15) | 7.88 | 7.58 | 50% |
| 143,000 | 5.10 (3.87–6.62) | 11.82 | 11.23 | 44% |

70M, four seeds at step 2,000: 5.70 (5.46–5.97).

## What it says

1. **Different initial weights are apart from the start.** At step 2,000 the midpoint between two seeds already scores about 9, close to an untrained model. Without relabelling neurons this means "different valley or different labelling", not necessarily a different function (Entezari et al. 2022; Ainsworth et al. 2023).
2. **Same initial weights: there is no shared valley that is left at some moment.** The barrier grows smoothly from 0.06 to 5.10, roughly in proportion to the step on a log-log plot (slope 0.94 over all steps, 0.73 from 4,000 to 63,000). V6 asked for an exit step and got 4,000 by its threshold, but the honest reading is that the registered idea of an "exit step" was wrong: **commitment is gradual**.
3. **The six same-start pairs agree closely until 63,000** (spread under 10%), then split: pairs with the original seed 0 jump to 4.8 at 103,000 against 3.0 for pairs among the data-seed runs. Seed 0's own loss is worse there (2.60 against 2.57). Seed 0 is the original Pythia run; the data-seed runs were trained later for PolyPythias. I can't tell from these files whether that is a property of seed 0 or of how it was trained.
4. **Sharing the data order gives nothing** (V5): the same-order and all-new barriers are within 4% of each other at every step before the last, and 5% at the last.
5. **V1 failed narrowly.** At 160M the same-start barrier at step 2,000 is 0.046–0.071, small but not zero. The 70M copies of item 3 had 0.000 with a dip. Frankle et al. 2020 report the same direction in vision: larger networks are less stable to data order early in training. Here it is two sizes and two different set-ups (my replica against released runs), so it is a hint only.

## Exploratory

- **Where the weights separate.** Only one part interpolated, at the midpoint; excess loss over run A:

| Step | Same start: attention | MLP | rest | New start: attention | MLP | rest |
|---|---|---|---|---|---|---|
| 2,000 | 0.10 | 0.10 | 0.03 | 3.3 | 5.0 | 2.5 |
| 33,000 | 1.06 | 1.71 | 0.29 | 4.3 | 8.1 | 3.5 |
| 143,000 | 2.85 | 7.34 | 4.55 | 5.9 | 12.2 | 7.9 |

  For same-start runs the MLP weights separate most and the attention weights least. That fits item 2's geometry: the memory of the start lasts longest in the attention writes (0.17 at the end) and is nearly gone in the MLP writes (0.06). ("New start" here averages same-order and all-new pairs.)
- **Timing against the geometry.** The largest jump of the same-start barrier is between 63,000 and 103,000 (×2.0). Item 2 found the memory of the start gone from the stream from 93,000, and step D put the late collapse of 70M seeds at 64,000–106,000. Same window, different models and measures: a pointer, not a result.
- **Seed 1 and weight-seed 1 (corrected)** are the same distance from seed 0 at step 0 to six decimals (1.414193). They may share initial weights. Not checked directly; no registered row depends on it.

## How this sits with the other items

- Item 2 (geometry): initial weights remembered, data order not. Item 3 (intervention): with the start fixed, noise moves a run a quarter of the way to another seed. Item 4 (weights): with the start fixed, runs stay comparable and drift apart steadily; with a new start they are never comparable; the data order adds nothing.
- All three say the same thing by different instruments: **the seed lottery is drawn at initialisation, and what follows is a gradual drift, not a decision point.**

## Limits

- No neuron relabelling, so points 1 and 4 are statements about raw weight space.
- One initialisation for the same-start pairs (seed 0's); 6 pairs, of which 3 include seed 0 itself.
- Loss on 256 probe sequences; 5 points on the line (the peak is at the midpoint in every pair, so finer spacing is unlikely to change B).
- 160M only for the time course; 70M only at step 2,000.
- I saw the void run's numbers before the re-run; they carried no information about the real barriers, and no threshold was changed.

## Prior work

Frankle, Dziugaite, Roy and Carbin 2020 (method; early instability of larger networks). Entezari et al. 2022 and Ainsworth et al. 2023 (barriers between seeds and relabelling). Adilova, Fischer and Jaggi 2023 (layer-wise barriers). Altıntaş et al. 2025 (perturbation at time t, barrier at the end). van der Wal et al. 2025 (the runs). Not found: barriers on the PolyPythias decoupled runs; I searched once, not exhaustively.
