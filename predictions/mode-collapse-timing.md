---
title: Step D predictions — does the mode collapse follow the decoupling?
date: 2026-11-27
status: registered before any step D data exists
scorer: code/pg_modes_score.py (thresholds copied from this file)
---

# Step D: predictions (registered 27 Nov 2026, before the run)

## The question in one line

In Pythia-70M the number of strong whole-depth modes falls from about 18 to about 4 late in training. Does that fall start a fixed time after the final stream stops agreeing with the logits (the "decoupling" clock), or at about the same step in every seed whatever happened before (the "schedule" clock)?

## Symbols

- **Whole-depth Jacobian** $J$: a $512 \times 512$ matrix. If you nudge the stream entering block 0 at one token by a column vector $\delta$, the output after all 6 blocks changes by $J\delta$ (averaged over 128 documents).
- **Gains** $s_1 \ge s_2 \ge \dots$: the singular values of $J$ (24 measured).
- **Mode count** $n = (\sum_i s_i^2)^2 / \sum_i s_i^4$. Example: gains $(4, 2, 2, 1)$ give $25^2/289 = 2.2$, so "about two strong modes". Multiplying all gains by 3 leaves $n$ unchanged.
- **$O_8$**: chance-corrected agreement between the 8-nearest-neighbour graph of the final stream and that of the logits (1 = same neighbours, 0 = chance).
- **Decoupling step** $t_d$: the first step at or after 30,000 where $O_8 < 0.7$. These are already measured (step A): seed 3 78k, seed 4 44k, seed 5 61k, seed 6 64k, seed 7 62k, seed 8 49k, seed 9 59k.
- **Baseline** $b$: the median mode count over steps 30,000 to 40,000 of one seed.
- **Collapse onset** $t_c$: the first step at or after 30,000 where $n < 0.8\,b$ for 3 measurements in a row (measurements every 2,000 steps). If none happens by 130,000, the onset is set to 132,000 ("censored").
- **Lag** $t_c - t_d$.

## What I already know (training set, seeds 0–2, already seen)

| seed | $t_d$ | $b$ | $t_c$ (rule above) | lag |
|---|---|---|---|---|
| 0 | 69k | 17.3 | 88k | 19k |
| 1 | 55k | 19.7 | 92k | 37k |
| 2 | 56k | 17.1 | 82k | 26k |

The order does not match: seed 1 decoupled first but collapsed last. The onsets spread less (82k to 92k) than the lags (19k to 37k). With three seeds this is weak evidence, but it points to the schedule clock.

Already in hand and not looked at: mode values for seeds 3–9 at steps 8k and 83k (v7). The 143k values were seen today by accident: all seven seeds sit between 3.1 and 5.5, so every seed has collapsed by the end. That fact does not touch the timing question.

## Data

- 70M seeds 3–9, steps 30,000 to 130,000 every 2,000: 51 steps × 7 seeds = 357 checkpoints.
- Same Jacobian code as v7 (pg_jac.collect_jac: 128 probe documents, 160 tokens, 24 probes, exact forward-mode derivatives).
- Nothing else is measured.

## Rows

| id | test | threshold | my probability it passes |
|---|---|---|---|
| Q0 | quality gate: all 51 measurements present and a quiet baseline (SD ≤ 1.0, $b \ge 12$) | ≥ 6 of 7 seeds each | 90% |
| D1 | **decoupling clock**: Spearman rank correlation between $t_d$ and $t_c$ over the 7 seeds | ≥ 0.71 (one-sided $p \approx 0.05$ for 7 seeds) | 25% |
| D2 | order: $t_c > t_d$ | ≥ 6 of 7 | 85% |
| D3 | lag between 10,000 and 45,000 steps (seeds 0–2 range 19k–37k, widened) | ≥ 5 of 7 | 55% |
| D4 | **schedule clock** (rival of D1): SD of $t_c$ across seeds < SD of the lags | SD $t_c$ < SD lag | 65% |

## How to read the outcomes

- **D1 PASS, D4 FAIL**: the collapse is caused (or at least timed) by the decoupling. The late geometry is one story: the stream stops tracking the logits, and later the depth stack folds onto a few modes.
- **D1 FAIL, D4 PASS**: the collapse is timed by the learning-rate schedule (cosine decay), not by the decoupling. The two late events are separate. This is my expected outcome.
- **D2 PASS alone**: decoupling always comes first, but that may only mean it happens earlier in general. It is not evidence of a link without D1.
- **Both D1 and D4 FAIL**: neither clock explains the timing; the onset is seed-specific in a way neither event predicts.

## Exploratory (not scored)

- Mode count against step for all 10 seeds on one plot, with $t_d$ marked.
- The same plot against the learning rate instead of the step.
- Top gain $s_1$ against step (does the collapse come from one gain growing, or the others shrinking?).
