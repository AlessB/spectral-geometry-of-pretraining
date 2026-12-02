---
title: v9 item 3 (spawning) — results
date: 2026-11-29
predictions: predictions/spawning.md (with the amendment of 27 Nov, made before any data)
data: data/results_v9c/pg_v9c_results.tgz (scorecard_S.csv, spawn_distances.csv, spawn_lmc_*.csv, 10 run logs)
exploratory analysis: code/pg_spawn_analysis.py -> data/results_v9c/analysis/*.csv (written after the data; not registered)
run: 3 x RTX 4090, 28-29 Nov 2026, 10 runs, about 20.6 h, about $57
---

# v9 item 3: what the spawning run found

## Symbols

- **Original:** my replica of Pythia-70M seed 0, steps 0 to 2,000.
- **Copy made at k:** loads the original's full training state at step k and continues to 2,000 with the same rows reshuffled (inside blocks of 1,000 steps from k).
- **Control:** a copy that keeps the original's row order. Only GPU rounding differs.
- **d:** 1 − A_8 between a copy and the original at the same step, averaged over the six attention blocks unless said otherwise. 0 = same geometry. Two identical checkpoints give d within ±0.001.
- **Seed scale:** d between two different released seeds at step 2,000. Attention: 0.462.
- **Age:** steps since the copy was made.
- **τ (tau):** the sum of the learning rates of a copy's updates since it was made. Example: 3 updates at learning rate 0.001 give τ = 0.003. The whole run has τ = 1.28.

## Registered scorecard (verified against `scorecard_S.csv` and recomputed from `spawn_distances.csv`)

| Row | Prediction | Result | Verdict |
|---|---|---|---|
| S0 (instrument) | control ≤ 0.3 × reshuffled copy (both made at 64, read at 1,064) | 0.057 vs 0.083, share 0.68 | **FAIL** |
| S0b (instrument) | same for copies made at 1,000, read at 2,000 | 0.048 vs 0.112, share 0.43 | **FAIL** |
| S1 | later copies stay closer at equal horizon (Spearman ≤ −0.9) | −0.30 | **FAIL** |
| S2 | copy made at 0 ends 0.2–0.7 of a seed's distance away | 0.34 | **PASS** |
| S3 | commit step ≥ 512 | k\* = 512, but the step-0 copy is only 2.3 × the noise floor (needs 4 ×) | **NOT SCORABLE** |
| S4 | attention block 2 closer than blocks 3–5 for the copy made at 512 | 0.051 vs 0.082 | **PASS** |

2 of 4 scored rows passed, both instrument checks failed, 1 row not scorable. My stated probabilities were 70 / 60 / 70 / 55 / 55 / 50%.

**The instrument checks failed for a physical reason, not a bug.** The control starts bit-identical: d is 0.000 and the two training losses agree to 5 decimals for the first 27 steps (control at 64) and 6 steps (control at 1,000). The straight-line check and all 10 logs ran without errors.

## What the data say (exploratory unless marked)

### 1. Training is chaotic: GPU rounding alone moves a run about two-thirds as far as a new data order

- Window means of attention d (mean ± standard error over the readings in the window):

| Window | Control | Reshuffled copy, same k | Share |
|---|---|---|---|
| made at 64, age 500–1,000 | 0.042 ± 0.004 | 0.066 ± 0.005 | 0.63 |
| made at 64, steps 1,500–2,000 | 0.082 ± 0.008 | 0.114 ± 0.009 | 0.72 |
| made at 1,000, steps 1,500–2,000 | 0.056 ± 0.005 | 0.085 ± 0.005 | 0.66 |

- **Growth rate of the rounding noise.** Both runs see the same batch at each step, so |Δloss| between control and original measures the divergence directly. It grows exponentially, then saturates:

| Control made at | First non-zero |Δloss| | Grows ×10 every | Plateau (median |Δloss|) |
|---|---|---|---|
| 64 (learning rate 4.5e-5) | age 27 | 18 steps | 0.008 |
| 1,000 (learning rate 7.0e-4) | age 6 | 15 steps | 0.008 |

  So a difference of about one part in 10 million becomes macroscopic in roughly 100 steps. In the language of dynamical systems this is a positive Lyapunov exponent of about 0.13–0.15 per step.

- **Consequence for item 2.** "Data-order memory" and "rounding-noise memory" are nearly the same size. The data order is not a special cause: any tiny perturbation is amplified to about the same level. That agrees with item 2, where data-order memory at 160M never exceeded 0.08.

### 2. The divergence saturates far below a seed's distance, and all copies stay in one valley

- End window (steps 1,500–2,000), d and its share of the seed scale:

| Part | Reshuffled, made at 0 | Control, made at 64 | Seed scale | Reshuffled / seed | Control / seed |
|---|---|---|---|---|---|
| attention writes | 0.126 (repeat: 0.128) | 0.082 | 0.462 | 0.27 | 0.18 |
| MLP writes | 0.078 | 0.048 | 0.293 | 0.27 | 0.16 |
| stream | 0.040 | 0.028 | 0.131 | 0.31 | 0.21 |
| logits | 0.029 | 0.016 | 0.054 | 0.54 | 0.30 |

  The registered S2 value (0.34, one reading at step 2,000) and the window value (0.27) agree within the reading noise.

- **Straight-line loss check (Frankle et al. 2020 method; not scored).** Barrier = 0.000 for all 9 copies, including both made at step 0. The loss on the line is in fact lower than at both ends (original 3.531; midpoint 3.517 for the step-0 copy, 3.492 for the copy made at 1,000). So every copy sits in the original's valley, and the midpoint is better because averaging two noisy runs cancels noise.

- **Reading.** Chaos scrambles the run within a bounded region: about a quarter of the way to a different seed in geometry, and inside one loss valley. Leaving that region takes a different initialisation. This is the item 2 result (initialisation is remembered, order is not) seen as an intervention.

### 3. No commitment in the first 1,000 steps; at equal age, later copies drift *more*

- S1 predicted later copies stay closer. On window means (age 500–1,000) the order is the reverse, and monotone:

| Copy made at | 0 | 64 | 256 | 512 | 1,000 |
|---|---|---|---|---|---|
| attention d, age 500–1,000 | 0.053 | 0.066 | 0.070 | 0.076 | 0.085 |

  Standard errors are 0.005–0.007; the two repeats agree (0.053 / 0.053 and 0.076 / 0.077).

- **Why: the learning-rate warm-up is a confound I did not design for.** The learning rate rises linearly until step 1,430. A copy made at 0 spends its 1,000 steps at a low learning rate; a copy made at 1,000 spends them near the peak. "Equal horizon in steps" is therefore not an equal amount of movement.

- **Against τ instead of age, the copies made at 0–512 fall close to one curve:**

| τ since the copy was made | k = 0 | 64 | 256 | 512 | 1,000 |
|---|---|---|---|---|---|
| 0.1–0.2 | 0.042 | 0.045 | 0.039 | 0.042 | 0.082 |
| 0.2–0.3 | 0.066 | 0.062 | 0.051 | 0.064 | 0.086 |
| 0.45–0.6 | 0.118 | 0.104 | 0.104 | 0.097 | 0.082 |
| 0.8–1.0 | 0.114 | 0.098 | 0.089 | 0.084 | 0.100 |
| 1.0–1.3 | 0.135 | 0.129 | 0.103 | 0.098 | — |

  The spread across k is 0.32 (relative) by τ against 0.56 by age.

- **A weak commitment signal, post hoc.** At equal τ above 0.3, later copies are 15–30% closer in most bins (for example 0.135, 0.129, 0.103, 0.098 at τ 1.0–1.3). The copy made at 1,000 rises fast and then stops near 0.08–0.10. This is the direction S1 predicted, but much weaker, found after the data, and with one or two runs per k. It is a hypothesis for a later test, not a result.

### 4. S4 holds up; S1 and S3 as registered were too noisy to score

- One reading of d moves by about ±0.03 between neighbouring measurements (attention d of the step-0 copy at steps 1,000–1,064: 0.133, 0.104, 0.147, 0.078, 0.141). S1, S3 and S4 each used one reading. That was a design flaw: the rows should have used window means.
- **S4 survives averaging and the repeat.** For the copies made at 512, age 500–1,000: block 2 is 0.070 vs 0.094 for blocks 3–5 (repeat: 0.066 vs 0.097). Over all reshuffled copies the order by block is 0 (0.033) < 1 (0.047) < 5 (0.064) ≈ 2 (0.067) < 4 (0.078) < 3 (0.108). Blocks 3 and 4, which item 1 found branching between seeds at step 1,000, are also the most sensitive here.
- **S3 stays unscorable.** With the control at two-thirds of a reshuffle, "half of the step-0 copy's distance" is at or below the noise floor.

## Prior work (credit)

- **Summers & Dinneen 2021** (ICML, arXiv 2103.04514) showed in vision and small language models that every source of nondeterminism gives similar run-to-run diversity, down to a one-bit change in one weight. My finding 1 is the same phenomenon, measured in LLM pre-training with a geometry measure and with the growth rate.
- **Altıntaş, Kwok, Raffel & Rolnick 2025** (ICML, arXiv 2506.13234) perturb a copy at time t and train both with identical noise; they report an early chaotic phase whose sensitivity falls quickly with training time. My controls are that design with rounding as the perturbation. We do **not** see the sensitivity fall within the first 1,000 steps (growth ×10 every 15–18 steps at both 64 and 1,000), but 1,000 steps is 0.7% of the run and still inside warm-up.
- **Frankle, Dziugaite, Roy & Carbin 2020** defined the copy-and-reshuffle test and the loss barrier. They found small networks stable from initialisation and large ones only after early training. My 70M model has barrier 0 from step 0, but only over a 2,000-step horizon; a barrier could still open later in training.
- **Fort et al. 2020** describe the same early chaotic phase from the loss-landscape side.

What I have not found in these papers: the split by part of the network (attention, MLP, stream, logits) against a seed scale, and the collapse onto integrated learning rate. I have not searched for the second specifically.

## Limits

- One model size (70M), one original seed, the first 1.4% of training, all inside warm-up.
- One or two runs per spawn step; the controls are one run each.
- The seed scale comes from the released seeds (different initialisation *and* order), measured with the same probe.
- The τ collapse and the weak commitment signal were found after seeing the data.
- No barrier was measured between different released seeds at step 2,000, so "one valley per initialisation" is shown only on the same-initialisation side.

## What it changes

1. **Item 2's headline gets stronger and simpler:** within one initialisation, runs differ by amplified noise (about a quarter of a seed's distance, one valley); the initialisation sets the rest.
2. **The "commit time" question can't be answered in the first 1,000 steps** with this design. A proper test needs copies made after warm-up (for example 2,000, 4,000, 8,000, 16,000), compared at equal τ, with window means and 2–3 repeats.
3. **A free check on the laptop:** the loss barrier between two released seeds at step 2,000 (and later). If it is above 0 where my same-initialisation copies have 0, that closes the "one valley per initialisation" claim.
