# Stage B — predictions and pass/fail thresholds (written 19 Nov 2026, before any Stage B data)

Scored automatically by `code/pg_followup.py` (`scorecard_stageB.csv`). Thresholds below are fixed; any change after
the run is labelled exploratory.

## Words and symbols
- **Main seeds**: PolyPythias seeds 0-9, except 410M seeds 3 and 4 (loss-spike outliers). 410M has 8 main seeds.
- **Top band**: diffusion modes 1-8 of the token-view activations (2048 probe tokens, centred, unit rows, bandwidth 1).
- **R**: chance-corrected overlap of the top band between two main seeds, averaged over pairs. **R_s**: seed s against all others.
- **I_s / O_s**: overlap of seed s's top band with its own layer-0 / last-layer top band.
- **F**: overlap of a 410M seed's top band with a 70M seed's top band at the same relative depth (all main pairs).
- **RankMe**: effective rank of the all-token covariance spectrum (exp of its entropy).
- **C(l, l')**: depth covariance of seed differences. P_s(l) is the N x N projector onto seed s's top band at layer l;
  C(l, l') = mean over seeds of <P_s(l) - Pbar(l), P_s(l') - Pbar(l')>, with Pbar the seed mean and <A, B> the sum
  of entrywise products. **xi**: correlation length along depth, in layers, from fitting the off-diagonal
  correlations over layers 1..L-1 with a pinned string with restoring force (xi = infinity is plain accumulation:
  a Brownian bridge). **lambda_n**: eigenvalues of C over layers 1..L-1, largest first.
- Small example for xi: in a chain of 6 layers where each layer copies the previous one's seed difference and adds
  fresh noise (no restoring force), layers 2 and 5 stay strongly correlated, sqrt(2/5) = 0.63 for a walk from the
  input. With a restoring force of xi = 1 layer the same pair is correlated about exp(-3) = 0.05.

## Instrument check (read first)
| id | test | threshold | if it fails |
|---|---|---|---|
| CHECK | top-band R re-measured at every size/step/layer shared with Part 1 | max abs difference < 0.02 | stop: nothing else is read until the difference is explained |

## Predictions
| id | question | test | threshold | prediction | confidence |
|---|---|---|---|---|---|
| M1a | Is the teacher (410M seed 0) typical? | final step, layers 5-16: seed 0 neither the min nor the max RankMe of the main seeds, and not the lowest R_s | >= 10 of 12 layers | PASS | 70% |
| M1b | Is the mid-layer rank spread two clusters? | same layers: largest gap between sorted log RankMe >= half the range, both sides >= 2 seeds | >= 6 of 12 layers | PASS | 50% |
| M2 | Is the late restructuring sharp? | 410M layer 23, R over 83k-113k (5k spacing): largest change inside any 10k window / total change | >= 0.6 | PASS | 60% |
| B1 | Does the output tie loosen first? | 410M layers 23 and 20, per main seed, 53k-113k: step where O_s has made half its drop <= the same step for R_s | >= 75% of seeds with both drops (>= 0.02), at each layer | PASS | 60% |
| B3/M6 | Do the late layers lose output-readability? | per main seed: mean logit-lens loss of layers 17-23 rises 83k -> 113k while the model's own loss falls | >= 75% of seeds | PASS | 50% |
| M3 | Is the mid-depth surplus there before the restructuring? | 410M at 83k, layers 11-16: R - F >= 0.2 | >= 4 of 6 layers | PASS | 65% |
| M4a | Depth or width? | final step, interior layers free of both boundaries (I < 0.25 and O < 0.5): count for 1B (16 layers, width 2048) vs 1.4B (24 layers, width 2048) | 1B < 1.4B | PASS | 55% |
| M4b | No interior at 6 layers | final step, 14M / 31M / 70M: layers with I < 0.25, O < 0.5 and R >= 0.7 | 0 for all three | PASS | 70% |
| B2 | Input reach grows more slowly than depth | final step, sizes with a value among 70M, 160M, 1B, 410M, 1.4B: Spearman(depth, first layer with I < 0.5 / depth) | < 0 | PASS | 70% |
| M5 | Any connectivity transition? (my hypothesis, exploratory) | mutual-kNN graph of the token activations: k at which the largest cluster reaches half the tokens, by size and step | read only | null: smooth change | — |
| M7b | Is there a restoring force along depth? | 410M at 8k: fitted xi vs the same fit on 40 simulated runs of plain accumulation (Brownian bridge) at matched amplitude (same seeds, layers, tokens and mean bulk overlap) | xi < null 5th percentile PASS; xi >= null median FAIL; else UNDECIDED | PASS | 50% |
| M7c | Flat-topped ladder? | 410M at 8k: lambda_1 / lambda_2 vs the same null | ratio < null 5th percentile PASS; >= null median FAIL; else UNDECIDED | PASS | 45% |
| M7d | Is the correlation length fixed in layers? (my size threshold) | 8k: calibrated xi(410M) / calibrated xi(160M) (depth ratio 2). Calibrated xi = the planted xi whose median estimate, at the observed amplitude, equals the observed estimate | < 1.5 PASS; > 1.7 FAIL; else UNDECIDED | PASS | 40% |
| M2b | (optional, only with `--lr-timing`) Is the late restructuring set by the absolute learning rate? | step after 83k at which the late-zone R has made half its drop: 410M layers 17-23, 160M layers 7-10, 70M layer 4 | 410M < 160M < 70M | PASS | 40% |
| M8 | Is what the loss uses shared across seeds? | per layer, R of the activations projected on the observer directions vs on the rest | set after W1 run A, before Stage B | — | — |

**Why M7 uses a simulated null (revised 19 Nov, after the self-test and still before any Stage B data).** The first
draft used fixed thresholds (xi upper bound < 12 layers; lambda_1 / lambda_2 < 2). The self-test showed they are biased:
seed overlaps saturate when seeds differ a lot, which shortens the apparent correlation length. A planted Brownian
bridge (no restoring force) at the overlap level of 410M's middle layers (0.6-0.85) reads as xi about 13-27 and
lambda_1 / lambda_2 about 3.0-3.9 instead of infinity and 4. Against the matched-amplitude null, the self-test gets
the planted answers right: a bridge at overlap 0.75 passes in 1 of 5 runs (false alarms are expected at about 5% per
test); a planted xi = 3 passes in 5 of 5; calibrated xi recovers a planted 3 as 2.93.

Confidence = my probability that the prediction passes. Basis for M7: the free pre-check on Part 1 tables
(`results/m7a_precheck.csv`) fits the 1 - R depth profile alone. Finite xi was only clearly preferred for 410M at 13k
(xi 5.0, delta AIC 6.6); at 8k the evidence is weak (xi 7.1, delta AIC 0.7). For 160M and 70M the profile alone
cannot tell a restoring force from plain accumulation. That profile fit also suffers from the saturation described
below (it flattens the top of the profile), so it counts for little. The off-diagonal of C against the matched null,
which Stage B measures, is the real test.

## What the outcomes would mean
- **M7b and M7c both FAIL**: seed differences along depth behave like plain accumulation through the residual stream.
  The "bulk with a restoring force" reading of the boundary theory is dropped; R ~ I + O stays as a description only.
- **M7b/M7c PASS, M7d FAIL**: there is a bulk, but its length scales with depth: no fixed-size interior, so this
  route to my size threshold fails.
- **M7b, M7c, M7d all PASS**: a fixed correlation length in layers; models deeper than about pi * xi layers have
  room for an interior. That is the testable form of my threshold, and M4 is its independent check.
- **M3 FAIL at 83k and at the final step**: the mid-depth surplus is an artefact of the Part 1 F (seed 0 only);
  Part 2's band arm loses its target.
- **B1 FAIL**: the output tie does not loosen first; the restructuring starts inside the late layers.
