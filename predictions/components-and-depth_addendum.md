---
name: predictions/components-and-depth_addendum.md
description: Stage B v6 scorecard additions M8b-d, M8b-CCA, M9, M10a-b with thresholds, written before any Stage B data
---
# Stage B: predictions added in v6 (21 Nov 2026, before any Stage B data)

Adds to `predictions/components-and-depth.md`; that file's thresholds are unchanged. Scored by `code/pg_followup.py` v6
(`scorecard_v6`), checked on planted tables by `pg_followup_selftest.py` (30 checks pass).

## New words and symbols
- **Observed part / free part of a layer.** The collector stores, per layer, the eigenvectors of the error Gram matrix
  Σ g g^T, where g is the loss gradient with respect to that layer's hidden state, over the probe tokens. Keep the top
  r of them, r = round(participation ratio of the eigenvalues), the same rule as in v5. The observed part is the
  activations projected onto those r directions, the free part is what is left. Small example: in a 3-dimensional
  layer where every gradient points along e_1, r = 1, the observed part is the first coordinate and the free part the
  other two.
- **R_obs, R_unobs**: the usual top-band seed agreement R, computed on the observed part and on the free part.
- **CCA_obs, CCA_unobs (dimension-matched).** For two seeds a and b: take the top k principal components of each seed's
  observed part, with k = min(8, r_a, r_b), and the mean of the k canonical correlations between them (ridge 0.1 on
  z-scored features, as Horoi et al. 2024). The free part uses the same k. Averaged over main-seed pairs.
  Why matched: canonical correlations grow with the number of columns even for unrelated data. Two independent
  Gaussian matrices with 512 rows give a mean top-8 correlation of 0.09 at 8 columns and 0.73 at 120 columns
  (measured 21 Nov), and the free part has about 100 times more columns than the observed part.
- **top_eig_frac**: largest eigenvalue of the all-token activation covariance divided by the sum of its eigenvalues.
- **DSE** (diffusion spectral entropy, Liao et al.): with all N eigenvalues λ_i of the diffusion operator and
  a_i = |λ_i|^t / Σ_j |λ_j|^t, DSE = −Σ a_i log a_i. t = 1 is scored; t = 2 is a side table. Three tight, far-apart
  clusters give DSE = log 3 = 1.10: DSE counts clusters on a log scale.
- Seed means use the main seeds (410M: 8).

## Predictions
| id | test | threshold | prediction |
|---|---|---|---|
| M8b | 410M, final step, layers 17-23: R_obs − R_unobs | > 0 in ≥ 5 of 7 layers and mean ≥ 0.05 | PASS (60%) |
| M8b-CCA | same layers: CCA_obs − CCA_unobs (dimension-matched) | > 0 in ≥ 5 of 7 layers | PASS (55%) |
| M8c | 410M, layers 17-23, 83k → 143k: layer mean of [change in R_unobs − change in R_obs] | ≤ −0.03 (the free part loses more agreement) | PASS (50%) |
| M8d | 410M at 8k, layers 5-13: R_obs − R_unobs | > 0 in ≥ 7 of 9 layers | PASS (55%) |
| M9 | seed-mean top_eig_frac over the last quarter of layers (l ≥ ⌈0.75 L⌉), 143k / 8k | ≥ 1.5 in 70M, 160M and 410M, and < 1.2 in 1B and 1.4B | PASS (45%) |
| M10a | 410M layers 17-23: seed-mean DSE (t = 1) at 113k vs 83k | lower at 113k in ≥ 5 of 7 layers | PASS (60%) |
| M10b | 410M layers 5-13: seed-mean DSE (t = 1) at 83k vs 8k | higher at 83k in ≥ 7 of 9 layers | PASS (50%) |

## Notes
- The dimension matching in M8b-CCA was added on 21 Nov, after a W1 run-E′ smoke test (300 training steps, numbers
  without meaning) showed the unmatched CCA higher on the free part everywhere. It was not specified beforehand. No
  Stage B data existed at that time.
- M8 rows exist only at 8k, 83k and 143k (the steps where the collector stores observer directions).
- Cost: the full spectrum adds about 200 kB per checkpoint (about 45 MB in all); the principal components add about
  3 MB per checkpoint at those three steps. No extra GPU time to speak of.
