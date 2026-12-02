# v7.2 addendum: scoring rules fixed before the main collection is read (23 Nov 2026)

Written after the 70M pilot finished and before any file of 160M or 410M was read. Of the pilot, only the summary
read-out was seen (seed agreement at the final step, noise floor, adjoint check); no velocity, event step or
observed-part number.

Symbols. A_t: chance-corrected agreement of two diffusion operators at diffusion time t. Velocity: (1 − A_8)
between two consecutive checkpoints of one run, per decade of steps, where a step s sits at log10(s + 1).
R: chance-corrected overlap of the top band (modes 1–8) between two seeds. Observed part of a layer: H V_r, with
H the 2048 × d activations, V_r the top r directions of the observer covariance, r its participation ratio.

## 1. New row M8e (random-part control)

Run E′ showed that a part of the right dimension can look reproducible for trivial reasons. The control draws, for
each model and layer, a random r-dimensional subspace (3 draws, fixed seeds), splits H the same way, and measures
R of that random part (R_rand) and of its complement (R_rand_rest).

| id | test | threshold | prediction |
|---|---|---|---|
| M8e | 410M, step 143000, layers 17–23: R_obs − R_rand | > 0 in ≥ 5 of 7 layers | PASS (50%) |

Why only 50%: a random projection to r dimensions keeps distances roughly intact, so the random part may be about
as reproducible as the whole stream. If M8e fails, M8b says nothing special about the observed directions,
whatever its own verdict. The same table for 410M at 8k, layers 5–13, is reported as exploratory.

## 2. Registered grid for C and T

C1–C4 and T1–T5 were written when every movie run had the 33 movie steps. 70M now has 154 checkpoints, 1,000
steps apart after step 1000. Two late neighbours are 0.003 decades apart, so a velocity per decade there is the
noise of A_8 divided by 0.003 and would win every "largest velocity" contest. The registered scores use the 33
steps for all three sizes. The 154-step series of 70M is reported as exploratory, with velocity per 1,000 steps.

## 3. Definitions left open in v7

- C2, depth of block l among L blocks: (l + 0.5) / L. The value l / (L − 1) is printed next to it.
- C1, "stream after block l": stream layer l + 1 (layer 0 is the embedding).
- C4, seed mean: over the main seeds present at the final step.
- T1, T3, T5, event step: the later checkpoint of the interval with the largest velocity on the 33-step grid.
- T2, loss change: |loss(113000) − loss(83000)| per seed.
- T3 is loose by construction (any of L attention layers may match); the distances are printed for every run.

## 4. Code

`pg_v7_score.py` (scorer), `pg_v7_score_selftest.py` (18 planted verdicts: every row built to pass, then to fail).
`run_v7.sh follow` now runs both scoring steps after the timeline.
