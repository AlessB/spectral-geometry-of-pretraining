# v8 step C: previous-token geometry before the induction loss, 10 seeds of 70M (results)

26 November 2026. Predictions registered in `code/pg_prev.py` before reading any checkpoint.
Data: `data/results_v8c/pg_v8c_results.tgz` (30 released checkpoints: seeds 0 to 9 at steps 256, 512, 1,000).
Verdicts recomputed from `prev_table.csv`: identical.

Symbols. C(previous): share of the "same previous token" class structure captured by the top 140 diffusion modes of
an attention write, on the first copy of the permutation probe, chance-corrected (0 = chance, 1 = full; an untrained
model gives about 0.02). Induction gap: loss on the first copy minus loss on the second copy.

## Scorecard: 3 of 3

| id | prediction | result | verdict |
|---|---|---|---|
| P1 | step 512: best attention layer has C(previous) ≥ 0.10 and gap < 0.1, ≥ 7 of 9 seeds | 9 of 9 | PASS |
| P1b | same, block 2 only | 9 of 9 | PASS |
| P2 | C(previous) higher at 512 than at 256, ≥ 7 of 9 | 9 of 9 | PASS |

## Numbers (all 10 seeds)

| | step 256 | step 512 | step 1,000 |
|---|---|---|---|
| C(previous), best attention layer | 0.056 to 0.140 | 0.158 to 0.244 | 0.827 to 0.905 |
| C(next token, second copy), best attention layer | 0.013 to 0.015 | 0.013 to 0.016 | 0.966 to 0.981 |
| Induction gap (nats) | −0.031 to 0.039 | −0.013 to 0.058 | 9.76 to 10.63 |
| Block carrying C(previous) | block 2 in 6 of 10 | block 2 in 9 of 10 (seed 1: block 1) | block 2 in 9 of 10 (seed 5: block 3) |

## Reading

- At step 512 every seed has the first half of the induction mechanism in its geometry, none has the second half,
  and none can copy yet. By step 1,000 all have both.
- The mechanism lands in the same block in 9 of 10 seeds, although attention geometry as a whole differs strongly
  between seeds.
- It needed a hypothesis (the previous-token label). The generic measures did not show it.
- The step lead (about 240 steps) is measured in seed 0 only.
