# v8 step B: dense re-run of Pythia-70M seed 0, steps 0-1,200 (results)

26 November 2026. Predictions: `predictions/dense-early-rerun.md` (written before the run).
Files: `data/results_v8b/pg_v8b_results.tgz`. 154 measurements, every 8 steps. Cost about $4.20 plus scoring.

Symbols. Induction gap: loss on the first copy of a repeated sequence minus loss on the second copy (0 = no
copying). C(label): share of a label's class structure captured by the top 140 diffusion modes of a component,
chance-corrected (0 = chance, 1 = full). Onset: first step after 256 above baseline mean + max(6 SD, 0.01) for three
measurements in a row.

## Scorecard: 5 of 6

| id | result | verdict |
|---|---|---|
| V1 | weight change at step 64 has cosine 1.00 with released seed 0 (two different seeds: 0.046); 0.99 at step 1,000 | PASS |
| V2 | probe loss within 0.041 of released seed 0 at all 12 shared steps | PASS |
| B0-a | C(current token) on the embedding = 1.000 at every measurement | PASS |
| B0-b | no component shows a next-token onset on the first copy (0 of 19) | PASS |
| B1 | next-token geometry onset 600 (attention of block 3), loss-gap onset 568 | FAIL |
| B2 | rare-token geometry half-way at step 64, rare-token loss half-way at 416 (one midpoint crossing) | PASS |

## What it means

1. **The run is a faithful replica of released seed 0**, with 14 times more checkpoints before step 1,000.
2. **Induction forms between steps 540 and 720.** The released checkpoints only bracket it (512 and 1,000). The
   gap is 0.02 at 536, 0.29 at 600, 4.4 at 720, and 11.2 at 1,200.
3. **B1 is a clean negative.** The next-token signal appears first in the attention write of block 3 (final
   C = 0.98), then in the stream and MLPs of blocks 4 and 5. It rises at the same time as the loss gap, not
   before: at step 600 both are at about 2.5% of their final value. Earlier blocks never carry it.
4. **B2 passes by the rule but says little.** The rare-token geometry jumps between steps 48 and 64, which is the
   general collapse of era 1 seen in every component, not something specific to rare tokens. I do not count it as
   evidence of a lead.

## Exploratory: the precursor shows up well before the loss

Not registered; read it as a lead to test. The same probe also measures C(previous token): does a component's
geometry group positions by the token one step back? That is what a "previous-token head" provides, the first half
of the known induction circuit.

| component | C(previous) at step 0 | 256 | 512 | 600 | 704 | 1,200 | onset |
|---|---|---|---|---|---|---|---|
| attention, block 1 | 0.02 | 0.02 | 0.06 | 0.09 | 0.12 | 0.23 | 312 |
| attention, block 2 | 0.02 | 0.07 | 0.19 | 0.37 | 0.84 | 0.89 | 328 |

(First copy of the probe.) The attention of block 2 starts grouping positions by their previous token at about step
330, about 240 steps before the loss shows any copying (568), and is at 0.19 when the loss gap is still zero (step
512). So the geometry shows the first half of the circuit forming well before the loss shows the ability. The loss
cannot show it, because a previous-token head alone does not help copying.

Caveats: one run; the previous-token label can help ordinary prediction too, so this is not hidden from every loss,
only from the induction loss.

## Proposed next test (cheap, released checkpoints only)

Register before reading: in the released seeds 1 to 9 of 70M, at step 512 the attention of block 2 has
C(previous) ≥ 0.10 while the induction gap is below 0.1, in at least 7 of 9 seeds. Needs steps 256, 512 and 1,000
of 9 seeds (27 checkpoints), about 15 minutes of pod time.
