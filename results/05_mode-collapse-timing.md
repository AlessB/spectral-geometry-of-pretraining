---
title: Step D results — what times the late mode collapse in Pythia-70M?
date: 2026-11-27
predictions: predictions/mode-collapse-timing.md (registered before the run)
data: data/results_v8d/pg_v8d_results.tgz (357 Jacobian files, modes_table.csv, modes_seeds.csv, scorecard_D.csv)
cost: about 2.1 h on an RTX PRO 4000 (about $1.2)
---

# Step D results: the late mode collapse keeps its own time

## In one line

In every seed, the whole-depth transfer of 70M collapses onto a few modes late in training. **Neither clock I tested sets when:** not the decoupling of the stream from the logits, and not the learning-rate schedule. The onset is specific to each seed: between steps 64,000 and 106,000.

## Scorecard (verified against scorecard_D.csv and modes_seeds.csv)

| id | test | value | threshold | verdict |
|---|---|---|---|---|
| Q0 | quality gate | 7 complete, 7 quiet of 7 | ≥ 6 of 7 each | PASS |
| D1 | decoupling clock: rank correlation of decoupling step and onset | 0.29 | ≥ 0.71 | **FAIL** |
| D2 | onset later than decoupling | 6 of 7 | ≥ 6 of 7 | PASS (uninformative, see below) |
| D3 | lag between 10,000 and 45,000 steps | 5 of 7 | ≥ 5 of 7 | PASS |
| D4 | schedule clock: SD of onsets below SD of lags | 14,176 vs 15,100 | SD onset < SD lag | PASS (by 6%, not meaningful) |

| seed | decoupling (O_8 < 0.7) | collapse onset | lag | baseline mode count |
|---|---|---|---|---|
| 3 | 78,000 | 78,000 | 0 | 19.4 |
| 4 | 44,000 | 64,000 | 20,000 | 18.1 |
| 5 | 61,000 | 94,000 | 33,000 | 14.7 |
| 6 | 64,000 | 106,000 | 42,000 | 17.9 |
| 7 | 62,000 | 70,000 | 8,000 | 18.0 |
| 8 | 49,000 | 84,000 | 35,000 | 14.0 |
| 9 | 59,000 | 82,000 | 23,000 | 16.8 |

## What it means

- **The decoupling clock fails.** The rank correlation is 0.29. Pairing onsets with decoupling steps at random (all 5,040 pairings) gives 0.29 or more in 28% of cases, so this is noise.
- **The order test (D2) passes but says nothing.** Decoupling happens at 44k–78k and collapse at 64k–106k, so collapse comes later in almost any pairing: random pairings pass D2 in 95% of cases. I flagged this in the prediction file ("D2 PASS alone ... is not evidence of a link").
- **The schedule clock passes only on paper.** The spread of onsets (SD 14,176 steps) is 6% below the spread of lags (SD 15,100). A seed bootstrap of the difference gives a 90% interval of −7,242 to +5,908 steps. If the schedule set the onset, the onsets would cluster. They don't: they span 42,000 steps. At onset, the learning rate is anywhere from 6.3 × 10⁻⁴ (step 64,000) to 2.4 × 10⁻⁴ (step 106,000) (Pythia's cosine schedule, my calculation).
- **My prior was wrong, and the reason is worth keeping.** Seeds 0–2 had onsets of 82k–92k, which looked like a schedule clock. Seven more seeds spread it to 64k–106k. Three seeds were not enough, again.
- **All 10 seeds:** decoupling never comes after the collapse (lags 0 to 42,000 steps). Rank correlation 0.19.
- **Robust to the threshold** (exploratory). With the onset defined at 0.75, 0.85 or 0.9 of the baseline instead of 0.8, D1 stays 0.23–0.36 and the onset spread stays 14k–17k steps.

## What the collapse is (exploratory, from the 24 measured gains)

- **One direction takes over the whole depth.** From 30k–40k to 120k–130k:
  - the top gain s₁ roughly doubles (14.5–19.5 → 18.5–39.8);
  - the rest of the gains shrink by 10–20% (root sum of squares 36.6–45.2 → 29.2–35.2);
  - the share of s₁² in the total rises from 0.12–0.20 to 0.29–0.57.
- So the mode count falls because one mode grows, not because all of them shrink.
- **Seed 6 is the slowest:** onset at 106k, and still 9.1 modes at the end (others 3.0–5.2).
- **Within a seed, s₁'s share rises as O_8 falls** (median within-seed rank correlation −0.75). Both trend with time, so this is not evidence of a link.

## Physics reading

The decoupling and the collapse look like two separate slow relaxations late in training, not one cascade. Each seed reaches the same end state (one dominant whole-depth direction) at its own time. That fits the earlier finding that seeds drift into their own "tubes" late in training. The trigger is probably something in each seed's own path, not the global schedule or the output layer.

## What changes in the paper

- Section 5.6: the "late fall overlaps the decoupling" remark becomes a tested negative. The collapse is universal in shape, seed-specific in time, and timed by neither clock.
- Appendix A: 5 new rows (1 instrument check). Totals become 50 rows, 36 passed. D2 and D4 are marked as passes that carry no evidence.
