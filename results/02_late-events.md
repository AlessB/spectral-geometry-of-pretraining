# v8 step A: late events at 1,000-step resolution (results)

23 November 2026. Plan and thresholds: `predictions/late-events.md` (written before the data).
Data: 661 checkpoints, 0 failures. 70M seeds 3-9, steps 30,000-90,000; 410M seeds 3, 4, 7, 8 and controls 0, 1.
Pod: RTX PRO 4000 Blackwell (24 GB), about $0.58/h. Files: `data/results_v8/pg_v8_results.tgz`.

Symbols. O_8: agreement (1 = same geometry, 0 = chance) between the final stream and the logits at diffusion
time 8. PR: participation ratio, roughly how many directions the activations use. Velocity: 1 − A_8 between two
checkpoints 1,000 steps apart. Collapsed state: PR < 20 in at least 5 consecutive layers among layers 5-18.

## Scorecard: 5 of 6

| id | prediction | result | verdict |
|---|---|---|---|
| A1-a | 70M: O_8 first falls below 0.7 between 45k and 80k, ≥ 5 of 7 seeds | 6 of 7 (78k, 44k, 61k, 64k, 62k, 49k, 59k) | PASS |
| A1-b | 70M: largest loss jump within one checkpoint of a top-3 stream velocity, ≥ 4 of 7 | 7 of 7 | PASS |
| A2-a | 410M seed 4: collapsed state in the 20k steps before its loss jump | jump at 123k (+2.50); no state at any checkpoint | FAIL |
| A2-b | 410M seed 3: state starts ≥ 5k steps before its loss jump | state from 61k; jump at 76k (+1.37) | PASS |
| A2-c | 410M seeds 7, 8: no loss jump > 0.1 in or just after the state | seed 7: 53 of 76 checkpoints in state, largest increase +0.020; seed 8: 9 of 21, +0.021 | PASS |
| A2-d | controls never in the state | 0 of 31 and 0 of 31 | PASS |

## What it means

1. **The late 70M event is a property of 70M training, not of three seeds.** Ten of ten seeds (3 earlier, 7 new)
   lose the match between final stream and logits in the same window, while the loss stays within ±0.06.
2. **Geometry and small loss jumps move together, not one before the other.** A1-b passes 7 of 7, but the loss
   jump and the geometry jump fall in the same 1,000-step interval. That is co-occurrence, not a lead. The jumps
   are small (+0.04 to +0.07).
3. **The collapsed state is one token.** In every collapsed checkpoint the dominant direction is carried by token
   id 15 (621 of 693 cases at the same probe position, 216), with a median 98% share and a norm 32 times the
   median token. So the low PR is one outlier token with a massive activation, not a collapse of the
   representation. It does not predict crashes: one crashed run had it, the other did not, and two runs that never
   crashed sat in it for most of their checkpoints.
4. **A crash resets the late geometry.** In both crashed runs the outlier token disappears (max/median norm 24 →
   1.6 in seed 3) and O_8 jumps back to 0.95-0.97 (from 0.14 in seed 4), then starts falling again. After 15,000
   steps the loss has not recovered (seed 3: 2.58 at 90k; controls 2.27-2.29).
5. **No reliable early warning (exploratory).** Seed 3 shows four velocity spikes in the five checkpoints before
   its crash (robust z 7.6 to 12.8, loss flat). Seed 4 shows none (z ≤ 0.9). Spikes of the same size occur 16
   times in the 11 runs without a crash. So the geometry I measure does not warn of these crashes at 1,000-step
   resolution.

## Open
- Which character token id 15 is (I believe the full stop; to confirm with the tokenizer).
- Trajectory maps (A3) are computed (`late_res/traj*`) but not yet read.
