# Seeds across training; initial weights against data order: registered predictions (27 Nov 2026, before the data)

## Symbols

- **A_8(a, b)**: chance-corrected agreement of the diffusion operators of two checkpoints a and b on the 2,048 probe tokens, at diffusion time 8 (`code/pg_parts.py`, `agreement`). 1 = same geometry, 0 = chance. It needs no rotation between seeds.
- **Distance**: d = 1 − A_8.
- **Between-seed agreement at step s**: A_8 between seed i and seed j, both at step s.
- **Branch step of a component**: the first step after 64 at which the mean between-seed agreement falls below 0.5.

## 70M, 10 seeds, all 154 released steps

| id | test | threshold |
|---|---|---|
| X1 | trunk peak: over steps ≥ 64, the step where between-seed A_8 of the final stream is largest lies in [256, 2000] | ≥ 16 of the 21 pairs among seeds 3–9 |
| X2 | late drift: between-seed A_8 of the final stream is lower at 143k than at 2k | ≥ 18 of 21 pairs |
| X3a | attention writes branch before the stream: branch step of the mean attention write < branch step of the mean stream (layers 1–6), on the mean curve over the 21 pairs | true |
| X3b | MLP writes branch before the stream | true |
| X4 | tubes, not one trunk (late): for each new seed, mean over 30k–80k of A_8(seed at t, same seed at t + 10k) > mean over its 6 partners of A_8(seed at t, partner at t), final stream | ≥ 6 of 7 seeds |
| X5 | instrument: diffusion pseudotime on the joint graph rises from era to era in each seed (median over steps 0–32 < 64–256 < 512–8k < after 8k) | ≥ 9 of 10 seeds |

- X5 was changed before any data from a rank correlation to this era test.

## 160M, initial weights against data order

- D(s) = A_8(data-seed, seed 0): same init, new order;
- W(s) = A_8(weight-seed, seed 0): new init, same order;
- B(s) = A_8(seed 1 or 2, seed 0): both new.

Init memory = D − B. Order memory = W − B.


| id | test | threshold |
|---|---|---|
| R1 | init memory early: D > max over B at step 256, final stream | 3 of 3 data seeds |
| R2 | init memory fades: the mean (D − B) of the stream (layers 1–12) at step 8,000 is at most half its value at step 256 | true |
| R3 | order memory is small: mean (W − B) of the stream at the last step ≤ 0.05 | true |
| R4 | init memory still present at the end: mean (D − B) of the stream at the last step > 0.02 | true |

- Scored by `code/pg_xseed.py`.
