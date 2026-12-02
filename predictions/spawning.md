---
title: v9 item 3 predictions — when does a pre-training run commit?
date: 2026-11-27
status: registered before any spawning data exists; amended 27 Nov 2026 (later the same day, still before any data) — see the amendment at the end, which replaces S0, S3 and the reshuffle window
code: code/pg_spawn.py (training), code/pg_spawn_score.py (scorer; thresholds copied from this file)
---

# Item 3: spawning copies of a Pythia-70M replica (predictions, registered 27 Nov 2026)

## The question

If you copy a run at step k and continue the copy with the same data in a new order, does the copy end up where the original went, or does it become a run of its own? The **commit step** is the earliest k after which the copy stays close to the original. Items 1 and 2 showed:
- the memory of the start lives mostly in the attention writes;
- attention writes split between seeds from step 128 (block 2) to 2,000 (block 5).

So this test reads the attention writes.

## Design

- **Parent:** my replica of Pythia-70M seed 0, steps 0 to 2,000, in the original data order. Same trainer as step B (cosine 1.00 with the released run at step 64), with Pythia's full learning-rate schedule. Its full training state (weights, Adam moments, loss scaler) is saved at steps 0, 64, 256, 512 and 1,000.
- **Children:** one per spawn step k ∈ {0, 64, 256, 512, 1,000}. Each continues to step 2,000 with the same rows, in a new random order within the window [k, 2,000).
- **Control:** a copy at step 64 that keeps the parent's own data order. It differs from the parent only through GPU non-determinism (the noise floor).
- **Measurements:**
  - parts (2,048 probe tokens) and the permutation probe;
  - every 32 steps to 1,024, every 64 steps to 2,000;
  - also at k + 8, k + 16, k + 32 and k + 1,000.

## Symbols

- d_k(s) = 1 − A_8(child k at step s, parent at step s). Example: d = 0 means the same geometry; d = 0.46 is the mean distance between two independent released seeds' attention writes at step 2,000 (seed scale).
- **Attention d:** the mean of d over the six attention writes.
- **Equal horizon:** each child is read at s = k + 1,000. Later copies have had less time to drift, so comparing them at the same step 2,000 would favour them.
- N_k(2,000) = d_k(2,000) / seed scale at 2,000. That is the fraction of a seed's distance the copy has travelled.
- **Precision:** a checkpoint compared with itself gives d within ±0.001 (float16 modes; self-test), so distances below 0.002 count as zero.
- **Commit step k\*:** the first spawn step whose child, at equal horizon, has an attention d at most 2 × the control's attention d at equal horizon (step 1,064).

## Rows

| id | test | threshold | my probability |
|---|---|---|---|
| S0 | instrument: the control's attention d at step 1,064 is at most 0.3 × the k = 0 child's attention d at step 1,000 | share ≤ 0.3 | 70% |
| S1 | later copies stay closer at equal horizon: rank correlation of k and attention d_k(k + 1,000) over the five children | ≤ −0.9 | 70% |
| S2 | the copy made at step 0 ends N_0(2,000) between 0.2 and 0.7 of a seed's distance (160M analogue: 0.39) | 0.2 ≤ N ≤ 0.7 | 55% |
| S3 | the run has not committed by step 256: k\* ≥ 512 | k\* ≥ 512 | 60% |
| S4 | the previous-token block commits first: for the copy made at step 512, attention-2 d at step 1,512 < the mean d of attention blocks 3–5 | true | 50% |

## How to read the outcomes

- **S0 fails:** GPU noise alone splits runs about as much as a new data order. That would be a result in its own right: chaos sensitive to rounding. It also limits what S1–S4 can say, because there would be no floor to measure against.
- **S1 passes, S3 passes:** runs stay open until the circuits form (previous-token head at about 328, copying at 540–720), then commit. **S3 fails:** they commit early, before the circuits.
- **S4 passes:** commitment goes block by block, in the order the circuit is built.

## Exploratory (not scored)

- d_k(s) curves after each spawn: do copies drift away steadily, or move away and come back?
- Induction onset (the gap rule) in each child against the parent.
- Distances for every component, the stream and logits included.
- A PHATE map of parent and children together (with the faithfulness check).

## Cost

- Steps: parent 2,000; children 2,000 + 1,936 + 1,744 + 1,488 + 1,000; control 1,936. That is 12,104 updates at about 19.8 s on an RTX PRO 4000 (step B log), plus about 2.5 h of measurements: about 69 GPU-hours, **about $40** at $0.58/h.
- Wall time with 7 pods in parallel: about 12 h. A child waits for the parent's state, so all pods can start together.
- Disk: each pod downloads 8.4 GB of training rows to its own disk. States (4 × 0.85 GB) and measurements (about 2.5 GB) go on the volume, which has about 21 GB free.

---

# Amendment (27 Nov 2026, before any spawning data; nothing had run)

A review of the design found three flaws. The original text above is kept as written; where the two disagree, this amendment holds. The scorer (`pg_spawn_score.py`) and the trainer (`pg_spawn.py`) follow the amendment.

## A1. The reshuffle window (changes the design, not a threshold)

- **Flaw.** A copy made at step k reshuffled all rows of [k, 2,000) but was read at k + 1,000. By then it had seen only part of the rows the parent had seen: 50% for k = 0, 52% for 64, 57% for 256, 67% for 512, 100% for 1,000. So "later copies stay closer" (S1) could pass only because later copies shared more data with the parent.
- **Fix.** Rows are reshuffled inside blocks of 1,000 steps counted from k: [k, k + 1,000), then [k + 1,000, 2,000). At k + 1,000 (and at 2,000) every copy has seen exactly the parent's rows, in another order.
- Small example with k = 0, 2 rows per step, and blocks of 2 steps instead of 1,000: the parent's steps use rows {a, b}, {c, d}, {e, f}, {g, h}. A copy might use {a, c}, {b, d}, then {e, h}, {f, g}. After 2 steps both have seen {a, b, c, d}; after 4 steps both have seen all eight.

## A2. S0 (instrument) compares matched runs

- **Flaw.** S0 compared the control (made at 64, read at 1,064) with the copy made at 0 (read at 1,000).
- **Fix.** S0 compares the control with the reshuffled copy made at the same step 64, read at the same step 1,064. Threshold unchanged: share ≤ 0.3. My probability: 70% (unchanged).

## A3. S3 (commit step) no longer depends on how quiet the GPU is

- **Flaw.** Commit was "within 2 × the control's distance". If GPU rounding barely moves a run (control ≈ 0.001), no copy can ever be that close, and S3 passes without telling us anything.
- **Fix.**
  - Noise floor = the larger of the control's attention d (at 1,064) and 0.002 (the precision).
  - k\* = the first spawn step k > 0 whose copy, at equal horizon, has attention d at most **half** of the step-0 copy's attention d at step 1,000.
  - S3 is scorable only if the step-0 copy's attention d is at least 4 × the noise floor; otherwise it is reported as NOT SCORABLE (neither pass nor fail).
  - Prediction unchanged: k\* ≥ 512. My probability: 55% (was 60%; the new rule is stricter about what counts as open).

## A4. Optional runs (decided at launch, with the live price)

| run | what | cost at $0.58/h | row |
|---|---|---|---|
| `control1000` | copy made at 1,000 with the parent's order, to 2,000 | about $3.5 | **S0b:** its attention d at 2,000 is at most 0.3 × that of the reshuffled copy made at 1,000. My probability: 60%. Scored only if the run is made. |
| `0b`, `512b` | a second, independent reshuffle of the copies made at 0 and 512 | about $7 and $5 | not scored: reports how far apart two reshuffles of the same copy end. A difference between two spawn steps counts only if it is larger than that. |

S1, S2 and S4 keep their thresholds and use the registered reshuffle (repeat 0).

## A5. Exploratory addition: the straight-line loss check

After the runs, `pg_spawn_lmc.py` measures the loss on the straight line between the parent's and each copy's final weights (Frankle et al. 2020, linear mode connectivity). Barrier = the largest amount by which the loss on the line exceeds the straight line between the two end losses; 0 means one valley. Not scored.

## Cost after the amendment

- Core 7 runs: about $47 (unchanged).
- With all three optional runs: about $62.
