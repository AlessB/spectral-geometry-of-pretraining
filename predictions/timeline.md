# Timeline and components: registered predictions (21 Nov 2026, before the data)

- Rows C1-C4 (components), T1-T5 (timing), M1-M6 (Jacobian modes).
- A_t = agreement of two diffusion operators at diffusion time t, corrected for chance.
- The last column is my prediction and my probability.
- Scored by `code/pg_v7_score.py`; step grid and depth formula fixed in `predictions/timeline_addendum.md`.

"Final" = step 143k. Seed agreement = mean A_t over pairs of main seeds. Layers of writes are 1..L.
| id | question | test | threshold | prediction |
|---|---|---|---|---|
| C1 | Are writes less reproducible than the stream? (Bali et al. 2026) | final, A_8: stream after block l minus attention write of block l | > 0 in ≥ 75% of layers, in each of 70M, 160M, 410M | PASS (65%) |
| C2 | Is the least reproducible attention at mid depth? (Bali et al.) | final: layer of the lowest A_8 of the attention write, as a fraction of depth | in [0.4, 0.8] for 160M and 410M | PASS (50%) |
| C3 | Is coarse structure more shared than fine structure? | final, stream: A_32 − A_2 | > 0 in ≥ 80% of (size, layer) pairs of 70M, 160M, 410M | PASS (70%) |
| C4 | Do MLPs add new geometry, attention restate it? | final, novelty at t = 8: MLP write minus attention write, seed mean | > 0 in ≥ 60% of layers of each size | PASS (45%) |
| T1 | Is the timing of geometry reproducible? | movie: event step of the stream's velocity (t = 8) per layer, spread over the 3 seeds | ≤ 0.3 decades in ≥ 70% of layers, each size | PASS (60%) |
| T2 | Does geometry move when the loss does not? | 410M, layers 17-23, steps > 33k: the largest stream velocity (t = 8) | lies in (83k, 113k] for ≥ 4 of 7 layers in ≥ 2 of 3 seeds, while the loss changes by < 0.05 over those steps | PASS (50%) |
| T3 | Is the induction ability tied to an attention event? | movie: half-change step of the induction score against the nearest event step of any attention write's velocity (t = 8) | within 0.3 decades in ≥ 6 of 9 runs | PASS (45%) |
| T4 | Frequent tokens first (sanity) | half-change step of loss_frequent against loss_rare | earlier in 9 of 9 runs | PASS (85%) |
| T5 | Does geometry lag the loss? | median over layers of (stream velocity event step − loss event step), in decades | > 0 in ≥ 7 of 9 runs | PASS (60%) |
| M1a | Few modes in attention? | final: captured, attention write | ≥ 0.20 in ≥ half of the layers, each size | PASS (45%) |
| M1b | Few modes in MLPs? | final: captured, MLP write | ≥ 0.20 in ≥ half of the layers, each size | FAIL predicted (PASS 30%) |
| M2 | Are carriers shared between seeds? | final, block carriers as token functions (input side), seed agreement | ≥ 0.5 in ≥ half of the layers of 70M and 160M | PASS (40%) |
| M3 | Is it the same machine? | final: correlation of two seeds' coupling graphs, mean over pairs | ≥ 0.5 in each size | PASS (45%) |
| M4 | Do supermodes form? | span of the whole-depth supermodes, final against step 0, seed mean | larger at final and ≥ L/3 in 160M and 410M | PASS (40%) |
| M5 | Does the number of modes grow in steps? | movie: n_modes of block Jacobians over training | read only (no threshold) | — |
| M6 | Crossings or avoided crossings? | movie: counts per decade, by component and step | read only | — |
