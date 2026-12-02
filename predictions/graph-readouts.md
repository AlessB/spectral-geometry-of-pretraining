---
title: v9 item 5 predictions — three graph read-outs (Cheeger gap, loss wavelets, persistent homology) and a behaviour check
date: 2026-11-30
status: registered before the modes of these checkpoints were computed; no number of this item exists yet
code: code/pg_geom.py (thresholds are constants at the top), code/pg_geom_selftest.py (planted answers; passes)
data: the 67 checkpoints already downloaded for item 4 (160M: 7 runs at steps 0 and 2,000 to 143,000; 70M: 4 seeds at 2,000)
---

# Item 5: registered rows

## Why

Every result so far rests on one instrument, the agreement A_8 between diffusion operators. Item 5 asks the same questions with three standard tools of spectral graph theory and topology, on the same token graphs, and adds one check on behaviour.

## Setting and symbols

- **Token graph.** For one component (a stream layer, an attention write, an MLP write, the logits) of one checkpoint: the 2,048 probe tokens are the nodes; edge weights K are a Gaussian of the distance between the tokens' vectors.
- **T = D^-1/2 K D^-1/2**, with D the diagonal matrix of node degrees. Eigenvalues 1 = λ_0 ≥ λ_1 ≥ …, eigenvectors u_k (columns). The random-walk matrix of the course, W = K D^-1, has the same eigenvalues.
- **Spectral gap ν_2 = 1 − λ_1.** Cheeger's inequality: ν_2/2 ≤ φ ≤ √(2ν_2), where φ is the conductance of the best cut. Example: 6 tokens in two tight groups of 3 give ν_2 near 0.
- **Loss signal f:** the next-token loss at each probe token, as a column vector, with its constant part removed.
- **Smoothness = fᵀTf / fᵀf** = 1 − the Rayleigh quotient of f on the normalised Laplacian I − T. Near 1: tokens joined by strong edges have similar loss. Near 0: no relation.
- **Wavelet energies E_j = |Ψ_j f|² / |f|²**, Ψ_j = T^(2^(j−1)) − T^(2^j), j = 1…5: how much of the loss pattern lives at each scale of the graph (first-order geometric scattering, Gao, Wolf and Hirn 2019).
- **Captured:** the share of |f|² on the 139 smoothest modes. **z:** captured against 20 shuffles of f over the tokens.
- **Persistent homology:** 400 fixed tokens, diffusion coordinates at t = 2, distances divided by their median, Vietoris–Rips. H0 bars = clusters, H1 bars = loops. Read-outs: total H0 length, total H1 length, longest H1 bar.
- **Memory ratio** for a read-out: (mean distance of the three same-start runs to seed 0) / (mean distance of the three new-start runs to seed 0), over the 12 attention writes at steps 4,000 and 8,000, each column scaled by its spread over runs. Below 1: the read-out sees the shared start.

## Rows

| id | Test | Threshold | My probability |
|---|---|---|---|
| T0 (instrument) | on the final stream of every trained checkpoint, the loss sits on the smooth modes far more than a shuffled loss | z > 5 in all 60 | 90% |
| W1 | the loss becomes a smoother signal with depth: rank correlation of stream layer and smoothness at step 143,000 | ≥ 0.8 in at least 6 of 7 runs (160M) | 60% |
| C1 | the spectral gap sees the memory of the start | memory ratio ≤ 0.8 | 40% |
| W2 | the loss-wavelet energies see it | memory ratio ≤ 0.8 | 45% |
| H1 | persistent homology sees it | memory ratio ≤ 0.8 | 35% |
| B1 | behaviour does **not** see it: correlation of per-token losses with seed 0 at step 143,000, same-start runs minus new-start runs | \|gap\| ≤ 0.02 | 50% |

## How to read them

- **C1, W2, H1 pass:** the "initial weights are remembered" result does not depend on A_8. **They fail:** these scalar read-outs are too coarse to see what A_8 sees (A_8 compares whole operators; these compress each graph to 1–6 numbers), which is itself worth knowing.
- **B1 passes:** the memory of the start is in the internals, not in which tokens the model gets right, which would explain why behaviour-level studies see no advantage for a shared start. **B1 fails with a positive gap:** behaviour remembers the start too.
- W1 is descriptive: where in depth does the model's own geometry start to organise tokens by how hard they are?

## Known limits, stated before the data

- The kernel uses the median distance as bandwidth, which keeps ν_2 fairly large even for well-separated groups (self-test: 0.53 for two tight groups against 0.93 for one blob).
- Topology at t = 2 on 400 tokens: loops whose two directions have unequal eigenvalues are flattened, so H1 is a coarse read-out.
- Second-order scattering is not computed.
- 160M, one initialisation for the same-start runs, three runs per group.

## Exploratory (not scored)

- All read-outs through training, by component and by run (curves).
- Whether the 63,000–103,000 jump of item 4 shows in any of them.
- Seed 1 against weight-seed 1 (corrected): are they the same initial weights?
