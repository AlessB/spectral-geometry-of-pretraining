# Part 1: what the atlas shows (reading of 17 Nov 2026)

Source tables: `data/results/atlas_results/` (595 checkpoints; 70M/160M/410M x 10 seeds x 17 steps, plus 160M decoupled runs).
All numbers below are from `bands_center_unit_bw1.csv`, `layers_center_unit_bw1.csv`, `free_center_unit_bw1.csv`,
`targets/targets_info.json` and `logs/collect.log`. "Band 1-9" = fixed band (diffusion modes 1..8), token view unless stated.
R = mean chance-corrected band overlap over main-seed pairs. Status: exploratory reading, not yet re-derived per seed.

## Findings

1. **Seeds agree most early, then drift apart (H2 as written is wrong).**
   R(1-9), penultimate layer: step 0 ~0.8 (input geometry, I ~0.9) -> step 256 ~0.9 (now learned: I ~0.2, R_learned ~0.9)
   -> slow decline. Final: 70M 0.56, 160M 0.62, 410M 0.43. No band gains agreement in the 1e4-1e5 "critical phase".
   Holds under z-scored activations.

2. **Late, layer-localised restructuring in 410M.** Between steps 83k and 113k at layer 23: top eigenvalue 0.13 -> 0.27,
   all-token RankMe 211 -> 76, R(1-9) 0.74 -> 0.46, cross-seed CKA 0.81 -> 0.65. At the final step layers 17-23 have
   R 0.38-0.62; layers <= 16 keep 0.70-0.87; the last layer (24) keeps 0.88. Probe loss keeps improving (2.35 -> 2.31).
   Milder in 160M (0.69 -> 0.62) and 70M (0.68 -> 0.57). Mechanism unknown; 30k-step gap unresolved.
   Depth profile at the end: reproducible at the input end and at the output end, least reproducible just before the output.

3. **Effective rank is not seed-universal in mid layers.** 410M layers 5-16: RankMe spread across seeds exceeds its mean
   from step ~6k on (e.g. layer 12, final: mean 210, sd 268), while R(1-9) there stays ~0.75. Only mean and sd were
   stored, so "bimodal" is an inference. Bears on Li et al. 2025 (one run per model).

4. **Replica experiment (160M).** Same init, new data order: R_data = 1.00 at step 0, then decays: layer 11 band 1-9
   0.97 (256), 0.84 (8k), 0.70 (final). New init, same data order: 0.62 (final); both new: 0.60.
   Fine band 33-41: R_data 1.00 -> 0.28 by step 1000, within ~0.06 of R_both afterwards.
   Reading: either source of randomness alone produces most of the divergence; memory of the initial weights
   is lost first in fine bands. n = 3 data seeds, 2 weight seeds.

5. **Mean-pooled geometry (Steindl's object) is mostly free.** 410M layer 23, mean view: R 0.79 / I 0.59 / F 0.71 in the
   top band; F 0.58-0.68 in the next three. Their PHATE target puts 82% of its energy in the top three bands and is
   less teacher-like (CKA 0.61) than a trained 70M already is (0.87). Structural account of their null, before any training.
   (H6d as written, "PHATE >= 0.9 in the top band", failed: 0.54 mean view, 0.76 token view.)

6. **Where 410M has shared structure that 70M lacks: mid depth, not the penultimate layer.** Top band (where R and F
   are defined the same way): R - F = 0.1-0.17 at layers 1-10, 0.25-0.34 at layers 12-16 (e.g. layer 14: R 0.66, F 0.32),
   0.14-0.17 at layers 17-23 (layer 23: R 0.36, F 0.20), 0.23 at layer 24.
   The G1 "surplus band" 1-5 at layer 23 passed narrowly (R_learned 0.35 vs bar 0.3) and is a product of finding 2.

## Instrument caveats
- R is band-to-same-band; I, O, F are band-into-top-modes. They are comparable only for the top band. "F > R" elsewhere is definitional.
- F: seed 0 vs 70M seeds only, final step only, layers matched by relative depth.
- R_outlier, R_data, R_weight are seed 0 vs a few runs; R is all pairs.
- The spectrum is nearly flat beyond mode ~5 (eigenvalues 0.03 -> 0.01), so band edges past ~20 are weakly determined; use S_self.
- Per-seed values (RankMe, top eigenvalue) were not stored.

## Prior work to read before claiming novelty (found 17 Nov, snippets only)
- Godey et al. 2024 and "Tending Towards Stability" (arXiv 2410.11451): late-training degradation of small Pythia models.
- "Features have life history" (arXiv 2605.18789): late effective-rank collapse in Pythia-160M layer 11, single runs.
- "All Routes Lead to Collapse" (arXiv 2606.22325): two 12-layer Pythia seeds; weight and data-order seeds.
- Li et al. 2025 (NeurIPS): the three-phase RankMe account.

## Consequences for Part 2
- The plan distils from the 410M final checkpoint at the penultimate layer: the least reproducible place in the atlas.
- A student pulled toward band 1-5 at layer 23 acquires structure that another equally good 410M seed shares only ~40% of.
- Candidates to decide before spending: teacher layer 14-16 for the Gram/band arms; a pre-restructuring checkpoint (83k);
  free-band control taken from an early layer (layer 8 top band: R 0.79, F 0.67).

## Open measurements (training-free, about 1-2 h on a 4090)
- Per-seed RankMe and top eigenvalue (is the teacher, seed 0, typical?).
- 410M steps 83k-113k at 5k spacing (Pythia has 1k checkpoints).
- F at earlier steps, and R in the cumulative definition, so surplus is like-for-like in every band.

## Addendum (18 Nov): depth zones across sizes (existing tables, top band 1-9, token view)
- Input reach (first layer where input share I < 0.5), final step: 70M layer 2 of 6, 160M layer 3 of 12, 410M layer 5 of 24.
  I < 0.25: layers 3, 6, 9. Neither a fixed number of layers nor a fixed fraction of depth; grows roughly like sqrt(depth). Three sizes only.
- Output reach at step 8k (O > 0.5): top 2, 4, 9 layers (about a third of depth). At the final step O > 0.5 only in the last layer, for all sizes.
- Late low-agreement zone (final step): 70M layer 4 (R 0.38); 160M layers 7-10 (0.35-0.45); 410M layers 17-23 (0.38-0.62).
- Interior with I < 0.25, R >= 0.7 at the final step: 410M layers 9-16; 160M none clear (layer 6: R 0.68); 70M none.
- Top-band surplus over 70M (R - F): 410M 0.21-0.34 at layers 11-16; 160M <= 0.19 everywhere except layer 11 (0.29).
- my hypothesis (18 Nov): a minimum size is needed before an interior zone, free of both boundary conditions, can exist.
  Consistent with the three sizes above; not yet tested. Discriminating test: Pythia-1B (16 layers, width 2048) against
  410M (24 layers, width 1024) and 1.4B (24 layers, width 2048); and 14M/31M/70M (all 6 layers) for width alone.

## Addendum 2 (17-18 Nov): my hypothesis, corrected reading
I meant "segmentation" in the graph sense: a connectivity (percolation-type) threshold, as an account of why models above
a certain size gain abilities sharply. Proposed link to the atlas: abilities that combine several skills need an interior
depth zone free of both boundary conditions; only models past a minimum size have one. Untested.
Reading list (snippets read only so far):
- Lubana, Kawaguchi, Dick, Tanaka, "A Percolation Model of Emergence" (ICLR 2025, arXiv 2408.12578): percolation on a bipartite graph; data scaling, formal language.
- Arora & Goyal, "A Theory for Emergence of Complex Skills in Language Models" (arXiv 2307.15936): random skill-text bipartite graph.
- "An Information Theory of Compute-Optimal Size Scaling, Emergence, and Plateaus" (arXiv 2410.01243): same graph framework, plateaus.
- Michaud, Liu, Girit, Tegmark, "The Quantization Model of Neural Scaling" (NeurIPS 2023, arXiv 2303.13506).
- Schaeffer, Miranda, Koyejo, "Are Emergent Abilities of LLMs a Mirage?" (NeurIPS 2023, arXiv 2304.15004): the counter-case (metric choice).
- Levine et al., "Limits to Depth Efficiencies of Self-Attention" (NeurIPS 2020, arXiv 2006.12467): depth threshold log3(width).
  By that formula: width 512 -> 5.7 layers, 768 -> 6.0, 1024 -> 6.3, 2048 -> 6.9 (Pythia-70M has 6 layers at width 512).
Tests: (a) connectivity order parameter on a kNN graph of the token activations, by size and step; (b) depth-vs-width with
Pythia-1B (16 layers) against 410M and 1.4B (24 layers); (c) published per-size task scores for the Pythia family against interior width.
