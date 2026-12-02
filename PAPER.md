# Spectral geometry of pre-training: the seed lottery is drawn at initialisation

Short draft. Bullets only. Full account in `REPORT.md`.

## Abstract

- I follow the geometry of Pythia language models through pre-training with spectral graph theory on a fixed set of probe tokens.
- Seeds share one early trunk, then part ways block by block.
- What separates two seeds is the initial weights. The data order adds almost nothing.
- The memory of the start is inside the network (four instruments agree), not in which tokens the model gets right.

## 1. Method

- 2,048 probe tokens are the nodes of a graph, one graph per component (stream, attention write, MLP write, logits) and checkpoint.
- Operator: T = D^-1/2 K D^-1/2, K a Gaussian kernel. Random walk: W = K D^-1.
- A_8: agreement of two operators at diffusion time 8, corrected for chance. 1 = same geometry.
- Data: released Pythia and PolyPythias checkpoints (70M, 160M, 410M; 10 seeds; 154 steps), plus one re-run of the first 2,000 steps.
- Every test was registered with its threshold before the data was read: 81 rows, 56 passed.

## 2. Results

### 2.1 One trunk, then one arm per seed

![Ten seeds through training](figures/fig1_trajectories_3d.png)

- Each dot is one checkpoint (10 seeds x 154 steps). Close dots have nearly the same geometry of the final stream.
- Grey: steps below 512, one shared trunk. One colour per seed after that; the numbered dot is step 143,000.
- (a, b) 2-D PHATE map with training step added as the vertical axis (log scale). (c) 3-D PHATE map, no step axis.
- PHATE axes have no units. The maps keep 62% (2-D) and 71% (3-D) of each point's 10 nearest neighbours.
- Made by `code/pg_phate_map.py` and `code/make_figures.py`.

- All ten seeds of 70M follow one path to about step 256, then fan out.

![Agreement between seeds](figures/fig2_seed_agreement.png)

- The final stream stays shared (0.94-0.97). The writes do not (about 0.5).

![Where seeds part ways](figures/fig3_branching_by_block.png)

- Middle blocks part first, attention before MLP.

### 2.2 The start is remembered, the data order is not

![Initial weights against data order](figures/fig4_init_vs_order.png)

- Shared initial weights: up to 0.42 extra agreement, 0.17 at the end.
- Shared data order: never above 0.08.

### 2.3 Early training is chaotic, within bounds

![Spawning copies](figures/fig5_spawning.png)

- A copy that differs only by GPU rounding drifts about two-thirds as far as a copy with a new data order.
- Both stay about a quarter of the way to another seed.

### 2.4 Weight space says the same

![Loss between runs](figures/fig6_valley_3d.png)

![Loss barrier](figures/fig7_barrier.png)

- Different starts: a barrier of about 6 nats from step 2,000.
- Same start: 0.06 at step 2,000, rising steadily to 5.1. No single commit point.
- Same data order alone: no benefit.

### 2.5 Other graph read-outs, and a late split

- The spectral gap (Cheeger) and persistent homology also see the shared start (ratios 0.52 and 0.66; placebos 0.98 and 1.29).
- Per-token losses do not (correlation with seed 0: 0.965 against 0.963).

![Logit spectral gap](figures/fig8_logit_gap.png)

- Late in training the logit token graph nearly splits in two, in all seven 160M runs. Not predicted, not yet explained.

## 3. Discussion

- The seed lottery is drawn at initialisation. After that, runs drift by amplified noise.
- Internal organisation depends on the start; behaviour on the probe does not.
- Open: which tokens the late logit split separates; the same tests at other sizes and with more initialisations.

## 4. Limits

- One main measure (A_8), not yet compared with CKA.
- Same-start runs come from one initialisation, three runs per group.
- Barriers without neuron relabelling.
- Figure 1 is a 2-D PHATE map lifted by training step; it keeps about half of each point's nearest neighbours.

## References

- Biderman et al. 2023, Pythia. van der Wal et al. 2025, PolyPythias.
- Coifman and Lafon 2006, diffusion maps. Moon et al. 2019, PHATE.
- Frankle, Dziugaite, Roy and Carbin 2020, linear mode connectivity.
- Summers and Dinneen 2021; Altıntaş, Kwok, Raffel and Rolnick 2025: sensitivity of training to small perturbations.
- Entezari et al. 2022; Ainsworth, Hayase and Srinivasa 2023: barriers and neuron relabelling.
- Gao, Wolf and Hirn 2019, geometric scattering. Coifman and Maggioni 2006, diffusion wavelets.
- Tralie, Saul and Bar-On 2018, ripser.
- Full list in `REPORT.md`.
