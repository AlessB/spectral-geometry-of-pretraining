# Spectral geometry of pre-training in Pythia: what moves, when, and how much of it is the seed

30 November 2026. Version 7: adds section 5f (graph read-outs, v9 item 5).
Version 6 added section 5e (the valley test, v9 item 4).
Version 5 added sections 5c (spawning copies, v9 item 3) and 5d (key point: initial weights against data order).
Version 4 added v9 (when runs commit: cross-seed map of 70M, initial weights vs data order in 160M).
Version 3 added step D (what times the late mode collapse).
Version 2 added the timing studies of 23 to 26 November (steps A, B, C).

## Summary

I measured the geometry of three Pythia models (70M, 160M, 410M parameters) at about 1,500 training checkpoints,
across up to ten random seeds, and compared it with the loss. This includes a re-run of the first 1,200 steps of
70M seed 0, measured every 8 steps.

1. **Training has three eras, and the loss only shows the first.** A collapse (steps 16 to 128), a re-expansion
   (steps 512 to about 4,000), then a slow late compression of the last layers that runs to the end of training.
2. **Geometry keeps moving after the loss stops.** By step 8,000 the loss has covered 96 to 99% of its total drop.
   The residual stream has covered only 68 to 82% of its total path, and what attention writes 56 to 61%.
3. **Seeds agree on the stream and disagree on the parts.** At the end of training, two seeds agree on the stream's
   geometry at 0.58 to 0.74 (1 = identical, 0 = chance) but on the attention and MLP outputs only at 0.25 to 0.49.
   Seeds agree most early (step 512) and drift apart afterwards.
4. **What the output reads is reproducible; the rest is not.** In the late layers of 410M, the part of the
   activations that the output is sensitive to agrees across seeds at 0.81. The remaining part, and a random part
   of the same size, both sit at 0.32.
5. **My predictions did badly.** 0 of 4 on how the components differ, 2 of 5 on timing. Two of the component
   failures are clean reversals, so they are findings, but exploratory ones. Three timing failures turned out to
   depend on how I defined an "event", so I count them as unresolved, not as negative results.
6. **Geometry can show a mechanism forming before the loss shows the ability, if you ask the right question.**
   At step 512, in all 10 seeds of 70M, one attention layer already groups token positions by their previous token,
   while the model cannot yet copy (induction loss gap near zero). The copying ability appears between steps 540
   and 720 (dense re-run). This passed a registered test in 9 of 9 new seeds. It needs a hypothesis: generic
   measures of geometric change found no early signal.
7. **The late events are real but do not warn.** In 70M the last block decouples from the output between steps
   44,000 and 78,000 in 10 of 10 seeds while the loss stays flat. In 410M, the "collapsed state" I saw before one
   crash is a single token with a huge activation; it does not predict crashes. The late collapse of the whole-depth
   modes (one direction takes over) happens in every seed, but at a seed-specific time (64,000 to 106,000): neither
   the decoupling nor the learning-rate schedule sets it (step D, registered).

## 1. What I measured

**Models and checkpoints.** Pythia from EleutherAI, with the PolyPythias seeds. 838 checkpoints in the main run:
483 of 70M, 120 of 160M, 191 of 410M, 44 of other sizes. Seeds 0 to 2 are followed through training (all 154
released checkpoints for 70M, 33 steps for 160M and 410M). Seeds 3 to 9 are measured at a few steps. One
checkpoint (410M, seed 6, step 88,000) has no weights on Hugging Face. The timing studies add 661 late checkpoints
at 1,000-step spacing (step A), a dense re-run of 70M seed 0 to step 1,200 (step B, 154 measurements) and 30 early
checkpoints of 70M seeds 0 to 9 (step C).

**Probe.** The same 2,048 tokens from the Pile validation set, for every model.

**Geometry.** For one component of the network, take its 2,048 activation vectors, centre them, scale each to unit
length, and build the diffusion operator P (a Gaussian-kernel graph on the tokens, normalised so that P describes
one step of a random walk). "Geometry" means P. Its powers P^t look at coarser structure as the diffusion time t
grows.

**Components.** The residual stream after each block (layer 0 is the embedding), what each attention sublayer
writes into the stream, what each MLP writes, and the output logits.

**Agreement A_t.** The normalised overlap of two operators P_a^t and P_b^t, with the trivial mode removed and the
chance level subtracted. 1 means the same geometry, 0 means unrelated. I use it between seeds (same step),
between consecutive checkpoints (same run), and between components (same model). Unless stated, t = 8.

**Spectrum.** PR, the participation ratio of the activation covariance: roughly how many directions the
activations use. DSE, the diffusion spectral entropy of Liao et al.

**Loss side.** Loss on the probe; the same loss split by how frequent the next token is (three equal groups); and
an induction score: loss on the second copy of a repeated random sequence minus loss on the first (very negative =
the model copies).

**Modes (70M only).** The Jacobian of a sublayer says how a small change of its input changes its output. Its top
singular values are the gains of its strongest modes. "Number of modes" is the participation ratio of the squared
gains.

**Label probes (timing studies).** A second probe: 32 sequences, each a random order of 64 fixed tokens, shown
twice. For one component and a labelling of the positions (current token, previous token, next token), C is the
share of the label's class structure captured by the top 140 diffusion modes, chance-corrected (0 = chance, 1 =
full). Small example: six positions whose previous tokens are (a, a, b, b, c, c); if the top modes separate exactly
these three pairs, C = 1. On the first copy the next token cannot be known, which gives a built-in control.

**Instrument checks.** The top-band measurement matches the earlier atlas to 0.0005 over 185 rows. Jacobians use
exact forward-mode derivatives; the forward/reverse consistency check is at most 0.0008 (limit 0.01).

## 2. Three eras

Seed means over seeds 0 to 2. PR is averaged over all layers after the embedding.

| | 70M | 160M | 410M |
|---|---|---|---|
| Loss at step 0 → 1,000 → 8,000 → 143,000 | 11.07 → 3.95 → 3.10 → 3.01 | 11.02 → 3.84 → 2.77 → 2.59 | 11.04 → 3.90 → 2.59 → 2.25 |
| PR at step 0 | 90 | 101 | 114 |
| PR at its early minimum | 22 (step 64) | 23 (step 64) | 20 (step 32) |
| PR at its maximum | 127 (step 3,000) | 182 (step 3,000) | 239 (step 6,000) |
| PR of the last third of layers: maximum → end | 153 → 29 | 206 → 20 | 243 → 17 |

**Era 1, collapse (steps 16 to 128).** The model first learns the frequent tokens: their loss starts falling at
step 4 to 8. One or two checkpoints later the stream collapses onto a few directions. At the same time a single dominant
mode appears across the whole depth of 70M (gain 46 → 179, number of modes 22 → 6).

**Era 2, re-expansion (steps 512 to about 4,000).** PR rises to above its starting value. The rare-token loss falls
here. The induction score switches on between two neighbouring checkpoints: 0.0 at step 512, −8.6 to −10.1 at step
1,000, in all three sizes. The seeds split in this period (section 3).

**Era 3, late compression (from about 8,000 steps).** The early and middle layers barely change. The last third of
the layers slowly loses dimensions until the end. The loss changes little: in 410M, 2.34 at step 53,000 and 2.25 at
the end.

This sequence was reported for Pythia by Li et al. (2025) on the last layer with one seed. What I add is the split
by depth and by component, the seeds, and the comparison with the loss.

**How much happens after the loss is done.** Add up the change of geometry (1 − A_8) between consecutive
checkpoints to get a path length. Share of the total covered by a given step:

| By step 8,000 | 70M | 160M | 410M |
|---|---|---|---|
| Loss drop | 98.5% | 97.6% | 96.1% |
| Stream path | 70% | 68% | 82% |
| Attention-write path | 56% | 56% | 61% |

Caveat: a path length also adds up noise, so the late shares are upper bounds.

## 3. Seeds against training

Agreement A_8 between seeds, averaged over layers.

| | step 0 | 512 | 2,000 | 8,000 | 143,000 |
|---|---|---|---|---|---|
| 70M stream | 0.72 | 0.89 | 0.88 | 0.84 | 0.74 |
| 70M attention write | 0.83 | 0.66 | 0.56 | 0.52 | 0.48 |
| 70M MLP write | 0.65 | 0.78 | 0.68 | 0.56 | 0.49 |
| 410M stream | 0.85 | 0.87 | 0.81 | 0.88 | 0.59 |
| 410M attention write | 0.91 | 0.55 | 0.24 | 0.29 | 0.31 |
| 410M MLP write | 0.80 | 0.77 | 0.37 | 0.49 | 0.25 |
| 410M logits | 0.79 | 0.95 | 0.96 | 0.96 | 0.50 |

- Agreement is already high at step 0. This is not learning: identical tokens get identical embeddings in every
  seed, so the probe's token structure is shared before training starts.
- The writes split between steps 128 and 2,000, the period in which induction appears. Each seed builds its
  attention differently; the stream they add up to stays similar.
- The stream and the logits drift apart late, in era 3. Training makes seeds less alike, not more.
- By depth, at the end: the first three layers and the final stream agree at 0.83 to 0.96 in every size. The middle of
  160M (0.11 to 0.32) and the upper layers of 410M (0.32 to 0.59) do not. The first MLP (0.95 to 0.97) and the
  last MLP (0.71 to 0.78) are the reproducible writes.

**The part the output reads.** For 410M at the end, layers 17 to 23, I split each layer's activations into the
directions the output is most sensitive to and the rest. Agreement of the top band between seeds: 0.81 for the
observed part, 0.32 for the rest. A random part of the same size gives 0.32, and the complement of that random
part 0.46. The observed part beats the random part in 7 of 7 layers (registered test M8e: pass). So late-layer
geometry is pinned by the output, and free elsewhere.

## 4. How the components differ: my four predictions

| | Prediction | Result | Verdict |
|---|---|---|---|
| C1 | Writes are less reproducible than the stream, in ≥ 75% of layers of every size | 70M 6 of 6, 160M 8 of 12, 410M 23 of 24 | FAIL (160M) |
| C2 | The least reproducible attention sits at mid depth | 160M block 7 of 12 (yes); 410M block 22 of 24 (no) | FAIL |
| C3 | Coarse structure (t = 32) is more shared than fine (t = 2) | true in 7 of 45 (size, layer) pairs | FAIL, reversed |
| C4 | MLP writes are more "new" relative to the stream than attention writes | true in 1 of 42 layers | FAIL, reversed |

- **C3 reversed:** seeds share fine structure more than coarse structure (median difference −0.06). A plausible
  reading is that fine structure is token identity, which every seed inherits from the data.
- **C4 reversed:** what attention writes has a geometry unlike the stream it reads (novelty about 0.82), while what
  the MLP writes resembles it (about 0.55). Attention moves information between tokens, so its output is organised
  differently; an MLP works on one token at a time.

Both reversals were not predicted, so they need a fresh test before I rely on them.

## 5. Modes in 70M

- **One mode takes over the last MLP.** Its top gain grows from 0.8 at step 0 to 3.4 at 8,000 and 12.6 at the end.
  The number of modes falls from 23 to 1.7. Caveat: gains scale with the inverse norm of the stream through the
  layer norm, so part of the growth may be a change of scale.
- **The whole-depth collapse of era 1 is temporary.** Number of modes 22 → 6 (steps 64 to 128) → 22 (step 2,000),
  then a slow second fall to 5.5 at the end.
- **The late fall keeps its own time (step D, registered, seeds 3 to 9, every 2,000 steps from 30,000 to 130,000).**
  Every seed collapses (onset = first of 3 measurements below 0.8 of its 30k-40k median), but the onset ranges from
  64,000 to 106,000. The decoupling clock fails: rank correlation of decoupling step and onset 0.29 (needed 0.71;
  random pairings give 0.29 or more 28% of the time; 0.19 over all 10 seeds). The schedule clock passes only on paper:
  SD of onsets 14,176 vs SD of lags 15,100 steps; a seed bootstrap of the difference spans -7,242 to +5,908. The order
  test passes (6 of 7) but random pairings pass it 95% of the time. Seeds 0 to 2 (onsets 82k to 92k) had suggested a
  schedule clock; seven more seeds removed it.
- **What the late collapse is.** One whole-depth direction grows: the top gain roughly doubles (14.5-19.5 to
  18.5-39.8), the other gains shrink by 10-20%, and the top gain's share of the squared gains goes from 0.12-0.20 to
  0.29-0.57. Seed 6 is slowest (onset 106,000; 9.1 modes at the end, others 3.0 to 5.2).
- **Seeds share the mode structure only loosely.** The coupling pattern between blocks correlates at 0.73 between
  seeds (0.22 at step 0). The token functions of the top modes overlap at 0.33 (0.02 at step 0).
- **Mode directions are below what the instrument can resolve.** Measuring the same checkpoint twice with different
  random probes gives a subspace overlap of only 0.73 on average (0.93 for attention, 0.54 for MLPs), and "avoided
  crossings" at a rate of 0.06 per component. Between consecutive checkpoints I see 0.12. That is too close to the
  floor, so I make no claim about crossings. Mode strengths are reliable to about 5%.

| id | step D test | value | threshold | verdict |
|---|---|---|---|---|
| Q0 | quality gate | 7 complete, 7 quiet of 7 | >= 6 of 7 each | PASS |
| D1 | decoupling clock: rank correlation | 0.29 | >= 0.71 | FAIL |
| D2 | onset later than decoupling | 6 of 7 | >= 6 of 7 | PASS (uninformative) |
| D3 | lag 10,000 to 45,000 steps | 5 of 7 | >= 5 of 7 | PASS |
| D4 | SD of onsets below SD of lags | 14,176 vs 15,100 | SD onset < SD lag | PASS (by 6%, not meaningful) |

## 5b. When runs commit (v9, registered, 6 of 10 passed)

Details and tables: results/06_seeds-across-training.md.

- **One trunk.** In 70M (10 seeds x 154 steps), every pair of seeds agrees most at step 256 (21 of 21). The final
  stream stays shared through all of training (0.94-0.97 between seeds).
- **Branches in the middle blocks.** Attention writes split from step 128 (block 2) to 2,000 (block 5); MLP writes
  of blocks 2-4 at 3,000. The first attention blocks and the first and last MLP never split.
- **Late drift is in the logits and the middle of the stream** (logits 0.95 -> 0.66, stream layers 1-6
  0.87 -> 0.71), not in the final stream (X2 failed: change -0.002).
- **Thin tubes.** The same seed 10,000 steps apart agrees at 0.94-0.97, two seeds at the same step at 0.91-0.93
  (7 of 7 seeds). PHATE shows one early cluster fanning out into one arm per seed; the map exaggerates the split.
- **Initial weights are remembered, data order is not (160M decoupled runs).** A shared start adds up to 0.42
  agreement in the attention writes (step 3,000) and still 0.17 at the end; 0.24 in the MLPs to step 8,000; 0.17 in
  the stream at 8,000-13,000, gone from 93,000. A shared data order never adds more than 0.08.
- Three rows failed because I picked the wrong steps (R1 at the step-256 peak; R2: the memory grows instead of
  fading; R4: tested the stream, where the memory is gone at the end, not the attention writes, where it stays).

| id | test | value | verdict |
|---|---|---|---|
| X1 | trunk peak in [256, 2000] | 21 of 21, all at 256 | PASS |
| X2 | final stream drifts apart late | 13 of 21 | FAIL |
| X3a | attention writes branch before the stream | 4,000 vs never | PASS |
| X3b | MLP writes branch before the stream | 78,000 vs never | PASS |
| X4 | thin late tubes per seed | 7 of 7 | PASS |
| X5 | pseudotime orders the eras (instrument) | 10 of 10 | PASS |
| R1 | shared start stands out at step 256 | 2 of 3 | FAIL |
| R2 | init memory halves from 256 to 8,000 | grows 0.112 -> 0.168 | FAIL |
| R3 | no data-order memory at the end | -0.007 | PASS |
| R4 | init memory left at the end (stream) | 0.004 | FAIL |

## 5c. Spawning copies: early training is chaotic, and the chaos is bounded (v9 item 3, registered, 29 Nov 2026)

Details and tables: results/07_spawning.md. Predictions: predictions/spawning.md.

- **Design.** My replica of 70M seed 0 runs to step 2,000 and saves its full state at steps 0, 64, 256, 512, 1,000.
  Seven copies continue with the same rows reshuffled; two controls keep the order (GPU rounding only).
  d = 1 - A_8 between a copy and the original, mean over the six attention blocks.
- **Scorecard: 2 of 4 scored rows passed, both instrument checks failed, 1 not scorable.**
- **Rounding alone is amplified to the size of a reshuffle.** Control vs reshuffled copy (window means): 0.042 vs
  0.066, 0.082 vs 0.114, 0.056 vs 0.085; shares 0.63-0.72 (the instrument checks needed <= 0.3). Control and original
  agree in training loss to 5 decimals for 27 steps (made at 64) and 6 steps (made at 1,000); the difference then grows
  x10 every 18 and 15 steps and levels off near 0.008.
- **The divergence is bounded.** At steps 1,500-2,000 a reshuffled copy made at step 0 is 0.126 from the original
  (repeat 0.128); two seeds are 0.462 apart. Share of the seed distance: attention 0.27, MLP 0.27, stream 0.31,
  logits 0.54 (controls: 0.18, 0.16, 0.21, 0.30). The straight-line loss barrier (Frankle et al. 2020 method) is 0.000
  for all 9 copies; the midpoint loss is lower than both ends.
- **Reading.** With the initial weights fixed, runs differ by amplified noise, stay in one loss valley, and get about a
  quarter of the way to another seed. Section 5b's result (initial weights remembered, data order not) as an
  intervention.
- **No commitment in the first 1,000 steps.** On window means (500-1,000 steps after the copy), later copies are
  farther, not closer: 0.053, 0.066, 0.070, 0.076, 0.085 for copies made at 0, 64, 256, 512, 1,000. The learning rate
  is still rising (warm-up to step 1,430), so equal steps are not equal movement. Against the summed learning rate
  since the copy, copies made at 0-512 fall close to one curve; at equal summed learning rate above 0.3 later copies
  are 15-30% closer (found after the data: a hypothesis).
- **S4 holds** with averaging and in the repeat: block 2 is 0.070 from the original against 0.094 for blocks 3-5
  (repeat 0.066 vs 0.097).
- **My design flaws.** S1, S3, S4 used one reading of d (noise about +-0.03); the warm-up confound.
- **Prior work.** Summers & Dinneen 2021 (one-bit changes give seed-sized diversity); Altintas et al. 2025
  (perturb-and-train-identically; sensitivity falls with training time, which I do not see by step 1,000).

| id | test | value | verdict |
|---|---|---|---|
| S0 | control <= 0.3 x reshuffled copy (made at 64) | share 0.68 | FAIL |
| S0b | same, made at 1,000 | share 0.43 | FAIL |
| S1 | later copies stay closer (Spearman <= -0.9) | -0.30 | FAIL |
| S2 | step-0 copy ends 0.2-0.7 of a seed's distance away | 0.34 | PASS |
| S3 | commit step >= 512 | step-0 copy only 2.3 x the noise floor | NOT SCORABLE |
| S4 | block 2 closer than blocks 3-5 (copy made at 512) | 0.051 vs 0.082 | PASS |

## 5d. KEY POINT FOR THE PAPER: in geometry, the initial weights dominate; the data order barely counts (noted 29 Nov 2026)

- **My numbers (160M decoupled runs, section 5b).** Sharing seed 0's initial weights adds up to 0.42 agreement in the
  attention writes (0.17 at the end of training). Sharing seed 0's data order never adds more than 0.08, in any part,
  at any step.
- **Confirmed by intervention (70M, section 5c).** With the initial weights fixed, a new data order moves a run about
  a quarter of the way to another seed, and GPU rounding alone moves it about two-thirds as far as that.
- **Where the literature stands (checked 29 Nov 2026):**
  - arXiv 2611.32801 (ensemble uncertainty): on top of a new initialisation, a new data order increases the spread of
    predictions by only about 4%. Same direction as ours, on outputs.
  - arXiv 2608.13515 (training-data influence): reports the opposite ordering for its measure (runs that differ only
    in weight initialisation are highly consistent; a new data order varies more). It used three weight-seed
    variants; only two corrected ones exist, so it may have used the first release, which was later reported to
    share seed 0's initial weights (EleutherAI/pythia issue 203; arXiv 2610.30884 appendix A.4.1). CHECKED 29 Nov 2026: the
    paper does not name the repositories, never mentions the corrected runs, and reports no issue with the weight-seed
    models. It probably used the first release, so its weight-initialisation comparison would be between runs with
    the same initial weights. Probable, not proven: do not cite it against my claim, and do not call it wrong
    without asking the authors.
  - **UNVERIFIED:** my v9 plan cites "a NeurIPS 2026 paper" giving equal shares for behaviour (0.110 vs 0.116). I could
    not find that source again on 29 Nov. Do not put this number in the paper until the source is found.
- **So the claim to make:** for representation geometry the seed lottery is drawn at initialisation. The contrast with
  behaviour-level results is a hypothesis until the equal-shares source is found; the agreement with 2611.32801 is
  solid.
- **My own exposure:** this rests on the two `-corrected` weight-seed runs really having new initial weights. Item 4
  checked that directly (row V0b: passed, section 5e).

## 5e. The valley test: same-start runs separate steadily; different starts are apart from the beginning (v9 item 4, registered, 30 Nov 2026)

Details: results/08_valley-test.md. Predictions: predictions/valley-test.md. Data: data/laptop_v9d/results_v2.

- **What.** Loss barrier B on the straight line between two runs' weights at the same step (Frankle et al. 2020), on
  released 160M checkpoints at 8 steps and 70M at step 2,000. No training, no neuron relabelling. A first run was void
  (my loading fault) and is not counted.
- **Scorecard: 4 of 6 scored rows passed; 3 of 3 instrument rows passed.**
- **Different initial weights:** B = 5.5-6.0 (70M, step 2,000) and 6.0-6.3 (160M, step 2,000), 8.8-13.9 at the end.
- **Same initial weights, new data order (6 pairs):** B = 0.06, 0.25, 0.52, 0.86, 1.30, 1.97, 3.88, 5.10 at steps
  2,000 to 143,000: 1% of the new-start barrier at first, 44-50% at the end. No moment of leaving a shared valley;
  commitment is gradual. V6 (an exit step between 16,000 and 63,000) failed for that reason; V1 failed narrowly
  (0.046-0.071 at step 2,000 against a 0.05 threshold).
- **Sharing only the data order gives nothing:** within 5% of the all-new barrier at every step.
- **Instrument V0b passed:** the data-seed runs start from exactly seed 0's weights (distance 0.000); the corrected
  weight-seed runs do not (1.414). Section 5b's comparison therefore stands.
- **Exploratory.** For same-start runs the MLP weights separate most (7.3 nats at the end) and the attention weights
  least (2.8), matching where the geometry keeps the memory of the start (section 5b). The largest jump is between
  63,000 and 103,000, the window where that memory leaves the stream; pairs with the original seed 0 jump more.
- **Together with 5b and 5c:** the seed lottery is drawn at initialisation, and what follows is a gradual drift.

| id | test | value | verdict |
|---|---|---|---|
| V0 | self-pair barrier 0 (instrument) | 0.00000 | PASS |
| V0b | initial weights of the decoupled runs (instrument) | 0.000 / 1.414 | PASS |
| V0c | every end loss < 6 (instrument, added after the void run) | 3.483 | PASS |
| V1 | 160M same-start pairs at 2,000 below 0.05 | 3 of 6 | FAIL |
| V2 | 70M different seeds at 2,000 above 0.1 | 6 of 6 | PASS |
| V3 | same-start mean barrier > 0.1 at 143,000 | 5.10 | PASS |
| V4 | same-start below new-start at every step | 8 of 8 | PASS |
| V5 | same order no better than all new (within 20%) | 11.82 vs 11.23 | PASS |
| V6 | valley-exit step in 16,000-63,000 | 4,000 | FAIL |

## 5f. Three graph read-outs agree: the start is remembered inside, not in behaviour (v9 item 5, registered, 30 Nov 2026)

Details: results/09_graph-readouts.md. Data: data/laptop_v9d/geom.

- **Scorecard: 5 of 6 passed** (T0, C1, W2, H1, B1; W1 failed narrowly).
- **The spectral gap (Cheeger), the loss-wavelet energies and persistent homology all see the memory of the start**
  in the attention writes at steps 4,000-8,000: memory ratios 0.52, 0.38, 0.66 (threshold 0.8). Placebo with no shared
  start: 0.98, 0.59, 1.29, so gap and homology are clean; the wavelet result is partly a property of the data-seed runs.
- **Behaviour does not:** per-token losses at the end correlate with seed 0's at 0.965 (same start) and 0.963 (new start).
  Not yet verified from files (the per-token loss files were not copied).
- The scalar read-outs lose the memory late (gap ratio 0.39 at 2,000 to 1.11 at 143,000); A_8 keeps 0.17 at the end.
- **Not predicted:** the spectral gap of the logit graph falls from about 0.80 (to 63,000) to 0.03-0.29 at 143,000 in all
  7 runs, with one slow mode: the logit geometry nearly splits in two. Seed 0 goes first and furthest. Same window
  as the late logit drift (5b), the barrier jump (5e) and step D's collapse.

| id | test | value | verdict |
|---|---|---|---|
| T0 | loss on smooth modes, z > 5 (instrument) | 60 of 60, min z 24 | PASS |
| W1 | loss smoother with depth | 1 of 7 | FAIL |
| C1 | spectral gap sees the start | 0.52 | PASS |
| W2 | loss wavelets see the start | 0.38 | PASS |
| H1 | persistent homology sees the start | 0.66 | PASS |
| B1 | behaviour does not see it | gap +0.001 | PASS |

## 6. Timing

**Loss side.**
- Frequent tokens are learned before rare ones in 9 of 9 runs (T4: pass). Half of the drop is reached at steps
  22 to 55 for frequent tokens and 500 to 750 for rare ones.
- Induction appears within 0.3 decades of an attention event in 7 of 9 runs (T3: pass, but the test is loose).

**Generic geometry measures: no early signal.** My first definition of an event (the interval of fastest change
per decade of steps) was fragile: a third of all events landed at step 83,000 or later, where the division
inflates noise. T1, T2 and T5 failed under it, and I count them as unresolved. With a uniform grid and threshold
crossings instead (steps A and B), the generic measures still never moved before the loss:
- in the dense re-run, the next-token geometry rose at the same time as the induction loss (onsets at steps 600 and
  568; registered test B1: fail);
- in 70M, the largest late loss jump falls on one of the three largest geometry jumps in 7 of 7 seeds, but in the
  same 1,000-step interval: co-occurrence, not a lead;
- before the two 410M loss crashes, one run shows geometry spikes and the other none, and spikes of the same size
  occur 16 times in runs that never crash.

**A mechanism visible before the ability (registered, passed).** The induction mechanism is known to need two
parts: a "previous-token head" (attention that copies the previous token into each position), then an induction
head that uses it (Olsson et al. 2022). The label probe can ask about each part separately.

| 70M, all 10 seeds | step 256 | step 512 | step 1,000 |
|---|---|---|---|
| C(previous token), best attention layer | 0.06 to 0.14 | 0.16 to 0.24 | 0.83 to 0.91 |
| C(next token, second copy), best attention layer | 0.013 to 0.015 | 0.013 to 0.016 | 0.97 to 0.98 |
| Induction loss gap (nats) | −0.03 to 0.04 | −0.01 to 0.06 | 9.8 to 10.6 |

An untrained model gives C(previous) of about 0.02.
- At step 512, every seed has a clear previous-token geometry, no induction geometry and no copying in the loss.
  Registered tests on seeds 1 to 9: 9 of 9 (P1), 9 of 9 with block 2 alone (P1b), and the previous-token score
  grows from step 256 to 512 in 9 of 9 (P2).
- In the dense re-run of seed 0, the previous-token geometry of block 2 starts at about step 330, about 240 steps
  before the induction loss (step 568).
- **The mechanism sits in the same place across seeds:** block 2 carries it in 9 of 10 seeds at step 512 and at step
  1,000. This contrasts with section 3, where attention geometry overall agrees only at about 0.48 between seeds.
- **Caveats.** The probe was told which label to look for, so this is a test of a hypothesis, not a blind detector.
  "Before the loss" means before the induction loss: a previous-token head can help ordinary prediction a little.
  The lead in steps is measured in one run only.

**The dense re-run.** Started from the released step-0 weights of 70M seed 0 with the published settings and data
order. Its weight change points the same way as the released run's (cosine 1.00 at step 64 and 0.99 at 1,000; two
different released seeds give 0.05), and its probe loss stays within 0.041 of the released run at all 12 shared
steps. So it is released seed 0 with 14 times more checkpoints before step 1,000. Induction forms between steps 540
and 720: the gap is 0.02 at 536, 0.29 at 600, 4.4 at 720.

**Late events.**
- *70M.* The final stream stops matching the logits' geometry between steps 44,000 and 78,000 in 10 of 10 seeds
  (registered A1-a: 6 of 7 new seeds in the window 45,000 to 80,000; the seventh crossed at 44,000), while the loss
  stays within ±0.06. PolyPythias reports a transition of weight statistics for 70M at about 58,000 steps.
- *410M "collapsed state".* It is one token: in every collapsed checkpoint a single token (id 15, nearly always at
  the same probe position) carries a median 98% of the top direction, with a norm 32 times the median token. This
  matches the "massive activations" of Sun et al. (2024). It does not predict crashes: seed 3 had it before its
  crash, seed 4 crashed without it, and seeds 7 and 8 sat in it without crashing (registered A2: 3 of 4). After
  both crashes the outlier token disappears and the late geometry resets.

## 7. Earlier predictions (Stage B scorecard)

16 of 20 registered rows passed. The four failures: seed 0 of 410M is an extreme seed in 3 of 12 middle layers, one more than allowed
(M1a); the order of two half-drop times at layer 23 (B1-L23, 5 of 7 seeds, needed 75%); the growth of the top
eigenvalue share is not limited to the smaller models (M9); and the entropy in the middle layers does not rise
between 8,000 and 83,000 steps (M10b). Full table in `stageB_res/scorecard_stageB.csv`.

## 8. What I would and would not claim

**Would claim:** the three eras by depth and component; geometry keeps moving after the loss; seeds agree most
early and on the stream more than on the writes; the output pins the late-layer geometry (with the random control);
the previous-token geometry is present before the model can copy, in all 10 seeds of 70M, in the same block.

**Would not claim yet:** anything about mode crossings; that geometry in general leads the loss (only a targeted
label did); the two reversals C3 and C4 without a second test; anything about larger models for the timing result
(only 70M was tested).

**Would not claim at all:** that the 410M collapsed state predicts a crash.

**Limits.** One probe set of 2,048 tokens, and one label probe. Three seeds through training. Dense early
checkpoints exist for one run only (seed 0); for the other seeds the order of events is known only at steps 256,
512 and 1,000. Everything is correlational.

## Sources and files

- Li et al. 2025, *Tracing the Representation Geometry of Language Models from Pretraining to Post-training*,
  arXiv 2509.23024.
- van der Wal et al. 2025, *PolyPythias*, arXiv 2503.09543.
- Liao et al., diffusion spectral entropy.
- Olsson et al. 2022, *In-context Learning and Induction Heads*, arXiv 2209.11895.
- Sun et al. 2024, *Massive Activations in Large Language Models*, arXiv 2402.17762.
- Every number above: `data/results_v7/report/report_numbers.json` and `path_fraction.json`, produced by
  `report_numbers.py` from the tables in `data/results_v7/`. Scorecards: `timeline/score/scorecard_CT.csv`,
  `results_v7/scorecard_T_rescored_v72a.csv`, `stageB_res/m8e_scorecard.csv`.
- Timing studies: plan `predictions/late-events.md`; predictions `predictions/dense-early-rerun.md` and
  in `code/pg_prev.py`; results `results/02_late-events.md`, `results/03_dense-early-rerun.md`,
  `results/04_induction-probe.md`; data in `data/results_v8`, `results_v8b`, `results_v8c`.
- v5 (29 Nov 2026): added section 5c (spawning). Data: data/results_v9c; analysis: code/pg_spawn_analysis.py.
- 29 Nov 2026 (later): added section 5d (key point: initial weights against data order, with the literature check).
- v6 (30 Nov 2026): added section 5e (valley test). Data: data/laptop_v9d/results_v2; code: code/pg_valley.py.
- v7 (30 Nov 2026): added section 5f (graph read-outs). Data: data/laptop_v9d/geom; code: code/pg_geom.py.
