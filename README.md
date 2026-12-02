# Spectral geometry of pre-training in Pythia

Status: work in progress (30 November 2026). Results first, text in bullet form.

## What this is

- I measure how the geometry of a language model's internal representations changes during pre-training, and how much of it depends on the random seed.
- Models: the released Pythia checkpoints (70M, 160M, 410M) and the PolyPythias seeds, including the 160M runs that separate initial weights from data order.
- Method: spectral graph theory on a fixed set of 2,048 probe tokens.
  - For each component (residual stream, attention write, MLP write, logits) of each checkpoint, the tokens are the nodes of a graph with Gaussian edge weights K.
  - Operator: T = D^-1/2 K D^-1/2. I keep its spectrum and top 140 eigenvectors.
  - Two geometries are compared by the agreement A_8 of their operators at diffusion time 8, corrected for chance.
  - All vectors are columns; the random walk is p_{t+1} = W p_t with W = K D^-1.
- Every test was written with its threshold before the data it scores was read. Failed predictions are reported as failures.

## Main findings so far

- **Three eras.** The loss shows only the first; the geometry keeps changing after the loss flattens.
- **Seeds agree most early (step 256), then part ways block by block.** The final stream stays shared (0.94-0.97 between seeds); attention and MLP writes of the middle blocks do not.
- **Initial weights are remembered, data order is not (160M).** A shared start adds up to 0.42 agreement in the attention writes (0.17 at the end). A shared data order never adds more than 0.08.
- **Early training is chaotic, and the chaos is bounded (70M).** GPU rounding alone moves a run about two-thirds as far as a new data order. Both stay about a quarter of the way to another seed.
- **In weight space, same-start runs separate steadily; different starts are apart from the beginning (160M).** Loss barrier between same-start runs: 0.06 at step 2,000, 5.1 at 143,000. Between different starts: about 6 from step 2,000 on. Sharing only the data order gives nothing.
- **Other graph read-outs agree.** The spectral gap (Cheeger) and persistent homology also see the memory of the start, with clean placebos. Per-token losses do not: the start is remembered inside the network, not in behaviour.
- **Late in training the logit token graph nearly splits in two** in all seven 160M runs (spectral gap about 0.80 to step 63,000, 0.03-0.29 at the end). Not predicted; not yet explained.
- **A mechanism can be seen forming before the loss shows the ability** (induction: the previous-token structure appears before the copying gain), in 9 of 9 new seeds.

Scorecard over all registered tests: 81 rows, 56 passed, 1 not scorable. Details and every failure: `REPORT.md`.

## Where things are

- `PAPER.md`: a short draft with the main figures.
- `REPORT.md`: the full account, section by section.
- `figures/`: the figures, drawn by `code/make_figures.py` from the tables in `data/`.
- `results/`: one file per study, with the numbers and the scorecards.
- `predictions/`: the registered predictions, as written before each run.
- `code/`: the scripts. Each study has a scorer with planted-answer self-tests.
- `data/`: the result tables (CSV and JSON). Tables over 20 MB are gzipped.

| Study | Results | Code | Data |
|---|---|---|---|
| Part 1: atlas of three sizes, 10 seeds | `results/01_atlas.md` | `pg_collect.py`, `pg_atlas.py` | `data/results/` |
| Stage B and timeline (components, Jacobian modes) | `REPORT.md` sections 1-7 | `pg_parts.py`, `pg_jac.py`, `pg_timeline.py`, `pg_followup.py` | `data/results_v7/` |
| Steps A-D (late events, dense early re-run, induction probe, mode collapse) | `results/02` to `05` | `pg_late.py`, `pg_zoom.py`, `pg_prev.py`, `pg_modes_score.py` | `data/results_v8*/` |
| Seeds across training; initial weights vs data order | `results/06_seeds-across-training.md` | `pg_xseed.py` | `data/results_v9/` |
| Spawning copies of one run | `results/07_spawning.md` | `pg_spawn.py`, `pg_spawn_score.py`, `pg_spawn_analysis.py` | `data/results_v9c/` |
| Valley test (loss barriers) | `results/08_valley-test.md` | `pg_valley.py` | `data/laptop_v9d/results_v2/` |
| Graph read-outs (Cheeger gap, loss wavelets, persistent homology) | `results/09_graph-readouts.md` | `pg_geom.py` | `data/laptop_v9d/geom/` |

## Not in this repository

- Model checkpoints: download from EleutherAI on Hugging Face (`pg_valley.py plan` writes a download script).
- The probe token file (`probe_tokens_pile-val_1024x256.npy`, 1,024 documents of the Pile validation set): the scripts expect it next to them.
- Per-checkpoint mode files and Jacobian files (binary, several hundred MB).
- Run logs.
- A first run of the valley test was void (the checkpoints were read wrongly) and is left out; see the note in `predictions/valley-test.md`.
- The distillation scripts (`pg_distill.py`, `pg_targets.py`, `pg_eval.py`, `pg_pick_lambda.py`, `pg_summarize.py`, `run_part2.sh`) are not used for any result here.

## Limits

- One measure (A_8) carries most results; it has not been compared with CKA on the same data.
- The same-start comparisons use one initialisation (seed 0 of 160M) and three runs per group.
- The spawning run covers the first 1.4% of training of one 70M seed.
- Loss barriers are measured without relabelling neurons.
- Several observations were made after seeing the data; they are marked exploratory where they appear.

## Credits

- Models and checkpoints: Pythia (Biderman et al. 2023) and PolyPythias (van der Wal et al. 2025), EleutherAI, Apache-2.0.
- Diffusion maps: Coifman and Lafon 2006. PHATE: Moon et al. 2019. Diffusion spectral entropy: Liao et al.
- Loss barrier and the copy-and-reshuffle test: Frankle, Dziugaite, Roy and Carbin 2020.
- Geometric scattering: Gao, Wolf and Hirn 2019. Diffusion wavelets: Coifman and Maggioni 2006.
- Persistent homology: ripser (Bauer 2021; Tralie, Saul and Bar-On 2018).
- Full reference list in `REPORT.md` and the results files. The code here is my own; none was copied from the cited works.

## Licence

- MIT, see `LICENSE`.
