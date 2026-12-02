# v8 step B: predictions and thresholds, written before the run (24 November 2026)

One run: Pythia-70M re-trained from the released step-0 weights of seed 0, with the published settings and data
order, to step 1,200. Measured at steps 0, 1, 2, 4 and every 8 steps (154 measurements).
Code: `code/pg_zoom.py`, `pg_zoom_score.py`, `run_v8b.sh`. Planted-answer tests: 18 of 18.

## Symbols

- **Permutation probe.** 64 fixed token types. Each of 32 sequences is a random order of the 64 types, shown twice
  (128 tokens). In the second copy the next token is known from the first copy; in the first copy it is not.
- **Induction gap.** Loss on the first copy minus loss on the second copy, in nats. Near 0 = no copying.
- **C_140(label).** For one component (stream after a block, attention write, MLP write) on one set of positions:
  build its diffusion operator, take the top 140 modes, and ask what share of the label's class structure those
  modes capture. Chance-corrected: 0 = chance, 1 = fully captured. Labels: next token, current token, previous token.
  Small example: 6 positions with next tokens (a, a, b, b, c, c). If the top modes separate exactly the three pairs,
  C = 1; if they separate the positions some other way, C is about 0.
- **Onset.** Baseline = all measurements up to step 256, with mean mu and standard deviation sigma. The onset is the
  first step after 256 where the value exceeds mu + max(6 sigma, 0.01) for three measurements in a row. The same
  rule is used for the loss side and the geometry side.
- **Primary component.** The one with the largest C_140(next token, second copy) at step 1,200. It is chosen by its
  final value, not by its onset.

## Validity (is this run a faithful replica?)

| id | check | threshold | action |
|---|---|---|---|
| V1 | At step 64, the direction of my weight change against the released seed 0's, compared with the same number between two different released seeds | ours > other seed + 0.1 | the run stops itself if this fails (about 21 minutes, $0.20) |
| V2 | Probe loss against released seed 0 at the 11 shared steps (1 to 1,000) | every difference ≤ 0.10 | if it fails, results are reported as "a Pythia-like run", not "a replica of seed 0" |

The released weights are stored in half precision, so a perfect copy is not possible; I do not know in advance how
close the run will stay. V1 is the test of the data order and the optimizer settings.

## Instrument checks

| id | check | threshold |
|---|---|---|
| B0-a | C_140(current token) on the embedding = 1 at every measurement | ≥ 0.98 |
| B0-b | No component shows an onset of C_140(next token) on the first copy | 0 of 19 |

If B0-b fails, the measure is leaking and B1 is not read.

## Predictions

| id | prediction | threshold | my odds |
|---|---|---|---|
| B1 | The primary component's C_140(next token, second copy) has its onset before the induction gap does | at least 16 steps (two measurements) earlier | 35% |
| B2 | Rare tokens: the stream at layer 3, on the 692 probe positions whose next token is rare, reaches half of its change in agreement (A_8) with the released final geometry before the rare-token loss reaches half of its drop | at least 16 steps earlier | 35% |

Why only 35% for B1: the loss gap is an average over 2,016 positions and is very precise, so it detects copying
almost as soon as it exists. Geometry wins only if the information is written into a component clearly before
anything reads it out.

B2 is weaker by design: rare next tokens are almost all different from each other (676 distinct among 692), so
there is no class structure to test and the released final geometry is the only dense target. Early training is
not monotone (collapse, then re-expansion), which may make "half-way" ill-defined. If the series crosses its
midpoint more than once, B2 is reported as undecided.

## Reported without a verdict

- Onsets of all 19 components, and of the previous-token and current-token labels.
- E_t (share of the geometry's energy in the label subspace) at t = 2, 8, 32.
- The generic measures (PR, A_8 to the previous measurement) and the per-token loss covariance of Hennick &
  Corlouer, as the baselines to beat.

## Reading

- B1 PASS in one run is a lead in one run. It needs at least two more runs before any claim.
- B1 FAIL with B0 passed is a clean negative at 8-step resolution for this measure.
- Not measured: attention patterns between tokens (the literature's usual induction measure). That belongs to
  line A's scope and is left out here.

## Cost and stop rules

About 19.5 s per step (throughput test, 24 Nov): 6.5 h of training plus about 0.5 h of measurements and setup,
about 7 h. At $0.58/h that is about $4.10. I stop and ask at $5.50. The run saves its state every 48 steps and
resumes from there after an interruption.
