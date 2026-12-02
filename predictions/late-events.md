# Late events at 1,000-step resolution: registered predictions (23 Nov 2026, before the data)

- O_8 = agreement of a layer's geometry with the logits' geometry at diffusion time 8.
- PR = participation ratio of the covariance spectrum.
- Scored by `code/pg_late.py`.

**A1. Is the late 70M event reproducible in seeds I have not looked at?** Collect 70M seeds 3 to 9 at every 1,000
steps from 30,000 to 90,000 (427 checkpoints, geometry only). I have not read O_8 for these seeds at any step.

| id | prediction | threshold | my odds |
|---|---|---|---|
| A1-a | O_8 of the final stream first falls below 0.7 between 45,000 and 80,000 | ≥ 5 of 7 seeds | 65% |
| A1-b | the run's largest loss jump after step 10,000 falls within one checkpoint of one of its three largest stream velocities (layers 4 to 6) | ≥ 4 of 7 seeds (chance about 7% per seed) | 35% |

Readings fixed before any data (23 Nov, with the code): A1-b uses the collected window, 30,000 to 90,000, because
earlier checkpoints of seeds 3 to 9 are not collected. A "loss jump" is the largest increase of the probe loss
between two checkpoints 1,000 steps apart. Velocity is 1 − A_8 between such checkpoints, averaged over stream
layers 4 to 6.

**A2. Does the collapsed state come before the crashes in 410M?** Collect at every 1,000 steps: seed 3 from
50,000 to 90,000, seed 4 from 110,000 to 143,000, seed 7 from 45,000 to 120,000, seed 8 from 55,000 to 75,000,
and seeds 0 and 1 from 60,000 to 90,000 as controls (234 checkpoints). Add one new read-out: the norm of each
probe token in the stream, to see whether the state is a few tokens with very large norm.
"Collapsed state" = PR below 20 in at least 5 consecutive layers among layers 5 to 18.

| id | prediction | threshold | my odds |
|---|---|---|---|
| A2-a | seed 4 is in the collapsed state at some checkpoint in the 20,000 steps before its loss jump | yes | 40% |
| A2-b | seed 3's state starts at least 5,000 steps before its loss jump | yes | 80% (partly seen) |
| A2-c | seeds 7 and 8 show no loss jump above 0.1 while in the state or within 5,000 steps after | both | 75% |
| A2-d | controls never enter the state | both | 85% |
