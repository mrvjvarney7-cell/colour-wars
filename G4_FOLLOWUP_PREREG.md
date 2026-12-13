# G4 follow-up: pre-registered decision rules

Version 1 was written 2026-12-13 00:45, while R0 was still training.
Version 2 (this file) was revised about 01:00 after review, also before any R0,
S1 or S2 checkpoint or result existed. Results go in `G4_FOLLOWUP_RESULTS.md`
and are judged only by the rules below.

## What was already known when this was written

The H2 no-training test was run on 12 Dec, before either version of this file
(see `G4_FOLLOWUP_RESULTS.md`):

| Match | Games | Score | 95% CI |
|---|---|---|---|
| G1 raw policy (0 sims) vs G1 @100 | 200 | 0.05 | 0.025–0.08 |
| G1 @400 vs G1 @100 | 200 | 0.935 | 0.90–0.965 |

A1 vs A0 (direct, 600 games) = 0.426, CI 0.392–0.461. A2 vs A0 = 0.508.

## Runs

- R0: A0's (EXP-G3-E1) recipe on today's code. Seed 103002, LR 0.0007, 1 epoch,
  batch 64, D4 augmentation, Adam state continued from G1, value mask none, scale 1.0.
- S1, S2: the same recipe with seeds 203001 and 203002.
- All three read the packed replay with `--low-memory-reads`. That changes how
  each row is fetched (seek and read instead of a memmap), not which rows are drawn
  or in what order. Sampling is `DataLoader(shuffle=True)` over all 2,541,521
  positions, seeded by the arm's seed. The pack keeps the object path's flat order,
  and `test_file_read_mode_matches_mmap_and_objects` shows identical batches and
  RNG stream across the object, memmap and file paths.

## Matches (paired, Rust, cap 1200, scored by game pair)

| id | candidate vs opponent | sims | openings | seed |
|---|---|---|---|---|
| r0/s1/s2-vs-g1 | each vs G1 | 100/100 | 100 (A0's openings) | 107001 |
| r0-vs-a0 | R0 vs E1 | 100/100 | 300 | 112002 |
| r0-vs-s1, r0-vs-s2, s1-vs-s2 | seed vs seed | 100/100 | 300 each | 112001 |
| e1raw-vs-g1raw, g3raw-vs-g1raw | child raw policy vs G1 raw policy | 0/0 | 300 each | 113001 |

## Rule 1: does R0 reproduce A0 (E1)?

Bit-identical weights are **not** expected and not required. cuDNN is
nondeterministic, and E1 was trained on an uncommitted tree from objects rather
than the pack. Its hash (`495ed5c1…`) is reported, not judged.

R0 counts as **reproducing A0** only if all three hold:

1. **Config.** Its training_config matches E1's (lr 0.0007, seed 103002, batch 64,
   1 epoch, augment, exact G1 Adam state), plus mask none and scale 1.0. It has
   the same parent G1 hashes, 39,712 updates over 2,541,521 examples, and Adam
   steps 36,472 → 76,184.
2. **Losses.** Epoch policy loss within ±0.005 of E1's 2.2390. Value loss
   (4-slot mean) within ±0.003 of E1's 0.4243.
3. **Strength.** r0-vs-a0 lies within the seed noise floor: |score − 0.5| ≤ D + 0.03
   (D as in Rule 2). Also, R0's score vs G1 differs from E1's 0.4925 by no more
   than the range of {R0, S1, S2} vs G1, or 0.06, whichever is larger.

Failing 1 or 2 means the recipe was not reproduced (a setup fault, so fix and
re-run). Failing 3 with 1 and 2 passing means **drift** between the September and
December training paths.

## Rule 2: seed spread

Let D = the largest |score − 0.5| over r0-vs-s1, r0-vs-s2 and s1-vs-s2.

**Noise-only reference.** With no real seed variance, each 600-game match has
SE ≈ 0.018 (per-opening sd 0.308 from the December matches, 300 openings). The
max of three such gaps then has mean ≈ 0.024, 95th percentile ≈ 0.043, and
P(D > 0.04) ≈ 7%. At a pessimistic SE of 0.02 the mean is ≈ 0.03 and
P(D > 0.04) ≈ 13%. D is always reported next to this reference. The SE is
re-estimated from the seed matches' own per-opening sd, and the reference
recomputed with it.

**Seed sd estimate.** σ_seed² = max(0, mean of the three squared gaps − SE²),
with SE from those same matches. This is the head-to-head spread attributable
to seeds rather than to eval noise.

- **SMALL**: D ≤ 0.04
- **MIDDLE**: 0.04 < D < 0.07
- **LARGE**: D ≥ 0.07

A MIDDLE result is **not** read as evidence of seed variance on its own. It
falls in the noise-only range often enough (7–13%) to buy extra seeds, not to
claim variance. Seed variance is claimed only if σ_seed > 0 and D exceeds the
noise-only 95th percentile.

## Rule 3: are the A1/A2 verdicts still standing?

Comparison on a common scale: both numbers are head-to-head gaps between two
models trained by the A0 recipe from G1 on the same data. **A1's effect is judged
on the direct A1-vs-A0 match (gap 0.074, SE ≈ 0.018), not the indirect −0.0675
via G1.** That indirect figure is a difference of two scores against G1 (SE ≈ 0.045)
and is only roughly comparable to D.

One caveat: A1 shares A0's seed (103002), while seed pairs differ in seed. So
seed spread is an upper-bound stand-in for the non-mask variation between A1 and
A0, which also includes cuDNN nondeterminism.

- A1's **harm stands** only if 0.074 > 1.96 · √(SE² + σ_seed²) **and** D is SMALL.
- If D is MIDDLE or LARGE, the A1 harm is **withdrawn as undetermined**, whatever
  the inequality says. A2's null stands in every case (it is null either way),
  but is reported as "no effect detectable at this noise level".

## Rule 4: what comes next

### Gate 4a: the H2 rule, as originally written, applied to known results

The original plan said: if G1 @100 clearly beats G1's raw policy, the training
targets already contain improvement the loop isn't absorbing, so H2 is wrong.
100 vs raw = 0.95 (CI 0.92–0.975 for 100's side), which clearly beats it.
**By that rule H2 is wrong, and an arm that only strengthens the targets (T1) is
not the next arm.** Version 1 of this file chose T1 after seeing 400 vs 100 = 0.935.
That was a post-hoc reading of a case the rules didn't cover, and it is withdrawn.

### Gate 4b: where absorption fails (eval only, runs after the seed matches)

Let P = the mean of e1raw-vs-g1raw and g3raw-vs-g1raw (children's raw policy vs
G1's raw policy, 0 sims both sides).

| P | Reading | Next arm |
|---|---|---|
| ≥ 0.55 | The children's policy heads did absorb the targets, yet the children lose with search. The value head, or how it interacts with search, is the bottleneck. | **V1**: value-target arm. Value targets become a mix of game outcome and the search's root value (z/q mix 0.5), policy targets unchanged, same A0 recipe. |
| ≤ 0.45 | The policy head failed to absorb even the 100-sim targets. | **P1**: absorption arm. Same targets; fix how the policy learns from them. LR 0.00035 with 2 epochs, so equal total step size and a smaller per-step change. |
| between | Neither head clearly improved. Training on this data moves the net sideways. | **No new arm.** Report it, and revisit the data (replay window, cap) before spending GPU. |

**T1 is kept on file, not scheduled.** If it is ever run: the re-search network
is **G1** (the parent every arm trains from), at 400 sims with the eval-time
search settings (no root noise, temperature 1 on visit counts for the target).
The **value targets stay G3's game outcomes**. T1 upgrades only the policy
targets, and its write-up must say so.

### Seed protocol for the chosen arm

| Outcome | Protocol |
|---|---|
| Drift (R0 fails Rule 1.3) | No new arm. Bisect the drift (data path, code revision) first. |
| R0 reproduces, SMALL | 1 seed per arm plus a fresh control seed trained alongside. Gate the arm vs control directly with gate v2 (effect +0.05, α 0.05, power 0.8, cap 600 openings). |
| R0 reproduces, MIDDLE or LARGE | 2 seeds per arm and 2 control seeds. Pool the direct arm-vs-control matches across seed pairs. Make no single-seed claim below D. |

## Memory checks (not a gate)

Process working set: after R0's epoch ends, and once partway through S1.
Growth between arms means data is held across runs. Windows file-cache growth
does not count. Logged every 5 minutes to `diagnostics/g4-followup/mem-watch.log`.
