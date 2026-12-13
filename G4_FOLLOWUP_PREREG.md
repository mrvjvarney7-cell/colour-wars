# G4 follow-up: pre-registered decision rules

Version 1 was written 2026-12-13 00:45, while R0 was still training.
Version 2 was revised after review and committed as d97c03c at 00:50 UTC on
13 Dec, before any R0, S1 or S2 checkpoint existed. Version 3 (this file) is a
second review revision, also committed before any R0 checkpoint or any absorption
result existed. Results go in `G4_FOLLOWUP_RESULTS.md`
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

**Seed spread, defined exactly.** σ_gap² = max(0, mean of the three squared
gaps − SE²), with SE from those same matches. σ_gap² estimates the variance of
the head-to-head score gap between two independently seeded models. If σ is the
spread in a single model's strength (on the score scale), σ_gap² ≈ 2σ². Every rule
in this file uses σ_gap as defined here, **not halved and not doubled**.

- **SMALL**: D ≤ 0.04
- **MIDDLE**: 0.04 < D < 0.07
- **LARGE**: D ≥ 0.07

A MIDDLE result is **not** read as evidence of seed variance on its own. It
falls in the noise-only range often enough (7–13%) to buy extra seeds, not to
claim variance. Seed variance is claimed only if σ_gap > 0 and D exceeds the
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

- A1's **harm stands** only if 0.074 > 1.96 · √(SE² + σ_gap²) **and** D is SMALL.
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

### Gate 4b: where absorption fails (no training)

Two readings. **Primary** is the cross-entropy check (no match noise).
**Confirmation** is the raw-policy matches.

**Primary: policy fit to 100-sim targets.** On held-out positions from G1's own
self-play (the G1 source of `heldout-2p-four-models.pt`), compute each net's raw
policy cross-entropy against the 100-sim visit targets: CE_G1 and CE_E1. Also
compute H, the targets' own entropy, which is the floor. Absorption fraction
f = (CE_G1 − CE_E1) / (CE_G1 − H), with a game-level paired bootstrap CI
(2,000 draws, seed 108001). G3's f is reported alongside.
Already known when this was written: on the **pooled** four-source set, E1's
policy CE is 0.0095 lower than G1's and G3's is 0.0122 lower. The G1-source
subset, H and f had not been computed.

- **Absorbing**: f ≥ 0.10 and its CI excludes 0.
- **Not absorbing**: the CI of f includes 0, or f < 0.
- **Weak**: 0 < f < 0.10 with the CI excluding 0.

**Confirmation: raw policy vs raw policy.** e = e1raw-vs-g1raw and
g = g3raw-vs-g1raw, 0 sims both sides. With no search the games are
deterministic given the opening, so each match is sized by **distinct
openings**: 300 per match, deduplicated under D4 by
`_generate_distinct_random_openings`, giving 600 games (two seats per opening).
Each result's `distinct_opening_count` is reported and must equal 300. Below
that, the match is resized, not read. e and g are reported **separately**, with
P = mean(e, g) next to them.

| Primary | e, g | Reading | Next arm |
|---|---|---|---|
| Absorbing | both ≥ 0.55 | The policy head learned; the children still lose with search. The value head or its interplay with search is the bottleneck. | **V1** |
| Absorbing | otherwise | The policy fits better but doesn't play better raw. Policy fit isn't strength here. | **V1**, reported with this caveat |
| Not absorbing | both ≤ 0.45, or P ≤ 0.45 | The policy head isn't taking in the 100-sim targets. | **P1**, then **P2** |
| Not absorbing | both ≥ 0.55 | The readings contradict each other | No arm. Check the CE pipeline first. |
| Weak | any | Partial absorption | No arm. Report, and decide with the seed results in hand. |
| any | e ≥ 0.55, g ≤ 0.45 | One epoch on G3's data from G1 helps; G3's own lineage (G2 as parent, or its extra epochs) doesn't. Points at the G2→G3 step, not at either head. | No head arm. Compare against E2–E4 raw first. |
| any | e ≤ 0.45, g ≥ 0.55 | G3's longer lineage absorbed what one epoch didn't | No head arm. Report it. |

The split rows (the last two) take precedence over the rows above them.

**Arms, defined now:**
- **V1**: the value target becomes 0.5·z + 0.5·q, where z is the game result
  and q is the root value of a 100-sim search. The replay stores only state,
  visit policy and z (`TrainingExample`), so **q has to be computed**: G1
  re-searches every G3 position at 100 sims with eval settings (no root noise),
  and q is the root value for each live slot in the mover-relative convention
  of z. Policy targets are unchanged. Same A0 recipe otherwise. That
  re-search pass is the same machinery T1 needs, at 400 sims.
- **P1**: policy target temperature. Visit targets are sharpened to τ = 0.5
  (counts squared, renormalised). Everything else is the A0 recipe.
- **P2**: policy-loss weight 2.0 with the A0 targets. Run if P1 is null.
- **P-LR** (fallback, only if P1 and P2 are both null): LR 0.00035 for 2 epochs.

**T1 stays a live candidate, not a dead one.** 0.95 for 100 sims over the raw
policy and 0.935 for 400 over 100 say two things at once: the 100-sim targets hold
improvement that training doesn't absorb, *and* much stronger targets exist. T1
is not next under Rule 4a, but it is the designated follow-up once absorption
works (any arm above passes its gate). T1's spec, if run: G1 does the re-search,
at 400 sims with eval-time settings (no root noise, targets = visit counts at
temperature 1). **Value targets stay G3's game outcomes**, so T1 upgrades only the
policy targets and its write-up must say so.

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

## Addendum A: drift check (written 2026-12-13 after the R0/S1/S2 results, before R0B exists)

Rule 1.3 returned drift (narrowly). Before bisecting code and data path, two
cheap runs. These rules were committed before R0B was trained or any of the
matches below were played.

| id | candidate vs opponent | sims | openings | seed |
|---|---|---|---|---|
| r0b-vs-r0 | R0B (R0 repeated: seed 103002, same code and path) vs R0 | 100/100 | 300 | 114001 |
| r0b-vs-g1 | R0B vs G1 | 100/100 | 100 (A0's openings) | 107001 |
| a1-vs-r0 | A1 vs R0 (same December path) | 100/100 | 300 | 114002 |
| a2-vs-r0 | A2 vs R0 | 100/100 | 300 | 114002 |

SE per 600-game match ≈ 0.0188 (Rule 2's measured value). The single-match
95% noise half-width is 1.96 × 0.0188 = 0.037.

**A1. Nondeterminism vs drift.** Let n = |r0b-vs-r0 − 0.5|.
- **n > 0.037, or R0B vs G1 ≥ 0.4625** (within 0.03 of E1's 0.4925): same-seed GPU
  nondeterminism is large enough to explain R0 vs E1. **Drift is not
  established.** The Rule 1.3 drift verdict is withdrawn, and every single-run
  comparison in G4 is treated as needing ≥ 2 runs per recipe.
- **Otherwise: drift stands.** Next is bisecting the code revision and data path
  (object replay vs packed), one factor per run.

**A2. Mask, on the same path.** For each of A1 and A2 against R0:
- **Harm**: CI upper bound < 0.5.
- **Benefit**: CI lower bound > 0.5.
- **Null**: the CI includes 0.5.

These replace the Rule 3 readings for A1/A2, which compared across paths. If A1
is drift-free harm (CI below 0.5 here), A1's harm stands. Otherwise it is
withdrawn.

## Addendum B: replicating the drift signal (written before r0b-vs-a0 is played)

r0b-vs-a0: R0B vs E1, 100/100 sims, 300 openings, seed 115001 (fresh openings).
- **CI upper < 0.5**: E1 is stronger than the December recipe. Drift is replicated.
- **CI includes 0.5**: the drift signal did not replicate. The drift verdict is
  downgraded to "not established", and pooled R0+R0B vs E1 is reported.
- **CI lower > 0.5**: R0B beats E1, so the earlier signal was noise. Drift is withdrawn.
