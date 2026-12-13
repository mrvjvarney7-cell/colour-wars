# G4 follow-up results (12–13 Dec 2026)

Store: `D:/ColourWarsCheckpoints/experiment_cap1200_v2`, namespace `diagnostic-g4-followup`.
Paired 2p eval, Rust backend, cap 1200, deterministic (temperature 0, no root noise).
Score is the first-named model's; CI is the paired percentile bootstrap.

## Free checks (no GPU)

- **Config/code/env diff A0 (E1) vs A1/A2.** Same python 3.12.10, torch 2.13.0+cu126,
  numpy 2.5.2, Windows build. Revisions: E1 `e685425` (dirty), A1 `47502ff` (dirty),
  A2 `c9aa78d` (clean). `train.py` "none" path unchanged apart from bookkeeping.
  Differences besides the mask: data source (objects for E1, packed memmap for A1/A2)
  and code revision. Training is not shown bit-reproducible (E4-REPRO hash differs from
  G3). R0 (E1's config on current code) is the test that settles it — **not yet run**.
- **Eval drift.** A0 re-run reproduced all 200 September games exactly (score, move
  count, final key). No drift.
- **Cap rate.** 2p capped games: G1 data 10/527, G2 7/510, G3 140/12000 (1.17%).
  Capped games are labelled draw (0) for active players, loss (−1) for eliminated ones.
  Falling over generations, so not a cause.
- **Overfitting.** Held-out value MSE E1 0.8323, E2 0.8255, E3 0.8183, E4 0.8273, all
  below training value loss (~0.849 live). No overfitting.

## Eval only

| Match | Games | Score | 95% CI |
|---|---|---|---|
| A0 re-run vs G1 | 200 | 0.4925 | 0.435–0.5525 |
| A1 vs A0 | 600 | 0.426 | 0.392–0.461 |
| A2 vs A0 | 600 | 0.508 | 0.473–0.543 |
| G1 raw policy vs G1@100 sims | 200 | 0.05 | 0.025–0.08 |
| G1@400 vs G1@100 | 200 | 0.935 | 0.90–0.965 |
| G1 vs iter36, fresh openings | 200 | 0.68 | 0.6175–0.74 |
| iter52 vs G1 | 200 | 0.2975 | 0.24–0.355 |

- **H1 (value-loss mask).** Mask at scale 1.0 (A1) harms; scale 0.5 (A2) is level with A0.
  No benefit at either scale. H1 rejected.
- **H2.** 100 sims crushes the raw policy, so the targets contain improvement the
  training loop does not absorb (rule 1: H2 wrong). 400 also crushes 100, a case the
  rules did not cover: higher-sim targets (more sims, reanalyse at higher sims, Gumbel)
  are the strongest lead for the next arm.
- **Lucky peak.** No. G1's margin over iter36 holds on fresh openings (0.68 vs the
  original 0.64), and it beats its predecessor iter52 clearly. Descendants G2 (~0.43)
  and G3 (~0.45) fall below it. G1 is a genuine high point the loop has not improved on.

## Frozen scoring (vs G1; negative = better fit)

Held-out set `diagnostics/exp-2p-6000-g1/heldout-2p-four-models.pt`, 155,301 positions.

| Model | Policy log-loss Δ | Value MSE Δ |
|---|---|---|
| G3 | −0.0122 | −0.0027 |
| E1 (A0) | −0.0095 | +0.0022 |
| E2 | +0.0009 | −0.0046 |
| E3 | −0.0091 | −0.0118 |
| E4 | −0.0122 | +0.0002 |
| A1 | −0.0079 | +0.0022 |
| A2 | −0.0095 | +0.0037 |

Children fit held-out targets better than G1 yet play worse: loss does not predict strength.

## Gate 4b, primary reading: policy absorption (pre-registered in prereg v3, e9e27ba)

Script: `python/colourwars/g4_absorption.py`. Output:
`diagnostics/g4-followup/absorption.json`. G1-source games of the frozen
held-out corpus: 300 games, 43,738 positions. Targets are G1's 100-sim visit
distributions. Game-level paired bootstrap, 2,000 draws, seed 108001.

| Model | Policy CE | f = (CE_G1 − CE) / (CE_G1 − H) | 95% CI |
|---|---|---|---|
| G1 | 2.1117 | — | — |
| E1 (A0) | 2.1184 | −0.029 | −0.034 to −0.024 |
| G3 | 2.1161 | −0.019 | −0.025 to −0.014 |

Target entropy H = 1.882.

**Verdict as pre-registered: NOT ABSORBING** (f < 0 for both children, CIs exclude 0).

**Caveat, not pre-registered and identified after seeing the result:** these
targets come from G1's own search, which starts from G1's own policy, so G1's
raw policy has a home advantage in fitting them. An exploratory run on the other
three sources (`absorption-other-sources-exploratory.json`) reverses the sign:

| Targets from | E1 f | G3 f |
|---|---|---|
| G2 | +0.032 | +0.053 |
| EXP-2P-G1-CHILD | +0.082 | +0.089 |
| EXP-2P-6000-G1 | +0.102 | +0.111 |

All CIs exclude 0. Those sources are G1's descendants and may carry a similar,
smaller bias toward their own lineage. Read together, the data are more
consistent with partial absorption than with none.

**Consequence.** The pre-registered verdict stands as recorded. It is not
acted on alone: P1 is not started until the confirmation matches
(e1raw-vs-g1raw, g3raw-vs-g1raw) are in. If they come out with both ≥ 0.55,
the prereg's "Not absorbing / both ≥ 0.55" row applies (contradiction: no
arm, check the CE design), and the home-advantage confound is the leading
explanation.

## First training run: R0, S1, S2 (judged by prereg v3, e9e27ba)

Trained 13 Dec, 00:41–01:23, in one process with `--low-memory-reads`. Code is
commit 08f4af3. Process memory stayed at 1.38–1.52 GB across all three arms.

| Arm | Seed | Policy loss | Value loss (4-slot) | Adam steps | Runtime |
|---|---|---|---|---|---|
| E1 (Sept) | 103002 | 2.2390 | 0.4243 | 36,472 → 76,184 | 3,649 s |
| R0 | 103002 | 2.2388 | 0.4243 | 36,472 → 76,184 | 866 s |
| S1 | 203001 | 2.2393 | 0.4243 | 76,184 → 115,896* | 635 s |
| S2 | 203002 | 2.2387 | 0.4242 | 115,896 → 155,608* | 614 s |

\* Adam step counter leaked between arms in one process (fixed in 62582b2).
Numerically inert: bias correction is 1.0 in float32 at all of these counts,
and the losses match R0's. It is still a deviation from "exact G1 state" in the
record.

### Matches

| Match | Games | Score | 95% CI | W/D/L |
|---|---|---|---|---|
| R0 vs G1 | 200 | 0.425 | 0.365–0.485 | |
| S1 vs G1 | 200 | 0.41 | 0.345–0.475 | |
| S2 vs G1 | 200 | 0.4125 | 0.3525–0.475 | |
| R0 vs E1 | 600 | 0.463 | 0.425–0.5025 | 267/22/311 |
| R0 vs S1 | 600 | 0.493 | 0.456–0.529 | 286/20/294 |
| R0 vs S2 | 600 | 0.529 | 0.493–0.565 | 309/17/274 |
| S1 vs S2 | 600 | 0.517 | 0.479–0.554 | 306/8/286 |
| E1 raw vs G1 raw (0 sims) | 600 | 0.546 | 0.509–0.583 | 327/1/272 |
| G3 raw vs G1 raw (0 sims) | 600 | 0.577 | 0.54–0.613 | 346/0/254 |

Every 300-opening match had 300 distinct openings.

### Rule 2: seed spread

Seed-match gaps: −0.007, +0.029, +0.017. Per-opening sd 0.314–0.334, so
SE = 0.0188.

- **D = 0.029: SMALL.**
- Noise-only reference at this SE: mean 0.025, 95th percentile 0.045. P(D ≥ 0.029
  with no seed variance) = 0.32.
- σ_gap² = 0.000039, so σ_gap = 0.006 (as defined in the prereg: variance of the
  gap between two seeds).
- **No seed variance is claimed.** D is what eval noise alone would produce.

### Rule 1: does R0 reproduce A0?

1. Config: **pass.**
2. Losses: **pass** (−0.0002 policy, 0.0000 value).
3. Strength: **fail**, so this counts as **DRIFT** as pre-registered.
   - Head to head, R0 vs E1 = 0.463. |gap| 0.037 ≤ D + 0.03 = 0.059: passes.
   - Against G1, R0 is 0.0675 below E1's 0.4925. The limit is max(range of
     R0/S1/S2 = 0.015, 0.06) = 0.06: fails.

The prereg requires both parts. The fail is marginal (0.0675 against 0.06), and
the indirect comparison has SE ≈ 0.045. But all three December seeds sit at
0.41–0.425 against G1, against E1's 0.4925, and the direct match points the same
way (0.463, CI touching 0.5). Read plainly: December's training path produces
models about 0.04–0.07 weaker than September's E1. The alternative is that E1 was
a favourable draw of GPU nondeterminism. With σ_gap ≈ 0.006 that looks unlikely
but cannot be ruled out: R0 vs E1 is 1.85 SE from 0.5.

### Rule 3: A1/A2 verdicts

Literal reading: D is SMALL, and 0.074 > 1.96 · √(SE² + σ_gap²) = 0.039, so
**A1's harm stands** and A2 is null.

**Caveat:** Rule 3 did not anticipate drift. A1 vs A0 compares December-path A1
with September E1, and R0 vs E1 shows that path difference alone is worth about
−0.037. Netting that out leaves about −0.037 for the mask, which is not clearly
non-zero. A1 vs R0 (same path) is the clean test, and it has not been run.
**A1's harm is recorded as standing under the rule, but confounded by drift.**

### Gate 4b: absorption

- Primary (cross-entropy, above): not absorbing, with the home-advantage caveat.
- Confirmation: e = 0.546 (CI 0.509–0.583) and g = 0.577 (CI 0.54–0.613), so
  P = 0.561. Both children's raw policies beat G1's raw policy. Their CIs
  exclude 0.5.
- **No row of the prereg table matches.** It is "not absorbing", with g ≥ 0.55
  but e = 0.546 just under 0.55, and P above 0.45. It is closest to the
  "contradiction" row (no arm, check the CE design). Together with the
  exploratory CE on other sources, the evidence favours partial absorption by the
  policy head, with the children still losing once search is added. That points
  at the value head or its interplay with search, which is V1's territory. This is
  a reading, not a rule outcome.

### Frozen scoring with the seeds (`frozen-scoring-with-seeds.json`)

| Model | Policy log-loss Δ vs G1 | Value MSE Δ vs G1 |
|---|---|---|
| R0 | −0.0101 | +0.0001 |
| S1 | −0.0065 | −0.0047 |
| S2 | −0.0019 | +0.0006 |

The same recipe with three seeds spans 0.008 in policy log-loss and 0.005 in value
MSE. That is as wide as the spread between E1–E4, A1 and A2. Held-out loss
differences of that size are seed noise, not arm effects.

### What the prereg selects next

**Drift row: no new arm. Bisect the drift first** (data path, code revision).
Candidates:
- Code: E1 ran at a dirty `e685425`; R0 runs at 08f4af3.
- Data path: objects for E1, packed file reads for R0. Batches are proven
  identical on a fake segment, and losses match to 0.0002.
- Driver: September's driver is unknown; today's is 610.88.

The cheapest discriminator is a second R0 seed-103002 run. If it lands near E1,
E1 was nondeterminism, not drift. Then A1 vs R0 directly, to settle the mask
without the path confound.

## Drift check (judged by prereg addendum A, b7fe0de)

R0B is R0 repeated: seed 103002, code b7fe0de's tree, packed file reads.
Policy loss 2.2389, value loss 0.4243, Adam 36,472 → 76,184. Hash `56628ccf…`
(R0 was `c73a47d0…`), so training is not bit-reproducible even on the same
code and seed.

| Match | Games | Score | 95% CI | W/D/L |
|---|---|---|---|---|
| R0B vs R0 | 600 | 0.4875 | 0.452–0.523 | 286/13/301 |
| R0B vs G1 | 200 | 0.3325 | 0.28–0.385 | |
| A1 vs R0 | 600 | 0.473 | 0.4375–0.508 | 274/20/306 |
| A2 vs R0 | 600 | 0.504 | 0.468–0.54 | 287/31/282 |

All three 300-opening matches had 300 distinct openings.

**A1 (nondeterminism vs drift): drift stands, as written.** n = 0.0125 ≤ 0.037,
and R0B vs G1 = 0.3325 < 0.4625.

**But R0B undermines the test that produced the drift verdict.** R0 and R0B are
level head to head (0.4875), yet on the same 100 openings against G1 they score
0.425 and 0.3325, a 0.09 swing between near-identical models. Across the four
December runs of the A0 recipe (R0, R0B, S1, S2), scores vs G1 range from 0.3325
to 0.425. That 0.0925 range is wider than the 0.0675 by which R0 fell short of E1.
Had R0B been in Rule 1.3's range, part (b) would have passed. That is
exploratory: the rule fixed the range over R0/S1/S2. **200-game scores against G1
are far noisier between models than their bootstrap CI suggests** (the CI covers
opening sampling, not how the opponent interacts with a particular net). The
only remaining drift evidence is R0 vs E1 = 0.463 (CI 0.425–0.5025), 1.85 SE
from even.

**A2 (mask on the same path): A1 is NULL, A2 is NULL.** A1 vs R0 = 0.473 and
A2 vs R0 = 0.504, and both CIs include 0.5. **A1's harm is withdrawn**, as
addendum A requires. H1 (the value-loss mask) shows no effect in either direction
at this power (detectable effect about ±0.037).

### Where G4 stands

- H1 (mask): no effect detected at either scale on a clean, same-path comparison.
- Seed spread of the A0 recipe: small head to head (σ_gap ≈ 0.006). The vs-G1
  metric, however, swings about 0.09 between near-identical models.
- Drift: stands under the rules, on a single direct match 1.85 SE from even.
- G1 is a genuine peak, not a lucky one. No December child of G1 beats it.
- Search adds a lot (100 ≫ raw, 400 ≫ 100). The children's raw policies beat
  G1's (0.55–0.58), yet with search they lose to G1. That points at the value head
  or its interplay with search (V1), as a reading rather than a rule outcome.

### Bisection is not feasible as specified

The prereg's drift row says bisect the code revision and data path. Neither can
be done cleanly on this machine:
- **Data path:** E1's object-replay path needs about 36 GB of commit for this
  segment. It paged itself to a standstill on this 16 GB machine
  (g4_value_mask.py comment), which is why the pack exists.
- **Code:** E1 ran on a dirty `e685425` whose sweep code was never committed, so
  it cannot be checked out.

## Drift replication (prereg addendum B, 546a4e9)

| Match | Games | Score | 95% CI | W/D/L |
|---|---|---|---|---|
| R0B vs E1 (fresh openings, seed 115001) | 600 | 0.4825 | 0.448–0.5175 | 276/27/297 |
| Pooled R0 + R0B vs E1 | 1,200 | 0.473 | 0.447–0.499 | |

The pooled row uses an opening-level bootstrap: 5,000 draws, seed 116001.

**Verdict as pre-registered: the drift signal did not replicate.** The CI
includes 0.5, so drift is downgraded to **not established**.

As addendum B requires, the pooled estimate is reported: 0.473, with a CI just
excluding 0.5. Read plainly, September's E1 may be slightly stronger than the
December recipe, by about 0.027 head to head. That is too small to block
anything at this power, and too small to explain the stage-1 deltas, which
were null on the same path anyway.

## Not done

- Drift: not established (addendum B). Bisection is no longer required; it is
  also infeasible (see above).
- The next arm (V1 by the gate-4b reading) and the new protocol: awaiting a decision.
- Gate v2 is proposed (`GATE_V2_PROPOSAL.md`, `gate_v2.py`) but not adopted.
