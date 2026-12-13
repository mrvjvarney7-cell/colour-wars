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

## Not done

- First training run: R0 (reproduce E1), S1, S2 (seed variance). R0 was stopped twice
  by Claude Code's low-memory reaper with no checkpoint; S1/S2 never started. The
  packed states file is 5.0 GB and shuffled reads touch all of it on a 16 GB machine.
- R0/S1/S2 vs G1, r0-vs-a0, the three seed-vs-seed matches, frozen scoring with
  R0/S1/S2, the raw-policy confirmation matches, and the arm the prereg selects.
- R0/S1/S2 were restarted at 00:41 on 13 Dec with `--low-memory-reads`.
- Gate v2 is proposed (`GATE_V2_PROPOSAL.md`, `gate_v2.py`) but not adopted.
