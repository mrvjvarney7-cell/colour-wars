# Proposal: `paired-bootstrap-v2`, a three-outcome sequential gate

Written 2026-12-12 after G4 stage 1. **Proposal only.** `paired-bootstrap-v1`
remains the gate of record and nothing here changes a promotion decision.
Reference implementation: `python/colourwars/gate_v2.py` (tests in
`tests/test_gate_v2.py`). It is not wired into `train.py` or `evaluate.py`.

## Why v1 is not enough for the questions being asked now

v1 answers one question: is this candidate's 95% CI lower bound above 0.50,
from 200 games? That was the right question for promotion. The project is
now mostly asking a different one: did change X help, hurt or do nothing?
v1 is underpowered for that, and it cannot tell "no effect" apart from
"harm".

Measured on this project's own data (E1, A1, A2 against G1, 100 shared
openings each), to detect a +0.05 effect at 80% power:

| Design | per-opening sd | Games, one-sided 5% | Games, two-sided 5% |
|---|---|---|---|
| Two arms each against G1, shared openings | 0.460 (paired difference) | ~1,050 per arm | ~1,330 per arm |
| Two arms each against G1, independent openings | 0.308 | ~940 per arm | — |
| Arm against control directly | 0.308 | ~470 total | ~600 total |

Different arms' results on the same opening are slightly **negatively**
correlated (−0.13), so sharing openings across arms buys nothing. Direct
arm-vs-control matches are about 2× cheaper, which is why the G4 follow-up
plays A1 and A2 directly against A0.

G4 stage 1 used 200 games per arm against G1, so it could only have detected
an effect of roughly ±0.11. Its A1−A0 = −0.0675 is inside that.

## The rule

1. **Pre-register the effect size** before any game is played. Default
   +0.05 (score 0.55), α = 0.05, β = 0.20.
2. **Unit = opening**: the mean of its two seat-swapped games, as v1 already
   uses.
3. **Two sequential tests on the same stream** (normal-approximation SPRT
   with a pooled variance, no decision before 30 openings):
   - pass: μ = 0.50 against μ = 0.50 + effect
   - harm: μ = 0.50 against μ = 0.50 − effect
4. **Three outcomes**: `PASS`, `HARM` or `INCONCLUSIVE` (both accept the null,
   or the pre-registered cap is reached). Promotion requires `PASS`.
   A null result is reported as `INCONCLUSIVE`, never as a failure.
5. **Hard cap 600 openings (1,200 games)** so a near-0.5 arm cannot run
   indefinitely.
6. **Report separately, never drop:** capped games, and seat-decided openings
   (the same seat won both games). Dropping either filters on the outcome.
7. **Count seed variance.** A training change is judged against a control
   trained alongside it, and at least two seeds of the control set the noise
   floor (see the G4 follow-up's R0/S1/S2).

Simulated (1,000 runs per row, independent seat games, which overstates the
per-opening variance against the real 0.308):

| True score | PASS | HARM | INCONCLUSIVE | Mean games | 90th percentile |
|---|---|---|---|---|---|
| 0.45 | 0.1% | 79.3% | 20.6% | 390 | 738 |
| 0.50 | 5.5% | 5.5% | 89.0% | 428 | 762 |
| 0.55 | 78.8% | 0% | 21.2% | 391 | 772 |
| 0.60 | 98.6% | 0% | 1.4% | 179 | 304 |

That is the pre-registered α and power, at about two-thirds of the games a
fixed-size test needs.

## What adopting it would change

- `evaluate.py` would play openings in blocks (say 50) and stop when the SPRT
  decides, instead of a fixed 100.
- `EVALUATION_SEMANTICS_VERSION` and the gate version string would change,
  so v1 and v2 results are never compared as though they were the same test.
- No past result is rescored. v1 decisions stand.
