# G4 pre-registration: the value-target dilution hypothesis

Written 2026-12-11, **before running anything**, in the same spirit as the
cap-1200 higher-cap study: the question, the arms, the endpoints and the
falsification condition are fixed here first, so a result cannot later be
reinterpreted into a success.

Nothing in this document has been run. No alias moves. Stage 1 is
`diagnostic_only`.

## The observation to be explained

G1 has not been beaten. Iterations 41-52 never promoted, G2 never promoted,
and G3 scored 0.460 (CI `[0.3925, 0.5275]`) with an independent replication
at 0.4325 (CI `[0.3700, 0.4950]`). The epoch sweep then showed training
*monotonically hurts*:

| Arm | Epochs | Paired score vs G1 | 95% CI |
|---|---|---|---|
| E1 | 1 | 0.4925 | `[0.4350, 0.5525]` |
| E2 | 2 | 0.4125 | `[0.3500, 0.4725]` |
| E3 | 3 | 0.4850 | `[0.4225, 0.5450]` |
| E4 | 4 | 0.3825 | `[0.3175, 0.4500]` |

Paired E1−E4 = 0.11 at P(diff > 0) = 0.994; E4−E3 = −0.1025 at
P(diff > 0) = 0.004.

Two facts make this strange rather than merely disappointing.

**The loss barely moves while the weights move a lot.** Across all four
epochs at a constant LR of 0.0007, policy loss goes 2.2390 → 2.2362 and
value loss 0.4243 → 0.4235 - changes of 0.1% and 0.2%. Over the same four
epochs the value head's relative L2 distance from G1 goes 0.861 → 0.958, and
the whole network's 0.439 → 0.524. The optimiser is travelling a long way
along a nearly flat surface.

**Training improves the objective and degrades the player.** On the
committed held-out 2p corpus (`heldout-2p-four-models.pt`, 155,301 positions
from 1,200 games, never trained on), G3 is *better* than G1 at the thing the
loss actually optimises:

| | G1 | G3 |
|---|---|---|
| policy cross-entropy (target entropy 1.8362) | 2.0616 | **2.0495** |
| top-1 action agreement | 0.5193 | **0.5245** |
| value variance explained, live slots | 16.99% | **17.27%** |

A model that fits the held-out targets better, and plays measurably worse.
So the defect is not "it failed to learn". It learned the wrong thing, or
learned it in a way that hurts search.

## Mechanism

`selfplay.py:_records_to_examples` builds every value target as
`rel_value = np.zeros(MAX_PLAYERS)` and then writes only `for k in range(n)`.
With `MAX_PLAYERS = 4` and G3's `player_counts: [2]`, **slots 2 and 3 are
identically zero in every example** - confirmed on all 155,301 held-out
positions, where slots 0 and 1 have variance 1.0000 and slots 2 and 3 have
variance 0.0000 and exactly one distinct value.

`train.py:train_epoch` then computes `value_loss = F.mse_loss(pred_values,
values)` with the default mean reduction, which averages over
`batch x MAX_PLAYERS`. The two dead slots sit in the denominator. So in the
pure-2p regime, **half the value loss is the objective "output zero for two
things that are always zero", at exactly equal weight to the only part that
carries signal.**

This did not matter before G3. The historical mixed regime had a
`position_share` of 20.3% 2p, 36.9% 3p and 42.8% 4p, so about 80% of
positions drove three or four live slots. The dilution arrived with the
move to pure 2p.

The fingerprint is visible in the trained weights. Per-slot prediction
spread on the held-out corpus, against targets with sd 1.0:

| | live slot 0 | live slot 1 | dead slot 2 | dead slot 3 |
|---|---|---|---|---|
| G1 | 0.3662 | 0.3617 | 0.0260 | 0.0236 |
| G3 | 0.3461 | 0.3461 | **0.0002** | **0.0000** |

G3 made its predictions on the two uninformative slots ~100x tighter than
G1's while becoming *less* decisive on the two that matter. It spent value
capacity perfecting zero.

And it shows up where it costs games. Variance explained on live slots, by
game phase:

| Phase | G1 | G3 |
|---|---|---|
| early | +7.0% | +9.0% |
| middle | +12.2% | +12.9% |
| late | **+31.2%** | **+29.4%** |

G3 trades late-game value accuracy for early and middle gains. Late-game
`value_calibration_abs_gap` moves the same way, 0.2308 → 0.2774, and G3's
value sign disagrees with G1's on 33% of held-out positions.

That is the expensive trade, because **in MCTS the value head is what
evaluates every non-terminal leaf and therefore drives the search, while the
policy head only supplies priors.** A flatter, less decisive, late-game-worse
value head produces a flatter search exactly where games are decided - which
is consistent with a model that predicts targets better and plays worse.

## Hypotheses

**H1 (primary).** The unmasked 4-slot value MSE is a real defect in the
pure-2p regime. It halves the effective weight on live value signal and
spends value-head capacity on a constant-zero objective. Removing it will
improve playing strength relative to the identically-trained control, and
will do so *through* the predicted mechanism: less shrinkage on live slots,
and repair of the late-phase regression.

**H2 (rival, explicitly pre-registered).** The value head is incidental and
G1 is simply at the ceiling of what distilling its own 100-simulation search
into itself can achieve, so any further training on self-play-from-G1 data
degrades it. Note what argues against H2 already: the policy targets are not
saturated (cross-entropy 2.06 against a target entropy of 1.84, top-1
agreement only 0.52) and they are not pathologically noisy (mean 12.48
non-zero actions, mean top-action probability 0.39, and not one target in
155,301 has a top action at or below 2 of 100 visits). H2 also does not
predict the early/middle-versus-late asymmetry or the shrinkage. But it is
the hypothesis that survives if H1's arms come back null, and it is written
down here so that outcome counts as information rather than a surprise.

**H3 (held in reserve, not tested here).** Corpus composition: in the
held-out corpus the longest 10% of games hold 39.1% of positions and the
longest 25% hold 68.8% (the pure-2p replay diagnostic put the Gini at 0.627
and the longest 10% at 42.3%). Training is dominated by long grinding games,
whose outcome labels are the least informative. This is the next hypothesis
in line, not part of G4 stage 1 - one change at a time.

## Stage 1: diagnostic ablation on fixed data

No new self-play. All arms train **from G1, on the identical existing G3
replay** - 12,000 games, 2,541,521 positions, all 2-player, generated
entirely by G1 (`source_model_id` is G1 for all 12,000 manifest entries),
segment SHA-256 `df70acfa2220e0ab5d5a9ad0003426787591ad18bab63568478bbac11bde4560`.

Every arm is 1 epoch, batch 64, Adam resumed from **G1's exact optimizer
state**, LR 0.0007, `symmetry_augment: true`, seed 103002 - identical to the
sweep's E1 in every respect except the value-loss treatment. The control has
therefore **already been run**: E1 is the 1-epoch arm, scoring 0.4925.

Writing the value error for one example as `e_k` per slot, with live slots
0..n-1:

| Arm | Value term | Live weight vs control | Dead-slot objective | Status |
|---|---|---|---|---|
| **A0** (control) | `(e0²+e1²+e2²+e3²)/4` | 1x | yes | **already run: 0.4925** |
| **A1** (the fix) | `(e0²+e1²)/2` | 2x | removed | to run |
| **A2** (decomposition) | `(e0²+e1²)/4` | 1x | removed | to run |

Two new arms, because "masking" conflates two changes and the project's own
convention is to separate them:

- **A2 vs A0** isolates the *cost of the dead-slot objective* at unchanged
  live weight. If A2 ≳ A0, competing for value-head capacity was itself
  harmful.
- **A1 vs A2** isolates the *doubling of live value weight*. If A1 > A2, the
  effective weight mattered on top of that.
- **A1 vs A0** is the headline: does the proposed fix beat the control.

## Endpoints and decision rule, fixed in advance

**Primary endpoint.** Paired score difference A1 − A0 against G1 over the
**same 100-opening manifest the sweep used** (`evaluations/
diagnostic-g3-epoch-sweep/g3-sweep-e1-vs-g1-common/openings.json`), scored
under the unchanged production configuration: `paired-2p-hard-cap1200-v2`,
100 simulations, cap 1200, `--eval-backend rust`, 100 openings / 200 games.
Paired percentile bootstrap, 100,000 samples, seed 107999 - the same
machinery and seed as `paired_epoch_differences`.

**H1 is supported only if all three hold:**

1. `P(A1 − A0 > 0) >= 0.95`.
2. A1's evaluation is `healthy` by the existing gate: cap rate at or below
   35%, diversity status healthy.
3. **Both** mechanism predictions move the right way on the held-out corpus:
   live-slot prediction sd at or above G1's 0.366 (de-shrinkage), and
   late-phase variance explained at or above G1's +31.2% (regression
   repaired).

Condition 3 is not decoration. A strength gain without the mechanism is
luck or a confound, and the project has been burnt before by accepting an
outcome whose cause was never established. If 1 and 2 pass but 3 fails, the
result is recorded as **unexplained** and stage 2 does not start.

**Falsification.** If `P(A1 − A0 > 0) < 0.95` and A2 shows no effect either,
H1 is rejected and recorded as rejected. The value-dilution story is then
dead regardless of how good the mechanism argument looks, and H2 and H3
become the live hypotheses in that order.

Stage 1 cannot promote anything. It is `diagnostic_only`, writes under
`diagnostics/g4-value-mask/`, and touches no alias.

## Stage 2: the official G4, conditional only

**Trigger, fixed now:** stage 1 passes all three conditions *and* A1's
absolute paired score against G1 is at or above 0.50.

Then, and only then, an official promotion-eligible G4: a full generation
from G1 - 12,000 games of fresh self-play, cap 1200, 100 simulations, batch
64, masked value loss, **1 epoch** (the sweep's own answer, not 4) - judged
by the unmodified `paired-bootstrap-v1` gate, which promotes only when the
CI lower bound exceeds 0.50. One independent replication before any alias
moves, as with G3.

If stage 1 fails its trigger, there is no G4 generation. That is the point of
staging it: ~3 hours decides whether a full generation is worth running.

## Implementation notes

- **The mask needs no data migration.** Player count is recoverable from the
  stored example: `env.encode_state` writes a one-hot of `num_players` across
  planes `MAX_PLAYERS+2 ..`, which `g3_official.py:nplayers()` already reads.
  So the live-slot mask is derived inside the training loop from the state
  tensor, and every arm runs against the existing replay unchanged.
- **Opt-in, off by default**, matching `--symmetry-augment`,
  `--lr-decay-gamma` and `--eval-backend`: a new
  `--value-loss-mask {none,live}` defaulting to `none`, plus the weighting
  needed to express A2. Nothing changes for any existing invocation.
- **The G-series branch config is immutable**, so recording a new
  authoritative key means G4 is a new branch config, not an edit to G3's.
  `apply_authoritative_config`'s key mapping needs the new field added, or it
  will reject a resume that supplies it.
- **No `harness_boundary` marker is required.** This changes training, not
  evaluation: the gate, the opening manifest, the semantics strings and the
  cap are all untouched, so results stay comparable to G3's across the
  change. The boundary convention exists for measuring-stick changes, and
  this is not one.

## Cost

From measured runtimes: 1 epoch on 2,541,521 examples took 3,648s (~61 min),
and a 200-game cap-1200 evaluation on the Rust backend took 1,182s (~20 min).

| | Train | Eval | Total |
|---|---|---|---|
| A1 | ~61 min | ~20 min | ~1.4 h |
| A2 | ~61 min | ~20 min | ~1.4 h |
| **Stage 1** | | | **~2.8 h** |

Stage 2, if triggered, is a full generation: self-play dominates, so roughly
a day including the replication.

## What this deliberately does not change

The cap stays at 1,200 and the termination and evaluation semantics stay
`hard-ply-safety-cap-v2` / `paired-2p-hard-cap1200-v2`. The gate stays
`paired-bootstrap-v1` with its 35% cap-health ceiling and its CI-lower-bound
rule. The opening sampler, the eval simulation count and the Rust eval
backend stay as they are. G1 remains evaluation champion and
`legacy-iter36-champion-cap300` remains production until a healthy gate says
otherwise.

One hypothesis, one change, one decision rule, written before the run.
