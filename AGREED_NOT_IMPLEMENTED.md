# Agreed, not implemented

Things discussed and agreed in conversation with Claude Code that never
landed in code (or landed but never took effect on the live training
process). Started 2026-08-31 after the eval-harness investigation found the
same pattern at least four separate times - a recommendation gets agreed on,
the conversation moves on, and nothing distinguishes "decided against" from
"just forgotten" without a document like this one.

Update this file whenever an item here actually ships (move it out, or mark
it done with the commit) or whenever a new open item is agreed but not yet
built. Keep entries short - the surrounding commit/conversation history is
the record of *why*, this file is just the record of *what's outstanding*.

Last reconciled against the tree 2026-12-11.

A reconciliation pass is only as good as its sources. The 2026-12-11 pass
got the Rust paired-eval entry wrong by trusting this file's own stale
text over `training_log.jsonl` and `git log`, which both recorded what had
actually happened. When an entry here disagrees with the log or the commit
history, the log and the history win.

## Training pipeline

- ~~**Rust paired-eval backend (`--eval-backend rust`).**~~ **DONE - and
  this entry was itself the problem.** Built 2026-08-31. Validated 2026-09-01
  and switched into use at iteration 44; default flipped to `rust`
  2026-12-11. Full evidence in `RUST_EVAL_PARITY.md`.

  **Correction (2026-12-11).** On 2026-12-11 this entry was read as saying
  the verification run had never happened, and a replication was run on that
  basis. The premise was false. `compare_rust_eval.py` was run on
  2026-08-31/09-01 (30 openings / 60 games, `iter_36` vs `iter_29`), it
  **found a real bug** - the seat-ordering defect in
  `_play_paired_2p_games_batch_rust`, fixed in `e685425` - and scored 58/60
  final-position / 59/60 decided-vs-capped with a 0.8% win-rate delta after
  the fix. The switch was marked properly: `training_log.jsonl` carries an
  iteration-44 `harness_boundary` with `eval_backend: "rust"` and
  `elo_chain_reset: true`.

  This entry never recorded any of that. It kept describing the `maturin
  develop` blocker as live, months after the work it was blocking had been
  done, which is the exact failure this document exists to prevent - just
  pointing the other way than expected. The usual failure is a decision
  silently not done; this was a decision silently *done*, with the record
  left stale. Worth noting that the stale text was convincing precisely
  because it was detailed and cautious.

  The replication it provoked is not wasted - it covers the newer models and
  cap-1200 semantics that the September run could not (G3 vs G1, 20 games:
  all hard requirements pass, Rust bit-identical across identical runs,
  19/20 final-position, 20/20 decided-vs-capped). And it answered the
  question that mattered: applying its 5% divergence rate adversarially to a
  200-game evaluation moves the paired mean by at most 0.05, leaving both G3
  CI lower bounds (0.3925, 0.3700) far below the 0.50 the gate requires, so
  **both `do_not_promote` decisions are robust to which backend produced
  them.**

  The default now matches four months of practice rather than contradicting
  it. No new boundary marker: the backend change itself was already marked at
  iteration 44. `evaluate_vs_checkpoint_2p_paired`'s own `eval_backend`
  parameter stays `"python"` on purpose - `test_cap1200_regime` monkeypatches
  `_play_paired_2p_games`, so flipping the library default would route tests
  past their own fixtures.

- ~~**`--eval-max-moves` raise.**~~ **DONE (2026-09-09)**, by the
  cap-1200 boundary rather than by a bare default bump. Held deliberately at
  300 through August - draws were pinned at exactly the cap in 100% of the
  sample, so raising it in isolation would not have changed an observed
  outcome, and holding it constant kept the opening-sampler before/after
  comparison clean. The pre-registered `higher_cap_study.py` then supplied
  the evidence to move it: 37 of 39 trajectories unresolved at 300
  terminated naturally by 1,200. Now 1,200 under
  `paired-2p-hard-cap1200-v2`; see `CAP1200_BOUNDARY.md`.

- ~~**`--eval-simulations` default changed but never took effect.**~~ **DONE
  (2026-08-31).** Pinned explicitly to 100 on the iteration-41 restart
  command line (not left to the on-disk default, per the lesson of this
  exact item) - see the `harness_boundary` marker in `training_log.jsonl`
  and the restart command in this session's own transcript.

- ~~**Round-robin sanity check (iter_36 vs iter_29, iter_36 vs iter_26).**~~
  **CLOSED 2026-12-11 - superseded, will not be run.** Deprioritised during
  the iterations-37-40 investigation, then superseded twice over: first by
  the opening-sampler collapse (it would have re-measured the same handful
  of scenarios), and now by the cap-1200 boundary. Every checkpoint it named
  is a cap-300 artifact, so a round robin among them could not be compared
  against anything produced under current semantics. The question it was
  meant to answer - is the Elo chain real - is better served by evaluations
  under one regime than by re-measuring the old one.

- ~~**Opening-sampler fix**~~ **DONE (2026-08-31).** Validation test confirmed
  uniform-random openings hold their diversity through move 20-50 (89-93
  distinct of ~90-100, largest group never exceeding 2) where the old
  policy-sampled openings collapsed (8-26 distinct, groups up to 54). Built
  across four commits: `5d7880d` (`board_symmetry.py` D4 canonicalisation),
  `86d776e` (uniform-random generator + generation-time dedup, replacing the
  MCTS sampler), `f519881` (played-game distinctness invariant - raises
  rather than returning a win rate if distinctness at move 20 or at final
  position falls below 50%), `67019be` (logs the new metrics in `train.py`),
  `b451add` (asserts `canonical_key`/`distinct_opening_count` survive the
  `write_eval_breakdown` write). `opening_temperature` stays in
  `evaluate_vs_checkpoint_2p_paired`'s signature but is unused - kept so
  `train.py`'s call site didn't need touching. Side finding: this does NOT
  fix the stalemate/dropout problem - see the no-progress draw rule below.

- ~~**No-progress draw rule**~~ (a chess-fifty-move-style draw after N plies
  with no cell changing owner). **CLOSED 2026-09-09 - the evidence said it
  was not needed.** It was the leading hypothesis for the 100%-pinned-at-cap
  stalemate pattern, and was correctly never built on that hypothesis alone.
  `higher_cap_study.py` then looked for the cycles such a rule would catch
  and found none: no exact or D4-equivalent repetition anywhere in the
  sample. The games were long, not cyclic. Raising the cap to 1,200 dropped
  the cap rate from 44.5-59.5% (iterations 44-51) to 1.5-4.5% across the
  G-series evaluations, which is the outcome the draw rule was wanted for.
  Recorded here as a decided "no", not a forgotten "maybe".

- ~~**Elo chain marker / reset for the opening-sampler fix.**~~ **DONE
  (2026-08-31).** One `harness_boundary` marker written to
  `training_log.jsonl` at iteration 41, naming all three simultaneous
  changes (eval sims, opening sampler, iteration-41 training changes) in a
  single record, using the same `elo_chain_reset: true` mechanism as the
  iteration-26 rebaseline - `compute_promoted_elo_chain` and
  `find_elo_chain_reset_iteration` already handle it generically.
  Deliberately does NOT set `new_best_checkpoint` (best.pt itself is
  unchanged, still `iter_36.pt` - only the measuring stick and training
  recipe change), which required fixing `derive_version_info` in
  `export_weights.py`: its `best.pt` branch previously treated any
  `elo_chain_reset` record as "this is the new best.pt", which would have
  misattributed best.pt's identity to a marker that never touched it; its
  per-checkpoint branch took the FIRST record matching an iteration number,
  which would have let this marker (written before iteration 41's real
  eval record, sharing its iteration number) shadow the real result once
  `iter_41.pt` exists. Both fixed and tested (`test_elo_chain_markers.py`).

- ~~**Iteration-41 training changes: symmetry augmentation + LR decay.**~~
  **DONE (2026-08-31).** Neither existed anywhere in the codebase when
  checked - built from scratch rather than assumed. `transform_state`/
  `transform_policy` in `board_symmetry.py` apply a D4 symmetry to a
  training example's state tensor and policy vector respectively, sharing
  the same underlying index map `canonical_key` uses (so the two transforms
  can't silently disagree about what a given symmetry means - verified
  against every cell x symmetry combination on a 7x7 board).
  `ReplayDataset(symmetry_augment=True)` applies one uniformly random
  symmetry per example per access; opt-in via `--symmetry-augment`, off by
  default. `lr_for_iteration` computes LR as a pure function of the global
  iteration number (not a stateful scheduler, which would silently reset
  to `base_lr` on every process restart - this run has restarted many
  times); wired via `--lr-decay-gamma`/`--lr-decay-every`/
  `--lr-decay-start-iteration`, gamma defaults to 1.0 (off) so it's opt-in
  too. The iteration-41 restart used gamma=0.7, every=10,
  start_iteration=41 - a 30% cut every 10 iterations from this boundary,
  a judgment call (not user-specified numbers) flagged as such when made.

- **G4 design: the training-signal question.** **Designed 2026-12-11, not yet
  run** - see `G4_PREREGISTRATION.md` for the pre-registered arms, endpoints
  and falsification condition. Still the main open question on this track.

  The shape of the problem, restated now that it has been measured: G1 has
  not been beaten by anything (iterations 41-52, G2, and G3 at 0.460 with a
  0.4325 replication), and the epoch sweep shows training monotonically hurts
  (1 epoch 0.4925, 4 epochs 0.3825, paired difference 0.11 at P=0.994). The
  loss barely moves across those four epochs - policy 2.2390 to 2.2362, value
  0.4243 to 0.4235 - while the value head travels from relative L2 0.861 to
  0.958 away from G1. And on the held-out corpus G3 is *better* than G1 at
  the objective (policy cross-entropy 2.0495 vs 2.0616, top-1 0.5245 vs
  0.5193) while playing worse.

  The mechanism identified: `_records_to_examples` writes value targets only
  for `range(n)` of `MAX_PLAYERS=4` slots, so in the pure-2p regime slots 2
  and 3 are identically zero in every example (confirmed on all 155,301
  held-out positions), while `train_epoch`'s `F.mse_loss` averages over all
  four. Half the value loss is the objective "output zero for two things that
  are always zero". The historical mixed regime had 80% of positions driving
  three or four live slots, so this arrived with the move to pure 2p. The
  fingerprint is in the weights: G3's predictions on the two dead slots are
  ~100x tighter than G1's (sd 0.0002 vs 0.0260) while its live-slot spread
  shrank (0.346 vs 0.366), and its late-phase variance explained regressed
  (+29.4% vs G1's +31.2%) - which is where it costs games, because the value
  head drives MCTS leaf evaluation while the policy head only supplies
  priors.

  Pre-registered as a staged test rather than a full generation: stage 1 is
  a ~2.8h diagnostic ablation from G1 on the *existing* G3 replay, whose
  control arm (the sweep's E1) is already run, with a dead-slot-removal arm
  and a weight-doubling arm separated so the two effects cannot be
  conflated. Stage 2 - an official G4 generation - happens only if stage 1
  clears P(A1-A0>0) >= 0.95, a healthy gate, *and* both mechanism
  predictions. A strength gain without the mechanism is recorded as
  unexplained and does not trigger stage 2.

  Rival hypotheses are written down too, so a null result is information:
  H2, that G1 is simply at the ceiling of distilling its own 100-simulation
  search into itself; and H3, corpus composition, where the longest 10% of
  games hold 39.1% of positions.

## Front end

- ~~**A4: `?cwn=&mode=analysis`.**~~ **DONE (2026-12-11).** Existing bare
  `?cwn=` links keep meaning exactly what they meant before - a live,
  continuable position - and so does any link carrying a `mode` value this
  build doesn't recognise, which is the case the routing test's
  `cwn-mode-unknown` scenario exists to pin: links already sitting in
  people's messages must not change behaviour. `&mode=analysis` opens the
  same position in Analysis instead, via a new `loadPositionForAnalysis()`
  split out of `openAnalysis()` so the link and the menu action reach one
  shared implementation rather than two copies of the same assignments. New
  "Share for analysis" button alongside Share, generating the link through a
  shared `shareLinkForCurrentPosition(mode)` so the two buttons cannot
  encode the same board differently. Covered at both ends: generation in
  `run_browser_cwn_share_test.py` (exact equality against the plain link
  plus `&mode=analysis`), reception in `run_browser_routing_test.py` (three
  new scenarios).

- ~~**A5: opening temperature for the browser AI.**~~ **DONE (2026-12-11).**
  `MCTS.sampleActionByVisits()` samples a child in proportion to its visit
  counts; `maybePlayAiTurn()` uses it for the first
  `AI_OPENING_TEMPERATURE_PLIES` (10, matching selfplay.py's
  `temperature_moves`) plies of a live game and `bestAction()` after. Kept a
  separate function rather than a `temperature` argument on `bestAction()`,
  so the reproducible path has no way to express randomness at all -
  Analysis mode, the eval bar and Game Review are untouched and still
  deterministic. The cost is real and was accepted rather than designed
  around: inside those plies the AI can draw a move the search only glanced
  at, so it plays slightly below its own strength in the opening. Covered by
  `run_browser_ai_opening_temperature_test.py`, whose live-play half pins
  `Math.random` to opposite extremes across two page loads and asserts the
  AI's first move differs - which is only possible if sampling is really in
  effect, since the search itself is deterministic.

- ~~**B1: console warnings on the four screen-render guard functions.**~~
  **DONE (2026-12-11), and it was three functions, not four.**
  `renderBotsScreen`, `renderSettingsThemeButtons` and
  `renderSettingsThinkTimeButtons` now warn through a shared
  `warnMissingScreenElement()` naming the element and pointing at
  `regen_browser_fixtures.py`, since a stale fixture or cached page is what
  actually causes this. The fourth name in the original scope,
  `renderEngineScreen`, does not exist and never did - the About screen is
  static markup with no render step, so there is no guard there to warn
  from. The ~15 smaller per-button guards stay silent as agreed.

- ~~**Permanent regression test for the hashchange mid-game guard.**~~
  **DONE (2026-12-11).** A3 (2026-08-30) fixed the bug and verified it with
  a real scripted browser check, but that check was a throwaway script, so
  nothing committed would have caught a regression. Now the `midgame-guard`
  scenario in `run_browser_routing_test.py`: with a game in progress and
  `confirm` declining, a bare hash write must keep the board AND restore
  `#/game` having asked exactly once (the corrective write must not
  re-prompt); then, accepting from the same state, the navigation must
  actually happen - so a guard that simply blocked everything fails the
  second half. Verified to fail by reverting the guard before committing it.

## Verification note

Every item marked DONE on 2026-12-11 was checked by breaking the behaviour
on purpose and confirming the new test went red, then restoring. A test
that has never failed is not yet known to test anything - and this file
exists because of a pattern of things being believed done without that
check.
