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

## Training pipeline

- **Rust paired-eval backend (`--eval-backend rust`): verification debt.**
  Built and committed 2026-08-31 (6 commits: `game.rs` flat_owners/
  flat_counts extraction, `rust/src/paired_eval.rs` driver + 8 unit tests,
  `pybindings.rs`'s `run_batched_paired_eval_rust`, `evaluate.py`'s
  `board_from_flat`/`_play_paired_2p_games_batch_rust`/`eval_backend` param,
  `train.py`'s `--eval-backend`/`--eval-batch-size` flags, and
  `tests/compare_rust_eval.py` for parity verification). Motivated by
  iteration 41's real gate taking ~5 hours on a step that was never
  Rust-accelerated.

  **Status reconciled 2026-12-11, and the picture is not the one this entry
  used to describe.** The original blocker is gone: the blocker was running
  `maturin develop` against a live long-running training process, and no
  training process has been live since September. But `compare_rust_eval.py`
  **still has not been run for real** - there is no output artifact for it
  anywhere in the tree. Meanwhile all five official cap-1200 evaluations
  (`eval_backend: "rust"` in every `result.json`) were produced by the
  unverified backend, including both G3 `do_not_promote` decisions.

  So the live gap inverted: `--eval-backend` still *defaults* to `python`
  (`train.py:373`), but the results the project is actually reasoning from
  came from `rust`. What exists as evidence is `evaluator_parity.py` /
  `test_evaluator_strict_parity.py`, which proves strict Python/Rust parity
  of the **MCTS evaluator** under fixed network outputs - real, committed,
  green, but not the same claim as end-to-end parity of the paired-eval
  driver. Running `compare_rust_eval.py` is now cheap and unblocked, and it
  is a precondition for trusting the G2/G3 negative results as results about
  the models rather than possibly about the backend.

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

- **G4 design: the training-signal question.** Open, and the main open
  question on this track. G1 has not been beaten by anything: iterations
  41-52 never promoted, G2 never promoted, G3 scored 0.460 with an
  independent replication at 0.433. The `g3_epoch_sweep.py` result is the
  sharp one - 1 epoch 0.493, 2 epochs 0.413, 3 epochs 0.485, 4 epochs 0.383,
  with the paired E1-E4 difference 0.11 at P(>0) = 0.994. Training longer on
  this data reliably produces a weaker model, while the value head moves
  furthest of any parameter group (relative L2 0.86 from G1 after one epoch)
  and disagrees with G1's value sign on 26-34% of 155k held-out positions.
  That is a training-signal shape, not a search shape. **Explicitly not
  agreed to build**: a G4 attempt should be designed around that hypothesis
  with a pre-registered question, the way the cap study was, and should not
  be another run under the G3 recipe. Blocked behind the
  `compare_rust_eval.py` run above, which decides whether these negative
  numbers are about the models at all.

## Front end

- **A4: `?cwn=&mode=analysis`.** Approved design (2026-08-30): existing bare
  `?cwn=` links keep meaning exactly what they mean today (a live,
  continuable position); a new `&mode=analysis` query param opens the same
  position in Analysis mode instead; a new "Share for analysis" action
  alongside the existing Share button generates links with it. Not built -
  the bug-hunt pass moved on to A5/B1 and then the eval-harness
  investigation before reaching this.

- **A5: opening temperature for the browser AI.** Approved design
  (2026-08-30): `js/ai/mcts.js`'s `bestAction()` is deterministic (temperature
  0) by design for play, which is why two identical bots replay an identical
  game. Agreed fix: sample from the visit-count policy for the first several
  plies (same shape as self-play's `temperature_moves`), greedy after -
  explicitly NOT applied in Analysis mode or the eval bar, which must stay
  reproducible. Not built.

- **B1: console warnings on the four screen-render guard functions**
  (`renderBotsScreen`, `renderEngineScreen`, `renderSettingsThemeButtons`,
  `renderSettingsThinkTimeButtons`). Approved scope (2026-08-30): warn on
  these four specifically, skip the ~15 smaller per-button micro-guards
  elsewhere in `ui.js`. Not built.

- **Permanent regression test for the hashchange mid-game guard.** A3
  (2026-08-30) fixed the actual bug and verified it with a real, scripted
  browser check, but that check was a one-off scratch script, not a
  committed fixture - unlike every other guard behaviour in this codebase,
  there's no permanent test that would catch this specific regression
  recurring. Self-flagged in A3's own commit message, not something the user
  asked for directly, but real.
