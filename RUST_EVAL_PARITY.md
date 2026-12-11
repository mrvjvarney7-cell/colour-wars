# Rust paired-eval backend: parity evidence

Second, independent parity replication, run 2026-12-11 under cap-1200
semantics on the G3-vs-G1 pair.

## Correction: this was not the first run

This document originally claimed `compare_rust_eval.py` had never been run.
**That was wrong**, and the error is recorded here rather than quietly
edited out, because believing it is what motivated this run in the first
place.

It was run at the iteration-44 backend switch on 2026-08-31/09-01:
`iter_36.pt` (candidate) vs `iter_29.pt` (opponent), 30 openings / 60 games
at `eval_simulations=100`. It did its job and **found a real bug** -
`_play_paired_2p_games_batch_rust` indexed each opening's two seat-games by
arrival order rather than by `candidate_seat`, so in Rust's concurrent
slot-pool execution whichever game finished first could land in either
position, and the comparison script's `zip()` pairing was frequently
comparing python's seat-0 game against rust's seat-1 game. Fixed in
`e685425`. Post-fix: final-position match 58/60 (96.7%), move-count 59/60
(98.3%), decided-vs-capped 59/60 (98.3%), aggregate win-rate delta 0.8%.
Four further search-level diagnostics that session (isolated positions, a
ply-by-ply resync trace across five full games, 120 positions at realistic
batch scale, and the production driver's own per-ply choices) found no bug
in the MCTS port itself.

The switch was then recorded the way this project records measuring-stick
changes: `training_log.jsonl` carries an iteration-44 `harness_boundary`
record with `eval_backend: "rust"` and `elo_chain_reset: true`, noting that
`best.pt` was unchanged across it.

Why the mistake happened, since the pattern matters more than the fact: the
`AGREED_NOT_IMPLEMENTED.md` entry still described the original `maturin
develop` blocker as live and was never updated when the run happened, and
the run left no output artifact in the tree - its evidence lived in a
gitignored `scratch_write_eval_backend_marker.py`, in `e685425`'s commit
message, and in the training log. A stale document plus a missing artifact
was read as proof of a negative. The lesson is the one this file's parent
document already exists to teach: check the log and the git history before
concluding that something never happened.

So the standing of the Rust backend is better than this document first
said: validated in September on 60 games, a real bug found and fixed by
that validation, and now replicated below on the newer models and the
newer cap.

## Why this run was cheap

The blocker the stale entry described - `maturin develop` against a
long-running training process with `colourwars_rs` loaded continuously - was
gone twice over: no training process has been live since September, and no
build was needed at all. The installed extension
(`site-packages/colourwars_rs/colourwars_rs.cp312-win_amd64.pyd`, dated
2026-09-09 19:13) postdates every file in `rust/src` (latest
`pybindings.rs`, 2026-09-09 18:20), so the binary already corresponds to
committed source.

## What was compared

The September run used `iter_36` vs `iter_29` under cap-300 semantics. This
one deliberately picks what that could not cover: the G3 candidate against
the G1 evaluation champion, under the cap-1200 production configuration from
the official `result.json` files - newer models, newer semantics, and the
specific pair whose `do_not_promote` verdict was in question.

```text
python -u -m colourwars.tests.compare_rust_eval \
    --candidate-checkpoint <G3 state_dict> \
    --opponent-checkpoint <G1 state_dict> \
    --openings 10 --eval-simulations 100 --eval-max-moves 1200 \
    --eval-batch-size 64 --seed 42
```

`compare_rust_eval.py` predates the experiment store and expects a bare
`state_dict`, as the legacy `iter_N.pt` files are. Rather than edit the
verification script - the evidence should come from the script as committed,
not from one modified minutes earlier - the two `model_state` dicts were
extracted from their store bundles and checked three ways each: recomputed
`model_content_hash` equals the hash recorded inside the bundle, equals the
hash named in the official `result.json`, and survives the round trip
through the extracted file.

| Model | `generation_label` | `model_content_hash` |
|---|---|---|
| candidate | G3 | `cd31e10aacc2f95565019ae526510d939cffa5cbf983f93b8a12c20edeb993a2` |
| opponent | G1 | `83948ea2deeed12af4a9d51f12ab57a1bb6bfa87b3542e0b4ccf60baf9ee1200` |

So this measures the same weights the official evaluations used, not
lookalikes. Run-log SHA-256:
`a3cbba93fc8094444e3fbe66d7f0b3eeb9d70e891dbe74a61b50bc9823ef9601`.

## Result

```text
=== Rust backend: run A (100 sims/move) ===
  done in 491.6s
[rust A] hard requirements OK: 20 games, correct pairing, scores consistent with decided

=== Rust backend: run B (determinism check) ===
  done in 495.3s
[rust A vs B] determinism OK: two runs with identical inputs produced identical results

=== Rust backend: raw run (board legality check) ===
  done in 495.5s
[rust raw] board legality OK: every returned board is a legal position

=== Python backend (100 sims/move, single-game pure-Python MCTS) ===
  done in 2226.1s
[python A] hard requirements OK: 20 games, correct pairing, scores consistent with decided

Final-position match rate: 19/20 (95.0%)
Move-count match rate: 19/20 (95.0%)
decided-vs-capped agreement rate: 20/20 (100.0%)
Aggregate win_rate: python=35.0% rust=30.0% (delta=5.0%)
```

Every hard requirement passed on both backends: correct opening/seat
pairing, scores consistent with `decided`, every returned board a legal
position, and Rust bit-identical across two runs with identical inputs.

One game of twenty diverged. That is the failure mode the script's own
docstring predicts and declines to treat as a bug: a near-tied PUCT score
flipping on summation-order differences between two independent MCTS
implementations, then cascading into a different game. It sits above the
script's ~90% investigate-below threshold, and the decisive point is that
`decided`-vs-capped agreement was 20/20 - a systematic strength or looping
difference would show up there, and does not. The single 5-point win-rate
delta is that one game (each game is worth 5 points on 20) and it went
against the Rust-measured candidate; one game is not a direction.

## Does this change the G-series verdicts?

No - and while the premise that sent me looking was wrong, the calculation
is still worth having written down.

Take the observed 5% divergence rate at face value and apply it
adversarially: on a 200-game official evaluation that is ~10 games, and if
every one of them flipped from candidate loss to candidate win the paired
mean would rise by `10/200 = 0.05`.

| Official result | paired score | CI lower | worst-case score | worst-case CI lower | gate needs |
|---|---|---|---|---|---|
| G3 promotion | 0.460 | 0.3925 | 0.510 | ~0.44 | lower > 0.50 |
| G3 replication | 0.4325 | 0.3700 | 0.4825 | ~0.42 | lower > 0.50 |

`paired-bootstrap-v1` promotes only when the CI *lower bound* exceeds
`0.50 + practical_margin`, not when the point estimate does. Under the
maximum influence the measured divergence rate allows, both lower bounds
stay far below 0.50. **Both `do_not_promote` decisions are robust to which
backend produced them**, so the G-series negative results are facts about
the models.

## Speed

The motivation for the port was iteration 41's gate taking ~5 hours.

| Games in flight | Rust s/game | Python s/game | Speedup |
|---|---|---|---|
| 4 | 88.0 | 132.0 | 1.5x |
| 20 | 24.6 | 111.3 | 4.5x |
| 40 | 15.3 | - | - |

Rust's per-game cost falls as batch occupancy rises - it batches concurrent
games into each network forward pass, so a small run leaves a 64-wide batch
budget mostly idle and *understates* the backend badly. Python's per-game
cost is roughly flat. A real 200-game evaluation is the regime where the
batching is fully fed, so the production speedup should exceed the 4.5x
measured here.

## The default

Flipped `python` -> `rust` on 2026-12-11, on the user's explicit decision -
the explicit decision `train.py`'s own help text had been waiting for since
August. This aligns the default with what has actually been running since
iteration 44; it changes no already-measured result, and no new
`harness_boundary` marker is needed because the backend switch itself was
already marked at iteration 44.

`evaluate_vs_checkpoint_2p_paired`'s `eval_backend` parameter stays
`"python"`, and the two now differ on purpose: `test_cap1200_regime`
monkeypatches `_play_paired_2p_games`, the python backend function, so
flipping the library default would route tests past their own fixtures.
Every production caller passes the backend explicitly.

The honest limit of the evidence in this document is sample size: 20 games
shows the backends agree to ~95% and constrains a defect to a small effect,
but it is not the 200-opening run the script's docstring describes. Taken
with September's 60 games on a different pair and cap, and with that run
having found and fixed a real bug, the backend is well supported - better
supported than one 20-game run on its own. The 2-opening probe beforehand is
*not* additional evidence: its openings are a prefix of this run's, so its
games are a subset of these 20, not independent of them.
