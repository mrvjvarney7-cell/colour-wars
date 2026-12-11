# Trustworthy experiment boundary v1

New training runs use `python/colourwars/checkpoints/experiment_v1/` by
default. Historical `best.pt`, `iter_N.pt`, JSONL, and breakdown files remain
legacy artifacts and are not modified by the new store.

## Identities

- `learner_latest`: newest trained learner, updated immediately after a
  candidate checkpoint is validated, whether or not it passes evaluation.
- `evaluation_champion`: opponent used by the paired gate; updated only by a
  healthy successful gate.
- `production`: independently controlled alias. Training never changes it.
- candidate: the immutable model named in the active attempt journal while its
  evaluation/decision is pending.

Aliases are atomic JSON records containing model ID and model-content hash.
Models live at `models/<model_id>.pt` and are never overwritten.

## Invocation

```text
# genuinely new run (fails if this experiment store already has a learner)
python -m colourwars.train ...

# exact continuation
python -m colourwars.train --resume ...

# deliberate branch; aliases such as evaluation_champion are accepted only
# because the operator names them explicitly
python -m colourwars.train --resume-from evaluation_champion ...

# ancestry-unknown root from a historical state_dict
python -m colourwars.train --import-legacy-root colourwars/checkpoints/iter_52.pt ...
```

## Recovery stages

The run journal reserves a monotonically increasing attempt ID before work.
Self-play segments, opening manifests, candidate checkpoints, and evaluation
results are written atomically and reused if the process died after the file
rename but before the journal update.

| Interruption | Restart behavior |
|---|---|
| before/during self-play | load parent learner and regenerate from its saved RNG, unless the completed segment exists |
| after self-play/before training | reuse segment and reconstruct the exact whole-game replay window |
| during/before checkpointed training | reload parent optimizer/model/RNG and repeat deterministic training |
| after candidate save | reuse candidate; do not retrain |
| during evaluation | reuse opening manifest and rerun deterministic evaluation |
| after evaluation | reuse immutable result and apply the decision |
| during champion alias update | atomic alias is old or new; decision is safely reapplied |
| after decision/before log | idempotently reapply alias and append the evaluation ID once |

Evaluation randomness is isolated from learner RNG. Thus uninterrupted and
resumed next-generation self-play start from the same RNG state.

## Gate v1

Each opening is one statistical cluster. Its score is the mean of the two
seat-swapped game scores. A reproducible percentile bootstrap gives a 95%
paired interval. The null is `mean paired score <= 0.50`; promotion requires a
healthy evaluation and lower interval bound greater than `0.50 + configured
practical margin`.

The default maximum cap rate is 35%. This is below every observed iteration
44–51 rate (44.5–59.5%), deliberately making similarly cap-dominated results
inconclusive without dropping games or changing the move cap.
