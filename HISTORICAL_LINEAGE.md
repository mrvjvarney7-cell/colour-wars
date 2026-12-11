# Historical checkpoint lineage (legacy artifacts)

This note records evidence without changing or re-wrapping any historical
checkpoint. Legacy `iter_N.pt` and `best.pt` files contain weights only, so
their ancestry cannot be cryptographically proven.

## Post-iteration-41 history

```text
iter_36
 ├─ iter_41 → iter_42 → iter_43
 └─ iter_44 → iter_45 → … → iter_51 → iter_52
```

- **Known:** `best.pt` and `iter_36.pt` contain identical model tensors.
- **Known:** the console log records `Resuming from ...best.pt` before the
  process that began iteration 44, together with a fresh replay prefill.
- **Known:** iterations 41–43 and 44–51 were not promoted.
- **Known:** `iter_52.pt` exists without a corresponding completed training-log
  or evaluation-breakdown entry.
- **Inferred:** iterations 41→42→43 form one uninterrupted in-memory learner
  lineage from iteration 36.
- **Inferred:** iteration 44 restarted from iteration 36 rather than iteration
  43; iterations 44→52 form the later in-memory learner lineage.
- **Unknown:** exact parentage cannot be proved from the legacy checkpoint
  contents because they carry no parent IDs, hashes, optimizer/replay/RNG state,
  or commands.

New-format descendants may import a historical checkpoint as the root of a new
run. Such imports are permanently marked `legacy-import` with unknown parent
lineage; the experiment store never invents a parent relationship.
