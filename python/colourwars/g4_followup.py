"""G4 follow-up: is the A0 control reproducible on today's code, and how big
is seed variance?

Stage 1 compared A1/A2, trained 2026-12-11/12 from the packed replay, against
A0 = EXP-G3-E1, trained 2026-09-11 from the object replay at a revision whose
sweep code was not committed at the time. Both arms came in below A0
(A1-A0 = -0.0675, A2-A0 = -0.0775). Before that is read as "masking hurts",
two things have to be ruled out:

    R0   mask none, seed 103002   E1's exact recipe on today's code and data
                                  path. Bit-identical to E1 settles that the
                                  mask was the only difference. Otherwise its
                                  score against G1 and A0 measures drift.
    S1   mask none, seed 203001   fresh seed, so the spread of R0/S1/S2 is the
    S2   mask none, seed 203002   seed variance any one-arm comparison carries.

Same harness as stage 1 (g4_value_mask.run), so this is the same training
path, not a copy of it. Diagnostic only; touches no alias.

Run with:
    python -m colourwars.g4_followup --root <experiment root> [--arm R0|S1|S2|all]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from colourwars import g4_value_mask

NAMESPACE = "g4-followup"
ARMS = (
    {"label": "EXP-G4-R0", "arm": "R0", "value_loss_mask": "none", "value_loss_scale": 1.0,
     "seed": g4_value_mask.SEED,
     "intent": "reproduce the A0 control (EXP-G3-E1) on current code and the packed replay"},
    {"label": "EXP-G4-S1", "arm": "S1", "value_loss_mask": "none", "value_loss_scale": 1.0,
     "seed": 203001, "intent": "A0 recipe, fresh seed: seed variance"},
    {"label": "EXP-G4-S2", "arm": "S2", "value_loss_mask": "none", "value_loss_scale": 1.0,
     "seed": 203002, "intent": "A0 recipe, fresh seed: seed variance"},
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--skip-segment-hash", action="store_true")
    parser.add_argument("--pack-dir", type=Path, default=None)
    parser.add_argument("--arm", default="all", choices=[a["arm"] for a in ARMS] + ["all"])
    parser.add_argument("--low-memory-reads", action="store_true",
                        help="read packed rows with seek+read instead of the memmap; same bytes, "
                             "but pages stay in the OS file cache rather than this process")
    args = parser.parse_args()
    result = g4_value_mask.run(
        args.root, verify_segment_hash=not args.skip_segment_hash, arm_filter=args.arm,
        pack_dir=args.pack_dir, arms=ARMS, namespace=NAMESPACE,
        read_mode="file" if args.low_memory_reads else "mmap",
        purpose="G4 follow-up: A0 reproducibility and seed variance (see module docstring)",
        hypothesis=("the stage-1 deficit of A1/A2 against A0 is drift between the September and "
                    "December training paths, or seed noise, rather than an effect of masking"))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
