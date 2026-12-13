"""G4 drift check: how far does GPU nondeterminism alone move the A0 recipe?

R0 (seed 103002, today's code) reproduced E1's config and losses but not its
strength (prereg v3 Rule 1.3: drift). Before bisecting code and data path,
rule out the cheap explanation:

    R0B  mask none, seed 103002   R0 again, same seed, same code, same data
                                  path. Any strength gap R0B vs R0 is GPU
                                  nondeterminism, nothing else.

Rules for reading it are in G4_FOLLOWUP_PREREG.md, addendum A. Diagnostic
only; touches no alias.

    python -m colourwars.g4_drift --root <experiment root> --skip-segment-hash --low-memory-reads
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from colourwars import g4_value_mask

NAMESPACE = "g4-drift"
ARMS = (
    {"label": "EXP-G4-R0B", "arm": "R0B", "value_loss_mask": "none", "value_loss_scale": 1.0,
     "seed": g4_value_mask.SEED,
     "intent": "repeat R0 exactly: measure same-seed GPU nondeterminism"},
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--skip-segment-hash", action="store_true")
    parser.add_argument("--pack-dir", type=Path, default=None)
    parser.add_argument("--low-memory-reads", action="store_true")
    args = parser.parse_args()
    result = g4_value_mask.run(
        args.root, verify_segment_hash=not args.skip_segment_hash, arm_filter="all",
        pack_dir=args.pack_dir, arms=ARMS, namespace=NAMESPACE,
        read_mode="file" if args.low_memory_reads else "mmap",
        purpose="G4 drift check: same-seed repeat of R0 (see module docstring)",
        hypothesis=("R0's shortfall against E1 is GPU nondeterminism within one recipe, "
                    "not drift between the September and December training paths"))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
