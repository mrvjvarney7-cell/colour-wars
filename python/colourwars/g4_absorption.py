"""Gate 4b primary reading (G4_FOLLOWUP_PREREG.md): does training absorb the
100-sim policy targets?

On the G1-source games of the frozen held-out corpus (G1's own self-play, so
the targets are G1's 100-sim visit distributions), compute each net's raw
policy cross-entropy against those targets, and the targets' own entropy H
(the floor). Absorption fraction for a child:

    f = (CE_G1 - CE_child) / (CE_G1 - H)

with a game-level paired bootstrap (2,000 draws, seed 108001), as the
prereg fixes.

    python -m colourwars.g4_absorption --root <experiment root> [--out file.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from colourwars.g4_frozen_scoring import (BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, CORPUS,
                                          default_models, per_position)

SOURCE_LABEL = "G1"
CHILDREN = ("A0=E1", "G3")


def run(root: Path) -> dict:
    corpus_path = root / "diagnostics" / CORPUS[0] / CORPUS[1]
    corpus = torch.load(corpus_path, map_location="cpu", weights_only=False)
    src = next(s for s in corpus["sources"] if s["generation_label"] == SOURCE_LABEL)
    S, P, V, gl = [], [], [], []
    for gi, game in enumerate(src["games"]):
        for ex in game:
            S.append(np.asarray(ex.state, dtype=np.float32))
            P.append(np.asarray(ex.policy, dtype=np.float32))
            V.append(np.asarray(ex.value, dtype=np.float32))
            gl.append(gi)
    n = len(src["games"])
    del corpus, src
    S, P, V, g = np.stack(S), np.stack(P), np.stack(V), np.asarray(gl)
    live = [j for j in range(V.shape[1]) if not np.all(V[:, j] == 0)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.where(P > 0, P * np.log(P), 0.0).sum(axis=1)
    models = default_models(root)
    labels = ["G1", *CHILDREN]
    counts = np.bincount(g, minlength=n).astype(np.float64)
    per_game = {"H": np.bincount(g, H, n)}
    hashes = {}
    for label in labels:
        ce, _, h = per_position(models[label], S, P, V, live, device)
        per_game[label] = np.bincount(g, ce, n); hashes[label] = h

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, n, size=(BOOTSTRAP_SAMPLES, n))
    w = np.stack([np.bincount(d, minlength=n) for d in draws]).astype(np.float64)
    denom = w @ counts
    point = {key: float(v.sum() / counts.sum()) for key, v in per_game.items()}
    boot = {key: (w @ v) / denom for key, v in per_game.items()}

    def ci(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    out = {"schema_version": 1, "diagnostic_only": True, "corpus": str(corpus_path),
           "source": SOURCE_LABEL, "games": int(n), "positions": int(len(S)),
           "bootstrap": {"unit": "game", "samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED},
           "target_entropy_H": {"mean": point["H"], "ci95": ci(boot["H"])},
           "policy_ce": {lab: {"mean": point[lab], "ci95": ci(boot[lab]),
                               "model_content_hash": hashes[lab]} for lab in labels},
           "absorption": {}}
    gap = point["G1"] - point["H"]
    for child in CHILDREN:
        f = (boot["G1"] - boot[child]) / (boot["G1"] - boot["H"])
        lo, hi = ci(f)
        fp = (point["G1"] - point[child]) / gap
        verdict = ("absorbing" if fp >= 0.10 and lo > 0 else
                   "not absorbing" if lo <= 0 or fp < 0 else "weak")
        out["absorption"][child] = {"ce_reduction": point["G1"] - point[child],
                                    "f": fp, "f_ci95": [lo, hi], "verdict": verdict}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    text = json.dumps(run(a.root), indent=2)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
