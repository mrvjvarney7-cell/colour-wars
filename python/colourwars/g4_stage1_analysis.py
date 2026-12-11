"""G4 stage 1 decision: applies the pre-registered rule from G4_PREREGISTRATION.md.

Three things, in the order the pre-registration fixed them:

1. Primary endpoint - the paired score difference of each arm against the A0
   control (the epoch sweep's EXP-G3-E1), both measured against G1 over the
   SAME 100-opening manifest, via a paired percentile bootstrap over
   openings. H1 needs P(A1 - A0 > 0) >= 0.95.
2. Gate health - the arm's own evaluation must be healthy by the existing
   gate (cap rate at or below its ceiling, diversity healthy).
3. Mechanism - live-slot prediction sd at or above G1's, and late-phase
   variance explained at or above G1's. A strength gain without the
   mechanism is reported as UNEXPLAINED and does not trigger stage 2.

The bootstrap resamples opening indices ONCE per draw and scores every arm
on that same resample, which is what makes the comparison paired: the two
arms met the same opponent from the same openings, so the shared
opening-difficulty variance cancels instead of being counted twice.

Run with:
    python -m colourwars.g4_stage1_analysis --root <experiment root>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from colourwars.network import ColourWarsNet

BOOTSTRAP_SAMPLES = 100_000
BOOTSTRAP_SEED = 107999          # the epoch sweep's paired-difference seed
CONFIDENCE = 0.95
P_THRESHOLD = 0.95

# G1's values on the committed held-out corpus, measured 2026-12-11 and
# quoted in G4_PREREGISTRATION.md. The mechanism endpoints are "at least as
# good as G1", so these are thresholds, not decoration.
G1_LIVE_SLOT_SD = 0.3662
G1_LATE_VARIANCE_EXPLAINED = 0.3120

CONTROL_EVAL = ("diagnostic-g3-epoch-sweep", "g3-sweep-e1-vs-g1-common")
ARM_EVALS = {
    "A1": ("diagnostic-g4-value-mask", "g4-a1-vs-g1-common"),
    "A2": ("diagnostic-g4-value-mask", "g4-a2-vs-g1-common"),
}
ARM_MODELS = {"A1": "EXP-G4-A1.pt", "A2": "EXP-G4-A2.pt"}
CORPUS = ("exp-2p-6000-g1", "heldout-2p-four-models.pt")


def paired_opening_scores(result: dict) -> tuple[list, np.ndarray]:
    """One score per opening: the mean of its two seat-swapped games. This is
    the gate's own clustering (see evaluate.py) - an opening, not a game, is
    the independent unit."""
    keys, scores = [], []
    for opening in sorted(result["openings"], key=lambda o: o["opening_index"]):
        games = opening["games"]
        if len(games) != 2:
            raise ValueError(f"opening {opening['opening_index']} has {len(games)} games, expected 2")
        keys.append(tuple(opening["opening_actions"]))
        scores.append(float(np.mean([g["candidate_score"] for g in games])))
    return keys, np.asarray(scores, dtype=np.float64)


def paired_difference(control: np.ndarray, arm: np.ndarray, label: str) -> dict:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(control)
    idx = rng.integers(0, n, size=(BOOTSTRAP_SAMPLES, n))
    # Same resampled openings for both arms on every draw - this is the pairing.
    diffs = arm[idx].mean(axis=1) - control[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [(1 - CONFIDENCE) / 2 * 100, (1 + CONFIDENCE) / 2 * 100])
    return {"comparison": label, "difference": float(arm.mean() - control.mean()),
            "ci95": [float(lo), float(hi)],
            "probability_difference_gt_0": float((diffs > 0).mean()),
            "samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED,
            "control_score": float(control.mean()), "arm_score": float(arm.mean()),
            "openings": n}


def mechanism(root: Path, arm_paths: dict[str, Path]) -> dict:
    """Live-slot prediction spread and late-phase variance explained, on the
    held-out corpus that is never trained on."""
    corpus_path = root / "diagnostics" / CORPUS[0] / CORPUS[1]
    corpus = torch.load(corpus_path, map_location="cpu", weights_only=False)
    states, values, ply_frac = [], [], []
    for src in corpus["sources"]:
        for game in src["games"]:
            for t, ex in enumerate(game):
                states.append(np.asarray(ex.state, dtype=np.float32))
                values.append(np.asarray(ex.value, dtype=np.float32))
                ply_frac.append(t / max(len(game) - 1, 1))
    S = np.stack(states); V = np.stack(values); ply = np.asarray(ply_frac)
    live = [k for k in range(V.shape[1]) if not np.all(V[:, k] == 0)]
    dead = [k for k in range(V.shape[1]) if k not in live]
    late = ply >= 0.66

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {"corpus": str(corpus_path), "positions": int(V.shape[0]),
           "live_slots": live, "dead_slots": dead, "models": {}}
    for label, path in arm_paths.items():
        bundle = torch.load(path, map_location="cpu", weights_only=False)
        net = ColourWarsNet().to(device); net.load_state_dict(bundle["model_state"]); net.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(S), 8192):
                _, v = net(torch.from_numpy(S[i:i + 8192]).to(device))
                preds.append(v.cpu().numpy())
        P = np.concatenate(preds)
        base_all = float((V[:, live] ** 2).mean())
        base_late = float((V[late][:, live] ** 2).mean())
        mse_all = float(((P[:, live] - V[:, live]) ** 2).mean())
        mse_late = float(((P[late][:, live] - V[late][:, live]) ** 2).mean())
        out["models"][label] = {
            "live_slot_prediction_sd": float(P[:, live].std()),
            "dead_slot_prediction_sd": float(P[:, dead].std()) if dead else None,
            "variance_explained_all": 1 - mse_all / base_all,
            "variance_explained_late": 1 - mse_late / base_late,
            "model_content_hash": bundle["model_content_hash"],
        }
    return out


def run(root: Path) -> dict:
    evaluations = root / "evaluations"
    control_path = evaluations / CONTROL_EVAL[0] / CONTROL_EVAL[1] / "result.json"
    control_result = json.loads(control_path.read_text(encoding="utf-8"))
    control_keys, control_scores = paired_opening_scores(control_result)

    arms, comparisons, openings_identical = {}, [], {}
    for arm, (namespace, eval_id) in ARM_EVALS.items():
        path = evaluations / namespace / eval_id / "result.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        keys, scores = paired_opening_scores(result)
        # Without this the "paired" bootstrap would be pairing unrelated
        # openings and the whole comparison would be meaningless.
        openings_identical[arm] = keys == control_keys
        if not openings_identical[arm]:
            raise RuntimeError(f"{arm} was evaluated on a different opening set than the control")
        arms[arm] = {"scores": scores, "result": result}
        comparisons.append(paired_difference(control_scores, scores, f"{arm}-A0"))

    if "A1" in arms and "A2" in arms:
        comparisons.append(paired_difference(arms["A2"]["scores"], arms["A1"]["scores"], "A1-A2"))

    arm_paths = {"G1": root / "models" / "m-5890646ac9cb44fba83042143f536e8b.pt"}
    for arm in arms:
        arm_paths[arm] = root / "diagnostics" / "g4-value-mask" / ARM_MODELS[arm]
    mech = mechanism(root, arm_paths) if arms else {}

    verdict = {}
    for arm in arms:
        primary = next(c for c in comparisons if c["comparison"] == f"{arm}-A0")
        gate = arms[arm]["result"]["gate"]
        m = mech["models"][arm]
        checks = {
            "primary_p_ge_0.95": primary["probability_difference_gt_0"] >= P_THRESHOLD,
            "gate_healthy": gate.get("health_status") == "healthy",
            "mechanism_live_sd_ge_g1": m["live_slot_prediction_sd"] >= G1_LIVE_SLOT_SD,
            "mechanism_late_ve_ge_g1": m["variance_explained_late"] >= G1_LATE_VARIANCE_EXPLAINED,
        }
        if all(checks.values()):
            status = "H1_SUPPORTED"
        elif checks["primary_p_ge_0.95"] and checks["gate_healthy"]:
            status = "UNEXPLAINED_do_not_trigger_stage_2"
        else:
            status = "NO_EFFECT"
        verdict[arm] = {"status": status, "checks": checks,
                        "paired_score_vs_g1": primary["arm_score"]}

    stage2 = (verdict.get("A1", {}).get("status") == "H1_SUPPORTED"
              and verdict.get("A1", {}).get("paired_score_vs_g1", 0) >= 0.50)
    return {"schema_version": 1, "diagnostic_only": True, "promotion_eligible": False,
            "pre_registration": "G4_PREREGISTRATION.md",
            "control": {"evaluation_id": CONTROL_EVAL[1], "model_id": "EXP-G3-E1",
                        "paired_score_vs_g1": float(control_scores.mean()),
                        "openings": len(control_scores)},
            "openings_identical_to_control": openings_identical,
            "comparisons": comparisons, "mechanism": mech, "verdict": verdict,
            "stage_2_triggered": bool(stage2),
            "decision_rule": ("H1 supported iff P(arm-A0>0)>=0.95 AND gate healthy AND live-slot sd "
                              f">= {G1_LIVE_SLOT_SD} AND late variance explained >= "
                              f"{G1_LATE_VARIANCE_EXPLAINED}; stage 2 additionally needs A1's "
                              "absolute paired score vs G1 >= 0.50")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None,
                        help="also write the analysis as JSON here")
    args = parser.parse_args()
    analysis = run(args.root)
    text = json.dumps(analysis, indent=2, default=str)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
