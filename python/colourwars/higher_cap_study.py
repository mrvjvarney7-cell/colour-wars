"""Pre-register and run the diagnostic-only 300->1200 resolution study."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

import numpy as np
import torch

from colourwars.board_symmetry import canonical_key
from colourwars.cap_diagnostics import SCHEMA_VERSION as TRACE_SCHEMA, _identity, _sha, _state_key, replay_trace
from colourwars.env import ColourWarsEnv
from colourwars.evaluate import _load_model_state, _play_paired_2p_games_batch_rust
from colourwars.experiment import atomic_json_write
from colourwars.network import ColourWarsNet

STUDY_SCHEMA = "higher-cap-resolution-study-v1"
THRESHOLDS = (300, 400, 500, 600, 800, 1000, 1200)


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_revision(repo: Path):
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def prepare_manifest(historical: Path, candidate_path: Path, opponent_path: Path, out: Path,
                     count: int = 30) -> dict:
    if out.exists(): raise FileExistsError(out)
    data = json.loads(historical.read_text())
    eligible = [o for o in data["openings"] if any(not g["decided"] for g in o["games"])]
    eligible.sort(key=lambda o: int(o["opening_index"]))
    if len(eligible) < count: raise ValueError(f"only {len(eligible)} eligible clusters")
    selected = eligible[:count]
    device = torch.device("cpu")
    cs = _load_model_state(candidate_path, device); os_ = _load_model_state(opponent_path, device)
    repo = Path(__file__).resolve().parents[2]
    manifest = {
        "schema_version": STUDY_SCHEMA, "diagnostic_only": True, "excluded_from_promotion_history": True,
        "selection_rule": "first 30 clusters in ascending historical opening_index where >=1 seat was capped",
        "selection_performed_without_post_300_data": True,
        "historical_source": {"path": str(historical.resolve()), "sha256": _file_hash(historical)},
        "candidate": _identity(candidate_path, cs), "opponent": _identity(opponent_path, os_),
        "configuration": {"num_simulations": 100, "root_noise": False, "temperature": 0,
                          "c_puct": 1.5, "baseline_max_moves": 300,
                          "continuation_max_moves": 1200, "batch_size": 60,
                          "thresholds": list(THRESHOLDS), "backend": "rust"},
        "software": {"git_revision": _git_revision(repo), "trace_schema": TRACE_SCHEMA,
                     "diagnostic_code_sha256": _file_hash(Path(__file__)),
                     "python": __import__("sys").version, "torch": torch.__version__},
        "openings": [{"opening_id": str(o["opening_index"]), "opening_actions": o["opening_actions"],
                      "canonical_key": o.get("canonical_key"),
                      "historical_games": [{k: g[k] for k in ("candidate_seat", "decided", "candidate_score",
                                                                "move_count", "final_key", "reason")}
                                           for g in o["games"]]} for o in selected],
    }
    manifest["manifest_content_hash"] = _sha(manifest)
    atomic_json_write(out, manifest)
    return manifest


def _normal(value):
    return json.loads(json.dumps(value))


def _state_at(actions, ply):
    env = ColourWarsEnv(2)
    for action in actions[:ply]: env = env.step(action)
    return env


def _summarize_game(opening, historical, baseline, long_game):
    opening_actions = opening["opening_actions"]
    baseline_full = opening_actions + baseline["search_moves"]
    long_full = opening_actions + long_game["search_moves"]
    compare_len = min(300, len(baseline_full), len(long_full))
    prefix_match = baseline_full[:compare_len] == long_full[:compare_len]
    historical_match = (baseline["move_count"] == historical["move_count"] and
                        baseline["decided"] == historical["decided"] and
                        _normal(baseline["final_key"]) == _normal(historical["final_key"]))
    trace = replay_trace(opening_actions, long_game["search_moves"])
    moves = trace.pop("moves")
    analysis = trace["analysis"]
    hashes = [m["state_hash"] for m in moves]
    d4 = [m["d4_canonical_state_hash"] for m in moves]
    d4_positions = {}
    for i, h in enumerate(d4, 1): d4_positions.setdefault(h, []).append(i)
    d4_repeats = [xs for xs in d4_positions.values() if len(xs) > 1]
    terminal_ply = long_game["move_count"] if long_game["decided"] else None
    def window(n):
        tail = moves[-n:]
        return {"plies": len(tail), "unique_complete_states": len(set(m["state_hash"] for m in tail)),
                "unique_d4_states": len(set(m["d4_canonical_state_hash"] for m in tail)),
                "ownership_change_rate": sum(m["owner_changes"] > 0 for m in tail)/len(tail),
                "mean_owner_changes": statistics.mean(m["owner_changes"] for m in tail),
                "mean_cascade_waves": statistics.mean(m["cascade_waves"] for m in tail),
                "max_cascade_waves": max(m["cascade_waves"] for m in tail),
                "mean_legal_moves": statistics.mean(m["legal_move_count"] for m in tail),
                "min_legal_moves": min(m["legal_move_count"] for m in tail),
                "max_legal_moves": max(m["legal_move_count"] for m in tail)}
    final_env = _state_at(long_full, len(long_full))
    guard_event = any(m["unstable_cells_after"] for m in moves)
    return {
        "opening_id": opening["opening_id"], "candidate_seat": long_game["candidate_seat"],
        "historical_300_match": historical_match, "baseline_to_long_prefix_match": prefix_match,
        "prefix_compared_plies": compare_len, "unresolved_at_300": terminal_ply is None or terminal_ply > 300,
        "terminal_ply": terminal_ply, "candidate_score": long_game["candidate_score"],
        "unresolved_at_1200": not long_game["decided"],
        "unresolved_at": {str(t): terminal_ply is None or terminal_ply > t for t in THRESHOLDS},
        "active_player_count": len(final_env.active_player_ids()),
        "final_state_hash": _sha(_state_key(final_env.state)),
        "final_d4_state_hash": _sha(canonical_key(final_env.state.board)),
        "windows": {"50": window(50), "100": window(100)},
        "exact_repetition": analysis["exact_repeated_state_count"] > 0,
        "first_repeated_state_ply": analysis["first_repetition_ply"],
        "cycle_gap_counts": analysis["cycle_gap_counts"],
        "d4_equivalent_repetition": bool(d4_repeats),
        "first_d4_repeat_ply": min((xs[1] for xs in d4_repeats), default=None),
        "total_owner_changing_plies": sum(m["owner_changes"] > 0 for m in moves),
        "total_cascade_plies": sum(m["cascade_waves"] > 0 for m in moves),
        "max_cascade_waves": max(m["cascade_waves"] for m in moves),
        "engine_guard_event": guard_event, "abnormal_adjudication": False,
    }


def run_study(manifest_path: Path, out: Path) -> dict:
    if out.exists(): raise FileExistsError(out)
    manifest = json.loads(manifest_path.read_text())
    if manifest["manifest_content_hash"] != _sha({k:v for k,v in manifest.items() if k != "manifest_content_hash"}):
        raise ValueError("manifest content hash mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    candidate = ColourWarsNet().to(device); opponent = ColourWarsNet().to(device)
    candidate.load_state_dict(_load_model_state(manifest["candidate"]["path"], device)); candidate.eval()
    opponent.load_state_dict(_load_model_state(manifest["opponent"]["path"], device)); opponent.eval()
    openings = manifest["openings"]; cfg = manifest["configuration"]
    baseline = _play_paired_2p_games_batch_rust(candidate, opponent, device, 100, openings, 300, 60)
    extended = _play_paired_2p_games_batch_rust(candidate, opponent, device, 100, openings, 1200, 60)
    games = []
    for oi, opening in enumerate(openings):
        for seat in (0, 1):
            games.append(_summarize_game(opening, opening["historical_games"][seat], baseline[oi][seat], extended[oi][seat]))
    survival = []
    for threshold in THRESHOLDS:
        unresolved = [g for g in games if g["unresolved_at"][str(threshold)]]
        clusters = len({g["opening_id"] for g in unresolved})
        survival.append({"ply": threshold, "games_unresolved": len(unresolved),
                         "trajectory_fraction": len(unresolved)/len(games),
                         "clusters_with_at_least_one_unresolved": clusters,
                         "cluster_fraction": clusters/len(openings)})
    result = {"schema_version": STUDY_SCHEMA, "diagnostic_only": True,
              "excluded_from_promotion_history": True, "manifest_path": str(manifest_path.resolve()),
              "manifest_content_hash": manifest["manifest_content_hash"], "identity": manifest,
              "prefix_verification": {"all_historical_300_states_match": all(g["historical_300_match"] for g in games),
                                      "all_baseline_to_extended_prefixes_match": all(g["baseline_to_long_prefix_match"] for g in games),
                                      "mismatches": [{"opening_id":g["opening_id"],"candidate_seat":g["candidate_seat"]}
                                                     for g in games if not (g["historical_300_match"] and g["baseline_to_long_prefix_match"])]},
              "survival": survival, "games": games}
    atomic_json_write(out, result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="cmd",required=True)
    q=sub.add_parser("prepare"); q.add_argument("--historical",type=Path,required=True);q.add_argument("--candidate",type=Path,required=True);q.add_argument("--opponent",type=Path,required=True);q.add_argument("--out",type=Path,required=True)
    q=sub.add_parser("run");q.add_argument("--manifest",type=Path,required=True);q.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.cmd=="prepare": r=prepare_manifest(a.historical,a.candidate,a.opponent,a.out)
    else:r=run_study(a.manifest,a.out)
    printable = r["survival"] if "survival" in r else {"opening_ids":[o["opening_id"] for o in r["openings"]]}
    print(json.dumps(printable, indent=2))
if __name__=="__main__":main()
