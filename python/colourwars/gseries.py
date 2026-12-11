"""Authoritative configuration and human naming for the trustworthy G series."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from colourwars.experiment import atomic_json_write

G_SERIES_SCHEMA_VERSION = 1
G_SERIES_NAME = "G"


def canonical_json_hash(value: dict[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def generation_label(number: int) -> str:
    if number < 1:
        raise ValueError("G-series generation number must be positive")
    return f"G{number}"


def write_immutable_branch_config(path: Path, config: dict[str, Any]) -> str:
    """Create a branch config exactly once and return its canonical content hash."""
    if path.exists():
        raise FileExistsError(f"immutable G-series configuration already exists: {path}")
    value = dict(config)
    value["configuration_hash"] = canonical_json_hash(value)
    atomic_json_write(path, value)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    claimed = loaded.pop("configuration_hash")
    if canonical_json_hash(loaded) != claimed:
        raise RuntimeError("persisted G-series configuration failed hash validation")
    return claimed


def load_branch_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    claimed = value.pop("configuration_hash")
    if canonical_json_hash(value) != claimed:
        raise ValueError(f"G-series configuration hash mismatch: {path}")
    value["configuration_hash"] = claimed
    return value


def apply_authoritative_config(args, config: dict[str, Any], explicitly_set: set[str]) -> None:
    """Restore branch values and reject conflicting normal-resume CLI values."""
    mappings = {
        "games_per_generation": "games_per_iter",
        "replay_buffer_games": "replay_buffer_games",
        "selfplay_batch_size": "selfplay_batch_size",
        "selfplay_max_moves": "selfplay_max_moves",
        "evaluation_max_moves": "eval_max_moves",
    }
    for stored_key, arg_key in mappings.items():
        expected = config["authoritative_config"][stored_key]
        supplied = getattr(args, arg_key)
        if arg_key in explicitly_set and supplied != expected:
            raise ValueError(
                f"normal resume conflicts with immutable G-series configuration: "
                f"{arg_key}={supplied!r}, required={expected!r}; create an explicit regime branch"
            )
        setattr(args, arg_key, expected)

