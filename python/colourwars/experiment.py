"""Versioned, restart-safe experiment artifacts for Colour Wars.

Schema v2 stores explicit active/training termination regimes and deliberately stores the replay manifest in each learner
checkpoint.  This is less space-efficient than a content-addressed segment
store, but makes a checkpoint self-contained and gives exact restart semantics.
Historical weight-only ``*.pt`` files are read through ``load_legacy_weights``;
they are never modified or assigned invented ancestry.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
import uuid
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

from colourwars.regime import (
    CHECKPOINT_SCHEMA_VERSION, GAME_TERMINATION_SEMANTICS, TRAINING_REGIME_VERSION,
)

ALIAS_SCHEMA_VERSION = 1
RUN_STATE_SCHEMA_VERSION = 1
MODEL_ROLES = ("learner_latest", "evaluation_champion", "production")


def model_content_hash(state_dict: dict[str, torch.Tensor]) -> str:
    """Stable SHA-256 over tensor names, dtypes, shapes and raw CPU bytes."""
    h = hashlib.sha256()
    for name in sorted(state_dict):
        value = state_dict[name]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"state_dict[{name!r}] is not a tensor")
        tensor = value.detach().cpu().contiguous()
        h.update(name.encode("utf-8") + b"\0")
        h.update(str(tensor.dtype).encode("ascii") + b"\0")
        h.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode("ascii") + b"\0")
        h.update(tensor.numpy().tobytes(order="C"))
    return h.hexdigest()


def _update_stable_hash(h, value) -> None:
    if isinstance(value, torch.Tensor):
        t=value.detach().cpu().contiguous(); h.update(b"tensor\0"+str(t.dtype).encode()+b"\0")
        h.update(json.dumps(list(t.shape)).encode()+b"\0"+t.numpy().tobytes())
    elif isinstance(value, np.ndarray):
        a=np.ascontiguousarray(value); h.update(b"ndarray\0"+str(a.dtype).encode()+b"\0")
        h.update(json.dumps(list(a.shape)).encode()+b"\0"+a.tobytes())
    elif isinstance(value, dict):
        h.update(b"dict\0")
        for key in sorted(value, key=lambda x: repr(x)):
            _update_stable_hash(h,key); _update_stable_hash(h,value[key])
    elif isinstance(value, (list,tuple)):
        h.update(b"list\0" if isinstance(value,list) else b"tuple\0")
        for item in value:_update_stable_hash(h,item)
    elif isinstance(value, float): h.update(b"float\0"+struct.pack("!d",value))
    elif isinstance(value, (str,int,bool)) or value is None:
        h.update(type(value).__name__.encode()+b"\0"+repr(value).encode()+b"\0")
    else:
        raise TypeError(f"unsupported checkpoint hash value {type(value).__name__}")


def checkpoint_content_hash(bundle: dict[str, Any]) -> str:
    value={k:v for k,v in bundle.items() if k!="checkpoint_content_hash"}
    h=hashlib.sha256(); _update_stable_hash(h,value); return h.hexdigest()


def capture_rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": None,
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["torch_cuda"]])


def _git_revision(root: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True,
            capture_output=True, text=True, timeout=5,
        ).stdout.strip() or None
    except Exception:
        return None


def runtime_metadata(repo_root: Path) -> dict[str, Any]:
    return {
        "git_revision": _git_revision(repo_root),
        "python_version": sys.version,
        "pytorch_version": torch.__version__,
        "numpy_version": np.__version__,
        "application_version": TRAINING_REGIME_VERSION,
        "platform": platform.platform(),
    }


def atomic_json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def atomic_torch_write(path: Path, value: Any, *, overwrite: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(value, tmp_name)
        # A complete deserialize is the validation boundary before rename.
        torch.load(tmp_name, map_location="cpu", weights_only=False)
        with open(tmp_name, "r+b") as f:
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


class ExperimentStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.models = self.root / "models"
        self.aliases = self.root / "aliases"
        self.runs = self.root / "runs"
        self.evaluations = self.root / "evaluations"
        self.selfplay = self.root / "selfplay"
        for directory in (self.models, self.aliases, self.runs, self.evaluations, self.selfplay):
            directory.mkdir(parents=True, exist_ok=True)

    def model_path(self, model_id: str) -> Path:
        return self.models / f"{model_id}.pt"

    def save_checkpoint(self, bundle: dict[str, Any]) -> Path:
        bundle = dict(bundle)
        bundle.setdefault("checkpoint_schema_version", CHECKPOINT_SCHEMA_VERSION)
        model_id = bundle.get("model_id")
        if not model_id:
            raise ValueError("checkpoint requires model_id")
        if bundle["checkpoint_schema_version"] != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("unsupported checkpoint schema for writing")
        expected = model_content_hash(bundle["model_state"])
        if bundle.get("model_content_hash") not in (None, expected):
            raise ValueError("model_content_hash does not match model_state")
        bundle["model_content_hash"] = expected
        path = self.model_path(model_id)
        if path.exists():
            raise FileExistsError(f"immutable checkpoint collision: {path}")
        fd, tmp_name = tempfile.mkstemp(prefix=f".{model_id}.", suffix=".tmp", dir=self.models)
        os.close(fd)
        try:
            torch.save(bundle, tmp_name)
            loaded = torch.load(tmp_name, map_location="cpu", weights_only=False)
            self.validate_checkpoint(loaded)
            if loaded["model_content_hash"] != expected:
                raise ValueError("checkpoint validation hash mismatch")
            with open(tmp_name, "r+b") as f:
                os.fsync(f.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass
            raise
        return path

    @staticmethod
    def validate_checkpoint(bundle: dict[str, Any]) -> None:
        required = {
            "checkpoint_schema_version", "model_id", "parent_model_id",
            "parent_model_content_hash", "parent_checkpoint_content_hash", "run_id", "attempt_id",
            "learner_generation", "training_regime", "active_run_regime",
            "game_termination_semantics", "model_training_termination_semantics", "model_state",
            "optimizer_state", "lr_state", "training_config",
            "selfplay_config", "evaluation_config", "training_metrics", "replay", "replay_metadata", "rng_state",
            "created_at", "runtime", "model_content_hash", "checkpoint_content_hash", "legacy_source",
        }
        missing = required.difference(bundle)
        if missing:
            raise ValueError(f"checkpoint missing fields: {sorted(missing)}")
        if bundle["checkpoint_schema_version"] != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(f"unsupported checkpoint schema {bundle['checkpoint_schema_version']}")
        actual = model_content_hash(bundle["model_state"])
        if actual != bundle["model_content_hash"]:
            raise ValueError("checkpoint model content hash is invalid")
        if checkpoint_content_hash(bundle) != bundle["checkpoint_content_hash"]:
            raise ValueError("checkpoint content hash is invalid")

    def load_checkpoint(self, ref: str | Path, map_location="cpu") -> dict[str, Any]:
        path = self.resolve(ref)
        bundle = torch.load(path, map_location=map_location, weights_only=False)
        self.validate_checkpoint(bundle)
        return bundle

    def verify_parent(self, bundle: dict[str, Any]) -> bool:
        """Verify the declared parent artifact when one is available locally."""
        parent_id = bundle.get("parent_model_id")
        if parent_id is None:
            return bundle.get("parent_model_content_hash") is None
        parent = self.load_checkpoint(parent_id, map_location="cpu")
        if parent["model_content_hash"] != bundle.get("parent_model_content_hash"):
            raise ValueError(f"parent hash mismatch for {bundle['model_id']}")
        if parent["checkpoint_content_hash"] != bundle.get("parent_checkpoint_content_hash"):
            raise ValueError(f"parent checkpoint hash mismatch for {bundle['model_id']}")
        return True

    def materialize_replay(self, bundle: dict[str, Any]) -> list:
        """Resolve an ordered whole-game replay manifest into its examples."""
        cache = {}
        materialized = []
        for ref in bundle["replay"]:
            segment_path = ref.get("segment")
            if not segment_path:
                raise ValueError("replay manifest entry has no segment")
            if segment_path not in cache:
                cache[segment_path] = torch.load(segment_path, map_location="cpu", weights_only=False)
            segment = cache[segment_path]
            if segment["source_model_id"] != ref["source_model_id"] or segment["attempt_id"] != ref["attempt_id"]:
                raise ValueError("replay segment provenance mismatch")
            try:
                examples = segment["games"][ref["game_index"]]
            except IndexError as exc:
                raise ValueError("replay game index is outside its segment") from exc
            materialized.append({**ref, "examples": examples})
        return materialized

    def find_attempt_checkpoint(self, run_id: str, attempt_id: int) -> dict[str, Any] | None:
        matches = []
        for path in self.models.glob("*.pt"):
            bundle = torch.load(path, map_location="cpu", weights_only=False)
            if bundle.get("run_id") == run_id and bundle.get("attempt_id") == attempt_id:
                self.validate_checkpoint(bundle); matches.append(bundle)
        if len(matches) > 1:
            raise RuntimeError(f"multiple immutable checkpoints claim run={run_id} attempt={attempt_id}")
        return matches[0] if matches else None

    def update_alias(self, role: str, bundle: dict[str, Any]) -> None:
        if role not in MODEL_ROLES:
            raise ValueError(f"unknown model role {role!r}")
        path = self.model_path(bundle["model_id"])
        if not path.exists():
            raise FileNotFoundError(path)
        persisted = torch.load(path, map_location="cpu", weights_only=False)
        self.validate_checkpoint(persisted)
        if persisted["model_content_hash"] != bundle["model_content_hash"]:
            raise ValueError("alias target content does not match supplied checkpoint")
        atomic_json_write(self.aliases / f"{role}.json", {
            "alias_schema_version": ALIAS_SCHEMA_VERSION,
            "role": role,
            "model_id": bundle["model_id"],
            "model_content_hash": bundle["model_content_hash"],
            "checkpoint_content_hash": bundle["checkpoint_content_hash"],
            "updated_at": time.time(),
        })

    def resolve_alias(self, role: str) -> Path:
        alias_path = self.aliases / f"{role}.json"
        data = json.loads(alias_path.read_text(encoding="utf-8"))
        target = self.model_path(data["model_id"])
        bundle = torch.load(target, map_location="cpu", weights_only=False)
        self.validate_checkpoint(bundle)
        if data["model_content_hash"] != bundle["model_content_hash"]:
            raise ValueError(f"alias {role} hash mismatch")
        if data.get("checkpoint_content_hash") != bundle["checkpoint_content_hash"]:
            raise ValueError(f"alias {role} checkpoint hash mismatch")
        return target

    def resolve(self, ref: str | Path) -> Path:
        text = str(ref)
        if text in MODEL_ROLES:
            return self.resolve_alias(text)
        candidate = Path(text)
        if candidate.exists():
            return candidate
        by_id = self.model_path(text)
        if by_id.exists():
            return by_id
        raise FileNotFoundError(f"unknown checkpoint path, id, or alias: {ref}")

    def run_state_path(self, run_id: str) -> Path:
        return self.runs / run_id / "state.json"

    def load_run_state(self, run_id: str) -> dict[str, Any] | None:
        path = self.run_state_path(run_id)
        return json.loads(path.read_text()) if path.exists() else None

    def save_run_state(self, state: dict[str, Any]) -> None:
        value = dict(state)
        value["run_state_schema_version"] = RUN_STATE_SCHEMA_VERSION
        atomic_json_write(self.run_state_path(value["run_id"]), value)

    def reserve_attempt(self, run_id: str) -> int:
        state = self.load_run_state(run_id) or {
            "run_id": run_id, "next_attempt_id": 1, "active_attempt": None,
        }
        attempt_id = int(state["next_attempt_id"])
        state["next_attempt_id"] = attempt_id + 1
        state["active_attempt"] = {"attempt_id": attempt_id, "stage": "reserved"}
        self.save_run_state(state)
        return attempt_id

    def set_attempt_stage(self, run_id: str, attempt: dict[str, Any] | None) -> None:
        state = self.load_run_state(run_id)
        if state is None:
            raise ValueError(f"run {run_id} does not exist")
        state["active_attempt"] = attempt
        self.save_run_state(state)


def make_checkpoint_bundle(
    *, net, optimizer, run_id: str, attempt_id: int, learner_generation: int,
    parent: dict[str, Any] | None, training_config: dict[str, Any],
    selfplay_config: dict[str, Any], replay: list, replay_metadata: dict[str, Any],
    repo_root: Path, legacy_source: dict[str, Any] | None = None,
    model_id: str | None = None, evaluation_config: dict[str, Any] | None = None,
    training_metrics: dict[str, Any] | None = None, training_regime: str | None = None,
    active_run_regime: str | None = None, model_training_termination_semantics: str | None = None,
    generation_number: int | None = None, generation_label: str | None = None,
    parent_generation_label: str | None = None, naming_series: str | None = None,
    schedule_iteration: int | None = None,
) -> dict[str, Any]:
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    replay_manifest = [
        {k: v for k, v in game.items() if k != "examples"} if isinstance(game, dict) else game
        for game in replay
    ]
    bundle = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_id": model_id or f"m-{uuid.uuid4().hex}",
        "parent_model_id": parent["model_id"] if parent else None,
        "parent_model_content_hash": parent["model_content_hash"] if parent else None,
        "parent_checkpoint_content_hash": parent["checkpoint_content_hash"] if parent else None,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "learner_generation": learner_generation,
        "generation_number": generation_number,
        "generation_label": generation_label,
        "parent_generation_label": parent_generation_label,
        "naming_series": naming_series,
        "schedule_iteration": schedule_iteration,
        "training_regime": training_regime or TRAINING_REGIME_VERSION,
        "active_run_regime": active_run_regime or TRAINING_REGIME_VERSION,
        "game_termination_semantics": GAME_TERMINATION_SEMANTICS,
        "model_training_termination_semantics": (
            model_training_termination_semantics or GAME_TERMINATION_SEMANTICS
        ),
        "model_state": state,
        "model_content_hash": model_content_hash(state),
        "optimizer_state": optimizer.state_dict(),
        "lr_state": {"param_group_lrs": [g["lr"] for g in optimizer.param_groups]},
        "training_config": training_config,
        "selfplay_config": selfplay_config,
        "evaluation_config": evaluation_config or {},
        "training_metrics": training_metrics or {},
        "replay": replay_manifest,
        "replay_metadata": replay_metadata,
        "rng_state": capture_rng_state(),
        "created_at": time.time(),
        "runtime": runtime_metadata(repo_root),
        "legacy_source": legacy_source,
    }
    bundle["checkpoint_content_hash"] = checkpoint_content_hash(bundle)
    return bundle


def load_into_training(bundle: dict[str, Any], net, optimizer) -> None:
    net.load_state_dict(bundle["model_state"])
    optimizer.load_state_dict(bundle["optimizer_state"])
    for group, lr in zip(optimizer.param_groups, bundle["lr_state"]["param_group_lrs"]):
        group["lr"] = lr
    restore_rng_state(bundle["rng_state"])


def load_legacy_weights(path: str | Path, map_location="cpu") -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load, but never embellish, a historical weight-only checkpoint."""
    state = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(state, dict) or not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError(f"{path} is not a legacy weight-only state_dict")
    return state, {
        "path": str(Path(path).resolve()),
        "model_content_hash": model_content_hash(state),
        "parent_lineage": "unknown",
        "provenance_status": "legacy-import",
    }
