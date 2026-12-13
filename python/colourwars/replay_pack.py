"""Pack a self-play replay segment into memmapped arrays, and train from it.

Why this exists: a segment is saved as a list of lists of TrainingExample, so
`torch.load` rebuilds 2.5M small objects holding 7.6M numpy arrays. Measured
2026-12-11 on the official G3 segment: ~6.5GB of actual data drove system
commit to 35.9GB against a 39.2GB limit - roughly 4.6x overhead from
per-object allocation and fragmentation - on a 15.9GB machine. The result is
permanent paging: 81 seconds of CPU in 33 minutes of wall clock, GPU at 2%,
no training progress at all.

Packed, the same data is three contiguous float32 arrays (~5.5GB total) that
never need to be resident, because a memmap is read through the page cache.

The packed form must be EXACTLY the data the object path produced, in exactly
the same order, or an arm stops being comparable to its control. Two things
protect that:

- `pack_segment` writes examples in flat order - games in manifest order,
  examples in game order - which is how `g3_epoch_sweep`/`g4_value_mask`
  build their `flat` list, and it records every game boundary so the grouping
  is recoverable.
- `PackedReplayDataset` returns the same three tensors as `ReplayDataset` and
  applies the same augmentation the same way, so for a given index and RNG
  state the two are interchangeable. `test_replay_pack.py` asserts that
  against the real object path rather than assuming it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from colourwars.board_symmetry import transform_policy, transform_state, valid_symmetries

PACK_SCHEMA_VERSION = 1
ARRAY_NAMES = ("states", "policies", "values")


def pack_paths(out_dir: Path) -> dict[str, Path]:
    paths = {name: out_dir / f"{name}.npy" for name in ARRAY_NAMES}
    paths["index"] = out_dir / "index.json"
    return paths


def _array_sha256(array: np.ndarray, chunk_rows: int = 65536) -> str:
    """Hashed in row chunks so a multi-GB memmap is never fully resident."""
    h = hashlib.sha256()
    for start in range(0, len(array), chunk_rows):
        h.update(np.ascontiguousarray(array[start:start + chunk_rows]).tobytes())
    return h.hexdigest()


def pack_segment(segment_path: Path, out_dir: Path, *, segment_sha256: str | None = None,
                 expected_positions: int | None = None, expected_games: int | None = None,
                 sample_games: int = 24, progress_every: int = 1000) -> dict:
    """One pass: load the segment, write the packed arrays, free as it goes.

    The load peak is unavoidable (the file is one pickle), but everything after
    it is streaming: each game is written into the memmaps and then dropped
    from the in-memory list, so memory falls away during packing instead of
    being held to the end.

    A sample of games is fingerprinted BEFORE being freed and re-checked
    against the packed arrays afterwards - verifying after freeing would have
    nothing left to compare against.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = pack_paths(out_dir)
    if any(p.exists() for p in paths.values()):
        raise FileExistsError(f"packed replay already present in {out_dir}")

    print(json.dumps({"stage": "loading", "segment": str(segment_path)}), flush=True)
    started = time.time()
    seg = torch.load(segment_path, map_location="cpu", weights_only=False)
    games = seg["games"]
    load_seconds = time.time() - started
    position_count = sum(len(g) for g in games)
    print(json.dumps({"stage": "loaded", "games": len(games), "positions": position_count,
                      "load_seconds": round(load_seconds, 1)}), flush=True)

    if expected_games is not None and len(games) != expected_games:
        raise RuntimeError(f"expected {expected_games} games, found {len(games)}")
    if expected_positions is not None and position_count != expected_positions:
        raise RuntimeError(f"expected {expected_positions} positions, found {position_count}")

    first = games[0][0]
    state_shape = tuple(np.asarray(first.state).shape)
    policy_shape = tuple(np.asarray(first.policy).shape)
    value_shape = tuple(np.asarray(first.value).shape)

    # Fingerprint a spread of games while the objects still exist.
    rng = np.random.default_rng(0)
    sampled = sorted(set(rng.choice(len(games), size=min(sample_games, len(games)),
                                    replace=False).tolist()) | {0, len(games) - 1})
    offsets, running = [], 0
    for game in games:
        offsets.append(running)
        running += len(game)
    witnesses = {}
    for gi in sampled:
        game = games[gi]
        h = hashlib.sha256()
        for ex in game:
            for arr in (ex.state, ex.policy, ex.value):
                h.update(np.ascontiguousarray(np.asarray(arr, dtype=np.float32)).tobytes())
        witnesses[gi] = {"offset": offsets[gi], "length": len(game), "sha256": h.hexdigest()}

    mm = {
        "states": np.lib.format.open_memmap(paths["states"], mode="w+", dtype=np.float32,
                                            shape=(position_count, *state_shape)),
        "policies": np.lib.format.open_memmap(paths["policies"], mode="w+", dtype=np.float32,
                                              shape=(position_count, *policy_shape)),
        "values": np.lib.format.open_memmap(paths["values"], mode="w+", dtype=np.float32,
                                            shape=(position_count, *value_shape)),
    }

    cursor = 0
    pack_started = time.time()
    for gi in range(len(games)):
        game = games[gi]
        for ex in game:
            mm["states"][cursor] = np.asarray(ex.state, dtype=np.float32)
            mm["policies"][cursor] = np.asarray(ex.policy, dtype=np.float32)
            mm["values"][cursor] = np.asarray(ex.value, dtype=np.float32)
            cursor += 1
        # Drop the objects as soon as they are on disk, so the peak falls away
        # during the pass rather than being held until the end.
        games[gi] = None
        if progress_every and (gi + 1) % progress_every == 0:
            print(json.dumps({"stage": "packing", "games_done": gi + 1,
                              "positions_done": cursor,
                              "elapsed_seconds": round(time.time() - pack_started, 1)}), flush=True)
    if cursor != position_count:
        raise RuntimeError(f"packed {cursor} positions, expected {position_count}")
    for array in mm.values():
        array.flush()
    del seg, games

    # Re-check the witnesses against what actually landed on disk.
    reopened = {name: np.load(paths[name], mmap_mode="r") for name in ARRAY_NAMES}
    for gi, w in witnesses.items():
        h = hashlib.sha256()
        for row in range(w["offset"], w["offset"] + w["length"]):
            for name in ARRAY_NAMES:
                h.update(np.ascontiguousarray(reopened[name][row]).tobytes())
        if h.hexdigest() != w["sha256"]:
            raise RuntimeError(f"packed game {gi} does not match the objects it came from")

    index = {
        "pack_schema_version": PACK_SCHEMA_VERSION,
        "segment": str(segment_path.resolve()),
        "segment_sha256": segment_sha256,
        "games": len(offsets), "positions": position_count,
        "game_offsets": offsets,
        "shapes": {"states": list(state_shape), "policies": list(policy_shape),
                   "values": list(value_shape)},
        "flat_order": "games in segment order, examples in game order",
        "verified_games": {str(k): v for k, v in witnesses.items()},
        "array_sha256": {name: _array_sha256(reopened[name]) for name in ARRAY_NAMES},
        "load_seconds": round(load_seconds, 1),
        "pack_seconds": round(time.time() - pack_started, 1),
        "created_at": time.time(),
    }
    paths["index"].write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(json.dumps({"stage": "packed", "positions": position_count,
                      "verified_games": len(witnesses),
                      "array_sha256": index["array_sha256"]}), flush=True)
    return index


class PackedReplayDataset(Dataset):
    """Drop-in for `train.ReplayDataset`, backed by the packed memmaps.

    Deliberately mirrors ReplayDataset's `__getitem__` exactly - same return
    order, same dtypes, same one `random.choice(valid_symmetries(...))` draw
    per access when augmenting - so swapping it in cannot change the data a
    training run sees or the RNG stream it consumes.
    """

    def __init__(self, pack_dir: Path, symmetry_augment: bool = False, read_mode: str = "mmap"):
        """`read_mode="file"` reads each row with an explicit seek+read instead of
        indexing the memmap. The bytes are identical; the difference is where the
        pages live. Random access through a 5 GB memmap pulls every touched page
        into this process's working set, which on a 16 GB machine is enough to
        trip low-memory handling. Plain reads land in the OS file cache instead,
        which the OS counts as available and can drop at will."""
        if read_mode not in ("mmap", "file"):
            raise ValueError(f"unknown read_mode {read_mode!r}")
        self.read_mode = read_mode
        paths = pack_paths(Path(pack_dir))
        self.index = json.loads(paths["index"].read_text(encoding="utf-8"))
        if self.index["pack_schema_version"] != PACK_SCHEMA_VERSION:
            raise ValueError(f"unsupported pack schema {self.index['pack_schema_version']}")
        self.states = np.load(paths["states"], mmap_mode="r")
        self.policies = np.load(paths["policies"], mmap_mode="r")
        self.values = np.load(paths["values"], mmap_mode="r")
        if not (len(self.states) == len(self.policies) == len(self.values) == self.index["positions"]):
            raise ValueError("packed arrays disagree with the index about position count")
        self.symmetry_augment = symmetry_augment
        # Row layout for file mode, taken from the .npy headers the memmaps parsed.
        self._layout = {}
        for name, arr in (("states", self.states), ("policies", self.policies), ("values", self.values)):
            if not arr.flags["C_CONTIGUOUS"] or arr.dtype != np.float32:
                raise ValueError(f"{name}: file mode needs C-contiguous float32 rows")
            row_shape = arr.shape[1:]
            row_bytes = int(np.prod(row_shape, dtype=np.int64)) * arr.dtype.itemsize
            self._layout[name] = (str(paths[name]), int(arr.offset), row_shape, row_bytes)
        self._handles = {}

    def __len__(self) -> int:
        return self.index["positions"]

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = {}  # file handles do not pickle; reopened lazily
        return state

    def _read_row(self, name, idx):
        path, offset, row_shape, row_bytes = self._layout[name]
        handle = self._handles.get(name)
        if handle is None:
            handle = self._handles[name] = open(path, "rb", buffering=0)
        handle.seek(offset + int(idx) * row_bytes)
        buf = bytearray(row_bytes)
        if handle.readinto(buf) != row_bytes:
            raise IOError(f"short read of {name} row {idx}")
        return np.frombuffer(buf, dtype=np.float32).reshape(row_shape)

    def __getitem__(self, idx):
        if not 0 <= int(idx) < len(self):
            raise IndexError(idx)
        if self.read_mode == "file":
            state = self._read_row("states", idx)
            policy = self._read_row("policies", idx)
            value = self._read_row("values", idx)
        else:
            state = np.array(self.states[idx], dtype=np.float32)
            policy = np.array(self.policies[idx], dtype=np.float32)
            value = np.array(self.values[idx], dtype=np.float32)
        if self.symmetry_augment:
            rows, cols = state.shape[-2], state.shape[-1]
            sym = random.choice(valid_symmetries(rows, cols))
            state = transform_state(state, sym)
            policy = transform_policy(policy, sym, rows, cols)
        return torch.from_numpy(state), torch.from_numpy(policy), torch.from_numpy(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--segment", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--segment-sha256", default=None)
    parser.add_argument("--expected-positions", type=int, default=None)
    parser.add_argument("--expected-games", type=int, default=None)
    args = parser.parse_args()
    index = pack_segment(args.segment, args.out, segment_sha256=args.segment_sha256,
                         expected_positions=args.expected_positions,
                         expected_games=args.expected_games)
    print(json.dumps({k: v for k, v in index.items()
                      if k not in ("game_offsets", "verified_games")}, indent=2))


if __name__ == "__main__":
    main()
