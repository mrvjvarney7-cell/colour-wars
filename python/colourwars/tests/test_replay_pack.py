"""Covers replay_pack: the packed memmap form must be interchangeable with the
object path, because an arm trained on it is compared against a control that
was trained on objects.

The load-bearing test is test_packed_dataset_is_interchangeable: same indices,
same RNG state, byte-identical tensors. If that ever fails, a packed arm is
not comparable to its control and the comparison is void.
"""
from __future__ import annotations

import json
import random

import numpy as np
import pytest
import torch

from colourwars.env import MAX_PLAYERS, ColourWarsEnv
from colourwars.replay_pack import PackedReplayDataset, pack_paths, pack_segment
from colourwars.selfplay import _records_to_examples
from colourwars.train import ReplayDataset


def _fake_segment(tmp_path, games=5, plies=(3, 7, 2, 11, 4), seed=3):
    """A real segment in the on-disk shape pack_segment consumes: games are
    lists of TrainingExample built by selfplay's own target construction."""
    env = ColourWarsEnv(2)
    rng = np.random.default_rng(seed)
    all_games = []
    for g in range(games):
        game = []
        for _ in range(plies[g % len(plies)]):
            pi = rng.random(env.rows * env.cols).astype(np.float32)
            pi /= pi.sum()
            outcome = rng.choice([-1.0, 0.0, 1.0], size=MAX_PLAYERS)
            game += _records_to_examples([(env.encode_state(), pi, 0, 2)], outcome)
        all_games.append(game)
    path = tmp_path / "segment.pt"
    torch.save({"source_model_id": "m-test", "attempt_id": 1, "games": all_games}, path)
    return path, all_games


def test_pack_preserves_flat_order_and_values(tmp_path):
    path, games = _fake_segment(tmp_path)
    flat = [e for game in games for e in game]
    index = pack_segment(path, tmp_path / "packed", expected_games=len(games),
                         expected_positions=len(flat), sample_games=99, progress_every=0)

    assert index["positions"] == len(flat)
    assert index["game_offsets"] == list(np.cumsum([0] + [len(g) for g in games])[:-1])

    states = np.load(pack_paths(tmp_path / "packed")["states"], mmap_mode="r")
    policies = np.load(pack_paths(tmp_path / "packed")["policies"], mmap_mode="r")
    values = np.load(pack_paths(tmp_path / "packed")["values"], mmap_mode="r")
    for i, ex in enumerate(flat):
        assert np.array_equal(states[i], np.asarray(ex.state, dtype=np.float32))
        assert np.array_equal(policies[i], np.asarray(ex.policy, dtype=np.float32))
        assert np.array_equal(values[i], np.asarray(ex.value, dtype=np.float32))


def test_packed_dataset_is_interchangeable(tmp_path):
    """The whole point. Same index, same RNG state -> identical tensors, with
    and without augmentation."""
    path, games = _fake_segment(tmp_path)
    flat = [e for game in games for e in game]
    pack_segment(path, tmp_path / "packed", progress_every=0)

    for augment in (False, True):
        objects = ReplayDataset(flat, symmetry_augment=augment)
        packed = PackedReplayDataset(tmp_path / "packed", symmetry_augment=augment)
        assert len(objects) == len(packed)
        order = list(range(len(flat)))
        random.shuffle(order)
        for idx in order:
            random.seed(1234 + idx)
            a_state, a_policy, a_value = objects[idx]
            random.seed(1234 + idx)
            b_state, b_policy, b_value = packed[idx]
            assert torch.equal(a_state, b_state), f"state differs at {idx} (augment={augment})"
            assert torch.equal(a_policy, b_policy), f"policy differs at {idx} (augment={augment})"
            assert torch.equal(a_value, b_value), f"value differs at {idx} (augment={augment})"


def test_augmentation_consumes_the_same_rng_stream(tmp_path):
    """Swapping datasets must not shift the RNG stream either, or a run's
    later draws diverge even though each individual item matched."""
    path, games = _fake_segment(tmp_path)
    flat = [e for game in games for e in game]
    pack_segment(path, tmp_path / "packed", progress_every=0)

    def drain(dataset):
        random.seed(99)
        for i in range(len(dataset)):
            dataset[i]
        return random.random()

    assert drain(ReplayDataset(flat, symmetry_augment=True)) == \
           drain(PackedReplayDataset(tmp_path / "packed", symmetry_augment=True))


def test_dataloader_over_packed_matches_objects(tmp_path):
    """End to end through DataLoader, which is how training actually reads it."""
    from torch.utils.data import DataLoader
    path, games = _fake_segment(tmp_path)
    flat = [e for game in games for e in game]
    pack_segment(path, tmp_path / "packed", progress_every=0)

    def batches(dataset):
        random.seed(7); torch.manual_seed(7)
        return [tuple(t.clone() for t in b)
                for b in DataLoader(dataset, batch_size=4, shuffle=True)]

    for a, b in zip(batches(ReplayDataset(flat, symmetry_augment=True)),
                    batches(PackedReplayDataset(tmp_path / "packed", symmetry_augment=True))):
        for x, y in zip(a, b):
            assert torch.equal(x, y)


def test_refuses_to_overwrite_an_existing_pack(tmp_path):
    path, _ = _fake_segment(tmp_path)
    pack_segment(path, tmp_path / "packed", progress_every=0)
    with pytest.raises(FileExistsError):
        pack_segment(path, tmp_path / "packed", progress_every=0)


def test_count_mismatch_is_refused(tmp_path):
    path, games = _fake_segment(tmp_path)
    with pytest.raises(RuntimeError):
        pack_segment(path, tmp_path / "packed", expected_games=len(games) + 1, progress_every=0)


def test_index_records_provenance(tmp_path):
    path, games = _fake_segment(tmp_path)
    index = pack_segment(path, tmp_path / "packed", segment_sha256="deadbeef", progress_every=0)
    on_disk = json.loads(pack_paths(tmp_path / "packed")["index"].read_text(encoding="utf-8"))
    assert on_disk["segment_sha256"] == "deadbeef"
    assert on_disk["segment"] == str(path.resolve())
    assert set(on_disk["array_sha256"]) == {"states", "policies", "values"}
    assert on_disk["verified_games"], "the pack must record which games it checked against the objects"


def test_file_read_mode_matches_mmap_and_objects(tmp_path):
    """read_mode="file" only changes where pages live, never the bytes or the
    RNG stream: batches must equal both the memmap path and the object path."""
    import pickle
    from torch.utils.data import DataLoader
    path, games = _fake_segment(tmp_path)
    flat = [e for game in games for e in game]
    pack_segment(path, tmp_path / "packed", progress_every=0)

    def batches(dataset):
        random.seed(11); torch.manual_seed(11)
        out = [tuple(t.clone() for t in b)
               for b in DataLoader(dataset, batch_size=4, shuffle=True)]
        return out, random.random()

    file_ds = PackedReplayDataset(tmp_path / "packed", symmetry_augment=True, read_mode="file")
    ref, ref_tail = batches(ReplayDataset(flat, symmetry_augment=True))
    for ds in (PackedReplayDataset(tmp_path / "packed", symmetry_augment=True), file_ds,
               pickle.loads(pickle.dumps(file_ds))):
        got, tail = batches(ds)
        assert tail == ref_tail
        assert len(got) == len(ref)
        for a, b in zip(ref, got):
            for x, y in zip(a, b):
                assert torch.equal(x, y)
    with pytest.raises(IndexError):
        file_ds[len(file_ds)]
    with pytest.raises(ValueError):
        PackedReplayDataset(tmp_path / "packed", read_mode="bogus")
