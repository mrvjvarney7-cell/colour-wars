import argparse
import copy
import json
from pathlib import Path

import pytest

from colourwars.gseries import (apply_authoritative_config, canonical_json_hash,
                                generation_label, load_branch_config,
                                write_immutable_branch_config)
from colourwars.train import lr_for_iteration


def sample_config():
    return {"schema_version": 1, "parent": {"generation_label": "I52"},
            "authoritative_config": {"games_per_generation": 1500,
                "replay_buffer_games": 12000, "selfplay_batch_size": 64,
                "selfplay_max_moves": 1200, "evaluation_max_moves": 1200},
            "naming": {"series": "G", "next_generation_number": 1,
                       "next_generation_label": "G1", "parent_generation_label": "I52"},
            "schedule": {"next_schedule_iteration": 53},
            "replay_root": {"current_games": 0, "capacity_games": 12000}}


def test_immutable_boundary_roundtrip_and_collision(tmp_path):
    path = tmp_path / "branch-config.json"
    source = sample_config(); before = copy.deepcopy(source)
    digest = write_immutable_branch_config(path, source)
    assert source == before
    assert load_branch_config(path)["configuration_hash"] == digest
    with pytest.raises(FileExistsError): write_immutable_branch_config(path, source)


def test_g1_naming_is_independent_and_never_i53():
    cfg = sample_config()
    assert generation_label(cfg["naming"]["next_generation_number"]) == "G1"
    assert cfg["naming"]["parent_generation_label"] == "I52"
    assert generation_label(1) != "I53"
    assert generation_label(2) == "G2"


def test_resume_restores_full_config_and_rejects_smaller_values():
    args = argparse.Namespace(games_per_iter=20, replay_buffer_games=200,
        selfplay_batch_size=32, selfplay_max_moves=1200, eval_max_moves=1200)
    apply_authoritative_config(args, sample_config(), set())
    assert (args.games_per_iter, args.replay_buffer_games, args.selfplay_batch_size) == (1500, 12000, 64)
    args.games_per_iter = 20
    with pytest.raises(ValueError, match="immutable G-series"):
        apply_authoritative_config(args, sample_config(), {"games_per_iter"})


def test_schedule_progression_is_not_human_generation_number():
    assert generation_label(1) == "G1"
    assert lr_for_iteration(.001, 53, 41, 10, .7) == pytest.approx(.0007)
    assert lr_for_iteration(.001, 1, 41, 10, .7) == pytest.approx(.001)


def test_replay_population_and_capacity_are_distinct():
    replay = sample_config()["replay_root"]
    assert replay["current_games"] == 0
    assert replay["capacity_games"] == 12000
