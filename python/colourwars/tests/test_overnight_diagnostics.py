import numpy as np
import torch

from colourwars.encoding_collision_diagnostics import signature
from colourwars.env import ColourWarsEnv
from colourwars.parameter_diagnostics import movement
from colourwars.replay_diagnostics import _gini


def test_gini_reports_equal_and_concentrated_lengths():
    assert _gini([10, 10, 10]) == 0
    assert _gini([1, 1, 100]) > 0.6


def test_parameter_movement_excludes_integer_batch_counter():
    a = {"stem.weight": torch.tensor([1.0]), "stem.num_batches_tracked": torch.tensor(10)}
    b = {"stem.weight": torch.tensor([2.0]), "stem.num_batches_tracked": torch.tensor(1000)}
    result = movement(a, b)
    assert result["groups"]["all"]["delta_l2"] == 1.0
    assert "stem.num_batches_tracked" not in result["parameters"]


def test_hidden_signature_is_relative_to_player_to_move():
    env = ColourWarsEnv(3)
    assert signature(env) == ((True, False), (True, False), (True, False))
    env.state.current_player_index = 1
    env.state.players[0].has_moved = True
    assert signature(env) == ((True, False), (True, False), (True, True))
