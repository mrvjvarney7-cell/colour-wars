import numpy as np
import pytest
import torch
from types import SimpleNamespace

import colourwars.selfplay as sp
from colourwars.env import MAX_PLAYERS, NUM_PLANES
from colourwars.evaluate import analyse_paired_results, evaluate_vs_checkpoint_2p_paired
from colourwars.experiment import ExperimentStore, atomic_torch_write, load_legacy_weights, make_checkpoint_bundle
from colourwars.network import ColourWarsNet
from colourwars.regime import (
    EVALUATION_SEMANTICS_VERSION, GAME_TERMINATION_SEMANTICS, HARD_MOVE_CAP_DEFAULT,
    TRAINING_REGIME_VERSION, validate_official_caps, validate_resume_cap_request,
)


class FakeEnv:
    terminal_ply = None
    active = (0, 1)
    def __init__(self, *_):
        self.ply=0; self.num_players=2; self.rows=self.cols=7
        self.state=SimpleNamespace(players=[SimpleNamespace(id=i) for i in range(2)])
    @property
    def done(self): return self.terminal_ply is not None and self.ply >= self.terminal_ply
    @property
    def current_player(self): return self.ply % 2
    def encode_state(self): return np.zeros((NUM_PLANES,7,7),np.float32)
    def step(self, _):
        n=FakeEnv();n.ply=self.ply+1;return n
    def outcome_values(self): return np.array([1,-1,0,0],np.float32)
    def active_player_ids(self): return list(self.active)


def _fake_play(monkeypatch, terminal_ply, max_moves):
    FakeEnv.terminal_ply=terminal_ply
    monkeypatch.setattr(sp,"ColourWarsEnv",FakeEnv)
    monkeypatch.setattr(sp,"run_mcts",lambda *a,**k:object())
    monkeypatch.setattr(sp,"visit_count_policy",lambda *a,**k:np.eye(1,49,0,dtype=np.float32)[0])
    return sp.play_one_game(object(),torch.device("cpu"),2,num_simulations=1,max_moves=max_moves)


@pytest.mark.parametrize("terminal",[300,301,1199,1200])
def test_permitted_final_ply_is_terminal(monkeypatch,terminal):
    games=_fake_play(monkeypatch,terminal,HARD_MOVE_CAP_DEFAULT)
    assert len(games)==terminal and games[0].value[0]==1


def test_nonterminal_at_300_continues_to_301(monkeypatch):
    assert len(_fake_play(monkeypatch,301,HARD_MOVE_CAP_DEFAULT))==301


def test_unfinished_after_1200_uses_existing_draw_values(monkeypatch):
    FakeEnv.active=(0,)
    games=_fake_play(monkeypatch,None,HARD_MOVE_CAP_DEFAULT)
    FakeEnv.active=(0,1)
    assert len(games)==1200
    assert np.array_equal(games[0].value,np.array([0,-1,0,0],np.float32))


def test_caps_match_by_default_and_research_mismatch_is_explicit():
    validate_official_caps(1200,1200)
    with pytest.raises(ValueError): validate_official_caps(1200,300)
    validate_official_caps(1200,300,allow_mismatch=True)
    with pytest.raises(RuntimeError,match="explicit regime branch"):
        validate_resume_cap_request(explicit=True,requested=1200,saved=300,name="selfplay_max_moves")


def test_evaluation_result_records_cap_semantics(monkeypatch):
    import colourwars.evaluate as ev
    monkeypatch.setattr(ev,"_load_model_state",lambda *a:ColourWarsNet().state_dict())
    monkeypatch.setattr(ev,"_play_paired_2p_games",lambda *a,**k:[
        {"candidate_seat":s,"decided":False,"candidate_score":.5,"move_count":1200,
         "reason":"max_moves_reached (scored as draw)","mid20_key":("m",s),"final_key":("f",s),
         "search_moves":[],"trajectory_hash":str(s)} for s in (0,1)])
    openings=[{"opening_actions":[0,48],"canonical_key":"o"}]
    r=evaluate_vs_checkpoint_2p_paired(ColourWarsNet(),"unused",torch.device("cpu"),num_openings=1,
        num_simulations=1,max_moves=1200,openings=openings,bootstrap_samples=10,
        raise_on_legacy_distinctness=False)
    assert r["evaluation_config"]["max_moves"]==1200
    assert r["evaluation_semantics"]==EVALUATION_SEMANTICS_VERSION
    assert r["game_termination_semantics"]==GAME_TERMINATION_SEMANTICS


def test_schema2_checkpoint_and_long_replay_roundtrip(tmp_path):
    net=ColourWarsNet();opt=torch.optim.Adam(net.parameters())
    segment=tmp_path/"segment.pt";game=[object() for _ in range(301)]
    atomic_torch_write(segment,{"source_model_id":"root","attempt_id":1,"games":[game]})
    replay=[{"source_model_id":"root","attempt_id":1,"segment":str(segment),"game_index":0}]
    b=make_checkpoint_bundle(net=net,optimizer=opt,run_id="r",attempt_id=1,learner_generation=1,
      parent=None,training_config={},selfplay_config={"selfplay_max_moves":1200},
      evaluation_config={"eval_max_moves":1200},replay=replay,
      replay_metadata={"schema_version":1,"game_count":1,"segments":[str(segment)]},repo_root=tmp_path)
    store=ExperimentStore(tmp_path/"store");store.save_checkpoint(b)
    loaded=store.load_checkpoint(b["model_id"])
    assert loaded["checkpoint_schema_version"]==2
    assert loaded["training_regime"]==TRAINING_REGIME_VERSION
    assert len(store.materialize_replay(loaded)[0]["examples"])==301


def test_legacy_weight_checkpoint_remains_legacy(tmp_path):
    path=tmp_path/"old.pt";torch.save(ColourWarsNet().state_dict(),path)
    _,meta=load_legacy_weights(path)
    assert meta["parent_lineage"]=="unknown" and "training_regime" not in meta


def test_diagnostic_argument_does_not_mutate_official_default():
    from colourwars.cap_diagnostics import replay_trace
    replay_trace([0,48],[0,48])
    assert HARD_MOVE_CAP_DEFAULT==1200
