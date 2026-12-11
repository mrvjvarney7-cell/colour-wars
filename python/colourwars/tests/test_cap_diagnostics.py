from colourwars.cap_diagnostics import replay_trace


def test_trace_accounts_for_every_move_and_hashes_full_rules_state():
    trace = replay_trace([0, 48], [0, 48])
    assert len(trace["moves"]) == 4
    assert all(len(m["state_hash"]) == 64 for m in trace["moves"])
    assert all(m["legal_move_count"] > 0 for m in trace["moves"])
    assert trace["final_state"][1] == 0


def test_replay_rejects_illegal_recorded_action():
    import pytest
    with pytest.raises(AssertionError, match="illegal recorded action"):
        replay_trace([0, 0], [])
