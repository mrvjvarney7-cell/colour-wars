from colourwars.evaluator_parity import strict_trace_parity


def test_python_rust_fixed_output_action_trace_parity():
    result=strict_trace_parity(opening_actions=[0,1],num_simulations=4,max_moves=10)
    assert result["moves"][:2]==[0,1]
    assert all("root_visit_counts" in ply for ply in result["trace"])
