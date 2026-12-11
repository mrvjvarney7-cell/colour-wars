from pathlib import Path

from colourwars.diagnostic_eval import identity


def test_diagnostic_identity_is_immutable_and_never_promotional():
    bundle={"model_id":"m1","model_content_hash":"h1","checkpoint_content_hash":"c1",
            "run_id":"r","generation_label":"G2","training_regime":"reg"}
    assert identity(bundle)["generation_label"] == "G2"
    assert set(identity(bundle)) == {"model_id","model_content_hash","checkpoint_content_hash",
                                     "run_id","generation_label","training_regime"}
