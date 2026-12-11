from colourwars.g3_official import REGIME, GAMES, CAP, SIMS, BATCH
from colourwars.train import lr_for_iteration

def test_g3_recipe_is_pinned():
    assert (REGIME,GAMES,CAP,SIMS,BATCH)==("trustworthy-2p-only-cap1200-v3",12000,1200,100,64)

def test_g3_schedule_position_55_uses_canonical_lr():
    assert lr_for_iteration(.001,55,41,10,.7)==.0007
