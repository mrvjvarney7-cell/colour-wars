import random

import pytest

from colourwars.evaluate import analyse_paired_results, paired_bootstrap_interval, _generate_distinct_random_openings


def opening(a,b, h1="a",h2="b", m1="m1",m2="m2"):
    def game(seat, score, h, mid):
        return {"candidate_seat":seat,"candidate_score":score,"decided":score!=.5,
                "trajectory_hash":h,"mid20_key":mid}
    return {"games":[game(0,a,h1,m1),game(1,b,h2,m2)]}


def test_exact_accounting_pair_aggregation_and_seats():
    r=analyse_paired_results([opening(1,0),opening(.5,1,"c","d","m3","m4")],bootstrap_samples=1000)
    assert r["number_of_openings"]==2 and r["number_of_games"]==4
    assert r["pair_scores"]==[.5,.75] and r["pair_mean_score"]==.625
    assert r["seat_results"]["0"]["games"]==2 and r["seat_results"]["1"]["games"]==2


def test_bootstrap_is_reproducible_and_known_constants_have_point_interval():
    assert paired_bootstrap_interval([.75]*20,samples=500,seed=3)==(.75,.75)
    assert paired_bootstrap_interval([0,.5,1],samples=500,seed=3)==paired_bootstrap_interval([0,.5,1],samples=500,seed=3)


def test_cap_health_makes_gate_inconclusive_without_dropping_games():
    rows=[opening(.5,.5,f"a{i}",f"b{i}",f"m{i}",f"n{i}") for i in range(20)]
    r=analyse_paired_results(rows,max_cap_rate=.35,bootstrap_samples=500)
    assert r["capped_games"]==40 and r["cap_rate"]==1
    assert r["status"]=="inconclusive" and not r["promoted"]


def test_lower_bound_gate_and_diversity_failure():
    healthy=[opening(1,1,f"a{i}",f"b{i}",f"m{i}",f"n{i}") for i in range(20)]
    assert analyse_paired_results(healthy,bootstrap_samples=500)["status"]=="promote"
    collapsed=[opening(1,1,"same","same","same","same") for _ in range(20)]
    assert analyse_paired_results(collapsed,bootstrap_samples=500)["status"]=="inconclusive"


def test_deterministic_opening_manifest():
    random.seed(123); a=_generate_distinct_random_openings(12,8)
    random.seed(123); b=_generate_distinct_random_openings(12,8)
    assert a==b and len(a)==12

