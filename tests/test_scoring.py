import math

import pytest

from helpers import SLUGS, run
from screener.findings import ADVICE, build_findings
from screener.scoring import (METRIC_DEFS, THRESHOLDS, band, build_profile, component, score, weighted_total)
from screener.synth import Person


def test_missing_values_stay_missing():
    assert score("knee_in", None) is None and score("knee_in", math.nan) is None
    assert band(None) == "Not measured"
    assert weighted_total([component("a", "knee_in", None, 0.6), component("b", "trunk", 5, 0.4)]) is None
    assert weighted_total([component("a", "knee_in", None, 0.4), component("b", "trunk", 20, 0.6)]) == 100


def test_scores_go_from_start_to_full_even_when_lower_is_worse():
    for key, t in THRESHOLDS.items():
        assert score(key, t.start) == 0 and score(key, t.full) == 100, key
        assert t.basis and t.why
    assert score("squat_depth", 90) == 0 and score("squat_depth", 5) == 100


def test_bands_never_mention_risk():
    words = " ".join([band(v) for v in (0, 45, 90)] + [n for _, n in METRIC_DEFS]).lower()
    assert "risk" not in words and "injury" not in words


def hops(left, right, **person):
    p = Person(hop_l_cm=left, hop_r_cm=right, **person)
    return build_profile([run("balance_hop_l", p), run("balance_hop_r", p)])["hop"]


def test_hop_match_only_flags_past_the_error_band():
    close, far = hops(14, 13.5), hops(16, 8)
    assert not close["beyond_error"] and close["score"] == 0
    assert far["beyond_error"] and far["lower_side"] == "right" and far["score"] > 30
    assert far["lsi"] == pytest.approx(50, abs=6)


def test_a_leg_that_does_not_hop_is_reported_loudly():
    results = [run("balance_hop_l", Person(hop_l_cm=0.5)), run("balance_hop_r", Person())]
    profile = build_profile(results)
    assert profile["hop"]["no_hop_side"] == "L"
    assert next(m for m in profile["metrics"] if m["key"] == "power_lsi")["score"] is None
    assert "left" in build_findings(results, profile)["work"][0]["title"]


def test_profile_uses_the_worse_leg():
    p = Person(knee_in_l=24)
    results = [run("single_leg_squat_l", p), run("single_leg_squat_r", p)]
    metric = next(m for m in build_profile(results)["metrics"] if m["key"] == "sl_knee_control")
    assert metric["score"] == pytest.approx(results[0]["domain"]["sl_knee_control"])


def test_overall_needs_three_metrics():
    assert build_profile([])["composite"] is None
    assert build_profile([run("overhead_reach")])["composite"] is None
    full = build_profile([run(s) for s in SLUGS])
    assert full["composite"] is not None and full["tested_count"] == 10
    assert set(ADVICE) == {k for k, _ in METRIC_DEFS}


def test_headline_when_nothing_was_measured():
    assert build_findings([], build_profile([]))["headline"].startswith("Nothing could be measured")
