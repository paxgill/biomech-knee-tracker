"""Standing at an angle to the camera, and what the app does about it"""

from datetime import datetime

import numpy as np
import pytest

from helpers import part, run
from screener import figure, ui
from screener.findings import build_findings, build_summary
from screener.geometry import L_HIP, L_SH, R_HIP, R_SH, body_turn
from screener.report_html import render_report
from screener.scoring import STEADY, UNMEASURED, build_profile, close_call, component
from screener.session import Session, framing
from screener.sources import DemoSource
from screener.stations import build_stations
from screener.synth import Figure, Person

SQUATS = ["deep_squat", "single_leg_squat_l", "landing", "tuck_jump"]


def turned(slug, degrees, person=Person()):
    return run(slug, person, change=lambda t: setattr(t, "turn", np.full(len(t), float(degrees))))


@pytest.mark.parametrize("degrees", [-20, 0, 15])
def test_turn_comes_from_hips_and_shoulders(degrees):
    world, a = np.zeros((33, 3)), np.radians(degrees)
    for left, right in ((L_HIP, R_HIP), (L_SH, R_SH)):
        world[left], world[right] = np.array([np.cos(a), 0, np.sin(a)]) / 8, -np.array([np.cos(a), 0, np.sin(a)]) / 8
    assert body_turn(world, 0, 1) == pytest.approx(degrees)
    assert body_turn(world, -1, 2) == pytest.approx(2 * (degrees + 1))


@pytest.mark.parametrize("slug", SQUATS)
def test_knees_and_lean_are_not_measured_when_turned_far(slug):
    result = turned(slug, 16, Person(knee_in_l=20, lean_deg=15))
    assert part(result, "knee_in")["score"] is None and "turned" in part(result, "knee_in")["reason"]
    assert result["band"] == UNMEASURED and result["total"] is None and result["quality"] == "poor"
    assert not any(m["tested"] for m in build_profile([result])["metrics"] if m["key"] in ("knee_valgus", "trunk_control"))
    assert "to your right" in result["flags"][0]
    assert "to your left" in turned(slug, -16)["flags"][0]


@pytest.mark.parametrize("slug", SQUATS)
def test_a_small_turn_only_adds_doubt(slug):
    doubtful, plain = turned(slug, 9), run(slug)
    assert doubtful["band"] == plain["band"] and doubtful["total"] == plain["total"]
    assert doubtful["quality"] == "partial" and "turned about 9" in " ".join(doubtful["quality_notes"])
    assert turned(slug, float("nan"))["quality"] == plain["quality"]


@pytest.mark.parametrize("slug", ["overhead_reach", "balance_hop_l"])
def test_turning_does_not_matter_for_reach_and_balance(slug):
    assert turned(slug, 16)["total"] == run(slug)["total"]


class Turned(DemoSource):
    """Stands at an angle and never listens"""
    angle = 15.0

    def detect(self, frame, t):
        return (*super().detect(frame, t), self.angle)


def session():
    source = Turned(draw=False)
    return Session(build_stations(), source, source, ui.NoWindow(), log=lambda *a: None)


def test_session_says_which_way_to_turn_but_never_gets_stuck():
    s = session()
    hints = []
    while s.source.t < 14:
        _, _, found, _ = s._next()
        hints.append((s.source.t, *s._in_place(found)))
    assert "Turn to face the camera" in {h for _, ok, h in hints if not ok}      # left and right not checked yet
    assert all(ok for t, ok, _ in hints if t > 11)
    s = session()
    s.side_check = "confirmed"
    for _ in range(20):
        _, _, found, _ = s._next()
        ok, hint = s._in_place(found)
    assert not ok and hint == "Turn a little to your right"


def test_framing_says_the_one_thing_to_fix():
    p, vis = Figure().stand(), np.ones(33)
    assert framing((p + [620, 0], vis), 1280, 720)[1] == "Move to the middle"
    assert "head" in framing((p - [0, 190], vis), 1280, 720)[1]
    assert framing((p, vis, 40.0), 1280, 720)[0]


def test_a_steady_squat_that_could_hide_an_inward_knee_is_a_close_call():
    near, outward = component("Knee", "knee_in", 3, 1), component("Knee", "knee_in", -25, 1)
    assert close_call("deep_squat", [near], None, STEADY) == ("Knee", -2, 13)
    assert close_call("deep_squat", [outward], None, STEADY) is None
    assert close_call("landing", [near], None, STEADY) is None     # 3 + 7 is still steady


def test_summary_says_how_sure_and_what_now():
    def summary(results):
        findings = build_findings(results, build_profile(results))
        return build_summary(results, findings), findings

    clean, findings = summary([run("landing", Person(knee_in_l=30))])
    assert clean["level"] == "Fairly sure" and "left knee" in clean["found"][0]
    results = [turned("deep_squat", 16), run("landing"), run("overhead_reach")]
    told, findings = summary(results)
    assert "facing the camera squarely" in told["now"][0] and "turned away" in " ".join(told["why"])
    page = render_report(results, build_profile(results), findings,
                         {"when": datetime(2026, 5, 1), "source": "camera", "side_check": "confirmed", "leg_cm": 85.0})
    for heading in ("What it found", "How sure is it?", "What now?"):
        assert page.index(heading) < page.index("What stood out")
    partly, _ = summary([turned("deep_squat", 16, Person(squat_depth=0.33))])
    assert partly["level"] == "Not very sure" and "shallow" in partly["found"][0]
    nothing, _ = summary([turned("landing", 20)])
    assert nothing["level"] == "Not sure of anything" and nothing["now"]


@pytest.mark.parametrize("slug", [s.slug for s in build_stations()])
def test_every_test_has_a_moving_example_that_fits(slug):
    seen = []
    for t in np.arange(0, 9, 0.2):
        points, _ = figure.moment(slug, t, 290, 410)
        assert (points[:, 0] > 0).all() and (points[:, 0] < 290).all() and (points[:, 1] > 0).all()
        seen.append(points)
    assert np.ptp(np.array(seen), axis=0).max() > 20


def test_card_and_report_agree_about_a_shallow_squat():
    result = run("deep_squat", Person(squat_depth=0.33))
    findings = build_findings([result], build_profile([result]))
    assert findings["work"][0]["title"] == "Your squat was shallow" and "Shallow" in result["flags"][0]
