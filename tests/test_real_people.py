"""One test per problem that only showed up on films of real people, replayed with the simulated 3D person"""

import numpy as np
import pytest

from body3d import AIR, TAKEOFF, balance, body, film, landing, screen, squats
from helpers import part
from screener.geometry import kinematics, make_baseline
from screener.findings import build_findings
from screener.scoring import STEADY, WORK, build_profile, close_call, component
from screener.signals import gate, still_level
from screener.stations import by_slug
from screener.stations.balance_hop import find_hops


def baseline():
    return make_baseline(film(lambda t: body(0.003 * np.sin(t)), 4)[0])


@pytest.mark.parametrize("slug", ["landing", "tuck_jump"])
@pytest.mark.parametrize("other", [0.0, 0.07])
def test_lifting_one_leg_is_not_a_jump(slug, other):
    """It used to end the landing test for 17 of 18 people. The standing foot's tracking rises a bit too."""
    def lift(t):
        up = np.sin(np.pi * t / 1.2) ** 2
        return body(feet=(0.35 * up, other * up))

    result, _ = screen(slug, lift, 8)
    assert result["reps"] == 0


def test_landing_further_back_than_you_started_still_counts():
    def back(t):
        return landing(t, forward=-0.12)

    result, _ = screen("landing", back, 5)
    assert result["reps"] == 1
    assert result["extra"]["contact_s"] == pytest.approx(TAKEOFF + AIR, abs=0.05)


def test_a_held_crouch_is_not_the_standing_height():
    t = np.arange(0, 4, 1 / 30)
    y = np.where(t < 1.5, 460.0, 400.0)     # crouched first, then standing
    assert still_level(t, y, tolerance=2) == 460 and still_level(t, y, tolerance=2, tallest=True) == 400

    def crouch_then_hop(t):
        rise = 4.905 * (t - 2) * (2.4 - t) if 2 < t < 2.4 else 0.0
        return body(hip_y=0.9 - (0.15 if 0.5 < t < 2 else 0) + rise, feet=(rise, rise))

    track, _ = film(crouch_then_hop, 5)
    hops, standing = find_hops(track.t, kinematics(track.xy)["hip_y"], baseline())
    assert standing == pytest.approx(np.median(kinematics(track.xy)["hip_y"][-30:]), abs=2)


def test_up_and_down_wander_and_slow_drift_are_not_sway():
    def shaky(t):
        p = balance(t)
        p[23:25] += [0.003 * np.sin(0.9 * t), 0.012 * np.sin(1.7 * t) + 0.006 * np.sin(4 * t), 0]
        return p

    result, _ = screen("balance_hop_l", shaky, 15, noise=1.0)
    assert result["band"] == STEADY
    assert part(result, "sway_speed")["score"] < 10


def test_real_sway_is_still_flagged():
    result, _ = screen("balance_hop_l", balance, 15, noise=1.0, sway=0.03)
    assert result["band"] == WORK


def test_single_leg_squats_on_two_feet_are_not_scored():
    result, _ = screen("single_leg_squat_r", squats, 18)
    assert result["total"] is None and "Both feet" in result["flags"][0]


def test_balance_on_two_feet_is_not_called_steady():
    """Real film of someone standing on both feet used to score 0, "Steady balance on your left leg"."""
    station = by_slug()["balance_hop_l"]
    track, _ = film(lambda t: body(0.003 * np.sin(t)), 16)
    result = station.score(track, baseline())
    assert result["total"] is None and result["domain"]["postural_control"] is None
    assert "Both feet" in result["flags"][0] and "right foot" in result["flags"][0]


def test_little_measured_is_never_called_steady_movement():
    """One squat depth from an unscored test used to give "Your movement looked steady today"."""
    results = [{"name": "Deep squat", "kind": "deep_squat", "slug": "deep_squat", "side": None, "band": "Not measured",
                "quality": "poor", "domain": {"squat_quality": 4.0}, "components": [], "sides": {}, "extra": {}}]
    headline = build_findings(results, build_profile(results))["headline"]
    assert "looked steady" not in headline and "only a little" in headline


def test_knees_are_read_later_when_the_tracker_says_they_trail():
    track, _ = film(landing, 5, turn=(15, 0), fps=60)
    station, base = by_slug()["landing"], baseline()
    prompt = station.score(track, base)["extra"]["knee_in_L"]
    track.knee_delay = 0.06
    assert gate(track).knee_delay == 0.06 and track.between(1, 2).knee_delay == 0.06
    assert station.score(track, base)["extra"]["knee_in_L"] < prompt - 1


def test_a_label_inside_the_known_error_is_a_close_call():
    near, far = component("Knee", "knee_in", 13, 1), component("Knee", "knee_in", 30, 1)
    assert close_call("landing", [near], "Knee") == ("Knee", -5, 7)
    assert close_call("landing", [far], "Knee") is None
    assert close_call("tuck_jump", [near], "Knee") is None      # never checked, so no number to give
    assert close_call("landing", [near], None) is None
