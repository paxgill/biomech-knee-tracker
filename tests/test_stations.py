import numpy as np
import pytest

from helpers import SLUGS, part, run
from screener.geometry import L_ANK, L_WRIST, R_ANK, make_baseline
from screener.stations import by_slug
from screener.synth import Figure, Person, record

KNEE_TESTS = ["landing", "deep_squat", "single_leg_squat_l", "single_leg_squat_r", "tuck_jump"]


def knees(result):
    e = result["extra"]
    if "knee_in" in e:
        return {result["side"]: e["knee_in"]}
    return {"L": e["knee_in_L"], "R": e["knee_in_R"]}


@pytest.mark.parametrize("fps", [20, 30, 60, 120])
@pytest.mark.parametrize("slug", KNEE_TESTS)
def test_knee_angle_has_the_right_size_side_and_sign(slug, fps):
    found = knees(run(slug, Person(knee_in_l=16, knee_in_r=-12), fps=fps))
    for side, truth in (("L", 16), ("R", -12)):
        if side in found:
            assert found[side] == pytest.approx(truth, abs=4), side


@pytest.mark.parametrize("slug", KNEE_TESTS)
def test_knees_out_never_scores_as_knees_in(slug):
    inward = part(run(slug, Person(knee_in_l=18, knee_in_r=18)), "knee_in")["score"]
    outward = part(run(slug, Person(knee_in_l=-18, knee_in_r=-18)), "knee_in")["score"]
    assert inward > 40 and outward == 0


def test_one_knee_in_is_not_cancelled_by_the_other_going_out():
    assert part(run("landing", Person(knee_in_l=20, knee_in_r=-20)), "knee_in")["score"] > 50


@pytest.mark.parametrize("slug", SLUGS)
def test_a_tidy_mover_looks_steady_even_with_tracking_noise(slug):
    for seed in range(4):
        result = run(slug, noise=1.0, seed=seed)
        assert result["total"] is not None and result["total"] < 30, result["components"]


def test_landing_timing_gap_and_leading_foot():
    result = run("landing", Person(foot_gap_ms=100))
    assert result["extra"]["timing_ms"] == pytest.approx(100, abs=25)
    assert result["extra"]["lead"] == "left"
    quiet = [part(run("landing", noise=2.0, seed=s), "timing")["score"] for s in range(20)]
    assert np.mean([q > 30 for q in quiet]) <= 0.1


def test_landing_contact_is_foot_contact_not_the_bottom():
    # the simulated feet touch down 1.9 s in, and the crouch is deepest 0.22 s later
    extra = run("landing", fps=60)["extra"]
    assert extra["contact_s"] == pytest.approx(1.9, abs=0.05)
    assert extra["deepest_s"] == pytest.approx(2.125, abs=0.05)


@pytest.mark.parametrize("slug", SLUGS)
def test_standing_still_is_not_measured_never_zero(slug):
    station, figure = by_slug()[slug], Figure()
    track = record(figure, seconds=20, noise_px=0.5)
    result = station.score(track, make_baseline(record(figure)))
    if slug.startswith("balance_hop"):
        # two feet down is noted, and no hops means no hop height
        assert result["extra"]["hop_height_norm"] is None
        assert result["quality"] != "good"
        return
    assert result["total"] is None and result["band"] == "Not measured"
    assert all(v is None for v in result["domain"].values())


@pytest.mark.parametrize("slug", SLUGS)
def test_missing_person_and_slow_camera_are_not_measured(slug):
    def vanish(track):
        track.vis[:] = 0

    for result in (run(slug, change=vanish), run(slug, fps=6)):
        assert result["total"] is None and result["quality"] == "poor"
        assert result["flags"][0].startswith("Not measured")


@pytest.mark.parametrize("slug", ["deep_squat", "single_leg_squat_l", "landing"])
def test_hidden_ankles_are_not_measured(slug):
    def hide(track):
        track.vis[:, [L_ANK, R_ANK]] = 0.1

    assert run(slug, change=hide)["total"] is None


def test_short_dropouts_lower_quality_but_still_score():
    def flicker(track):
        track.vis[::4] = 0

    result = run("deep_squat", Person(knee_in_l=15), change=flicker)
    assert result["quality"] == "partial"
    assert result["extra"]["knee_in_L"] == pytest.approx(15, abs=4)


def test_weights_are_really_used():
    result = run("deep_squat", Person(knee_in_l=22, squat_depth=0.25, lean_deg=12))
    expected = sum(c["score"] * c["weight"] for c in result["components"]) / sum(c["weight"] for c in result["components"])
    assert result["total"] == pytest.approx(expected)


def test_squat_counts_reps_and_depth():
    deep, shallow = run("deep_squat"), run("deep_squat", Person(squat_depth=0.2))
    assert deep["reps"] == shallow["reps"] == 5
    assert part(deep, "squat_depth")["score"] < 20 < 60 < part(shallow, "squat_depth")["score"]


@pytest.mark.parametrize("start,reps", [(2.0, 5), (3.0, 4)])      # the first squat is deepest at 2.5 s
def test_squat_already_moving_when_recording_starts(start, reps):
    result = run("deep_squat", Person(knee_in_l=15), change=lambda t: t.between(start, 99))
    assert result["reps"] == reps
    assert result["extra"]["knee_in_L"] == pytest.approx(15, abs=3)


@pytest.mark.parametrize("side", ["l", "r"])
def test_single_leg_hip_drop_and_wrong_leg(side):
    result = run(f"single_leg_squat_{side}", Person(hip_drop_cm=6))
    assert result["extra"]["hip_drop"] == pytest.approx(5.5, abs=1)
    for slug in (f"single_leg_squat_{side}", f"balance_hop_{side}"):
        wrong = run(slug, Person(wrong_leg=True, knee_in_l=20, knee_in_r=20))
        assert wrong["total"] is None and wrong["extra"]["wrong_leg"]
        assert "other leg" in wrong["flags"][0] or "right leg" in wrong["flags"][0] or "left leg" in wrong["flags"][0]


@pytest.mark.parametrize("fps", [30, 120])
def test_hop_height_averages_and_has_an_error(fps):
    extra = run("balance_hop_l", Person(hop_l_cm=15), fps=fps)["extra"]
    assert extra["hop_height_norm"] * 85 == pytest.approx(15, abs=1.5)
    assert len(extra["hop_rises_norm"]) == 3 and extra["hop_error_norm"] > 0


def test_still_balance_with_jitter_is_steady_at_any_frame_rate():
    scores = [run("balance_hop_l", Person(sway_cm=0), fps=fps, noise=1.0)["total"] for fps in (20, 30, 60)]
    assert max(scores) < 30
    assert run("balance_hop_l", Person(sway_cm=3))["total"] > 60


def test_tuck_jump_form_slip():
    steady, slipping = run("tuck_jump", noise=1.0), run("tuck_jump", Person(tuck_slip=25))
    assert steady["reps"] >= 10
    assert part(steady, "fatigue")["score"] == 0
    assert part(slipping, "fatigue")["score"] > 50


def test_overhead_arms_down_is_not_a_good_reach():
    def arms_down(track):
        track.xy[:] = Figure()._pose(arms="down")

    assert part(run("overhead_reach", change=arms_down), "reach_height")["score"] is None


def test_overhead_uneven_reach():
    result = run("overhead_reach", Person(arm_up_r=0.8, reach_r=0.7))
    assert part(result, "wrist_level")["score"] > 60
    assert part(result, "side_reach")["score"] > 50
    assert "right" in " ".join(result["flags"])
    hidden = run("overhead_reach", change=lambda t: t.vis.__setitem__((slice(None), L_WRIST), 0))
    assert hidden["total"] is None
