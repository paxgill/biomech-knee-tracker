"""One test per bug found in review, mostly with the second simulated person in body3d.py"""

import json
import os
import re
from datetime import datetime
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import main
from body3d import AIR, TAKEOFF, balance, body, landing, screen, squats, truth
from helpers import SLUGS, part, run
from screener import ui
from screener.findings import build_findings
from screener.geometry import L_ANK, R_ANK
from screener.history import _read_session, compare, load_sessions, print_history
from screener.output import save_session
from screener.scoring import MAIN, STEADY, WATCH, WORK, build_profile, label
from screener.session import Session, room_to_land
from screener.signals import jitter, jitter_left, lowpass
from screener.sources import DemoSource
from screener.stations import by_slug
from screener.synth import Figure, Person


# Labels

def items(**scores):
    return [{"key": k, "name": k, "score": v} for k, v in scores.items()]


def test_label_is_the_worst_of_the_average_and_every_main_measure():
    assert label(10, items(knee_in=5, timing=20)) == (STEADY, None)
    assert label(10, items(knee_in=35)) == (WATCH, "knee_in")
    assert label(10, items(knee_in=90, trunk=40)) == (WORK, "knee_in")
    assert label(10, items(timing=59)) == (STEADY, None)
    assert label(10, items(timing=90)) == (WATCH, "timing")
    assert label(70, items(knee_in=90)) == (WORK, None)
    assert label(None, items(knee_in=90))[0] == "Not measured"


@pytest.mark.parametrize("slug", ["landing", "deep_squat", "single_leg_squat_l", "tuck_jump"])
def test_one_bad_knee_is_never_labelled_steady(slug):
    result = run(slug, Person(knee_in_l=22), noise=1.0)
    assert part(result, "knee_in")["score"] > 60
    assert result["band"] == WORK and result["band_from"] == "Knee moving inward"
    assert "Even" not in " ".join(result["flags"]) and "Good control" not in " ".join(result["flags"])


@pytest.mark.parametrize("slug", SLUGS)
@pytest.mark.parametrize("person", [Person(knee_in_l=14), Person(knee_in_r=14, lean_deg=11), Person(hip_drop_cm=4.5)])
def test_a_flagged_main_measure_always_shows_in_label_and_notes(slug, person):
    result = run(slug, person)
    high = [c for c in result["components"] if c["key"] in MAIN and (c["score"] or 0) >= 30]
    praise = ("Even, controlled", "Good control", "Soft, even", "Consistent landings")
    if high:
        assert result["band"] != STEADY
        assert not any(f.startswith(praise) for f in result["flags"])


def test_a_good_test_cannot_cancel_a_bad_knee_in_the_profile():
    bad, fine = run("single_leg_squat_l", Person(knee_in_l=24)), run("single_leg_squat_r")
    squat, reach = run("deep_squat", Person(knee_in_l=24)), run("overhead_reach")
    results = [bad, fine, squat, run("landing"), run("tuck_jump"), reach]
    profile = build_profile(results)
    knees = next(m for m in profile["metrics"] if m["key"] == "knee_valgus")
    assert knees["score"] == pytest.approx(part(squat, "knee_in")["score"]) and knees["band"] == WORK
    assert profile["composite"] < 60
    assert profile["composite_band"] == WORK and profile["composite_band_from"]
    assert build_findings(results, profile)["work"]


def test_no_hops_on_one_leg_keeps_the_overall_label_from_being_steady():
    results = [run(s, Person(hop_l_cm=0.5)) for s in SLUGS]
    profile = build_profile(results)
    assert profile["hop"]["no_hop_side"] == "L" and profile["composite_band"] != STEADY


@pytest.mark.parametrize("depth", [0.30, 0.42])
@pytest.mark.parametrize("turn,flagged", [(0, False), (3, False), (7, True)])
def test_knees_closing_in_agrees_with_the_angle(depth, turn, flagged):
    """Ordinary knees (under about 11 deg) used to be flagged here, though the angle was fine.

    Uses the rigid 3D legs. The flat figure in synth.py squashes the thigh, which shrinks the distance.
    """
    result, _ = screen("deep_squat", squats, 22, turn=(turn, turn), depth=depth, noise=1.0)
    assert (part(result, "knee_in")["score"] >= 30) is flagged
    assert (part(result, "knee_track")["score"] >= 30) is flagged
    assert (result["band"] != STEADY) is flagged


# Measurements, against the second simulated person

@pytest.mark.parametrize("turn", [(15, -10), (-10, 15)])
def test_knees_match_a_perspective_3d_person(turn):
    result, clean = screen("landing", landing, 5, turn=turn, noise=1.0, fps=60)
    touch, deep = int((TAKEOFF + AIR) * 60), int((TAKEOFF + AIR + 0.24) * 60)
    assert result["extra"]["contact_s"] == pytest.approx(TAKEOFF + AIR, abs=0.04)
    for side in "LR":
        expected = truth(clean[deep], side) - truth(clean[touch], side)
        assert abs(expected) > 15
        assert result["extra"][f"knee_in_{side}"] == pytest.approx(expected, abs=6)


def test_shaky_tracking_still_finds_the_first_landing():
    """The floor level was once taken from after the jump, so the second landing got scored"""
    for seed in range(10):
        result, _ = screen("landing", landing, 5, turn=(15, 0), noise=5.0, seed=seed)
        assert result["extra"]["contact_s"] == pytest.approx(TAKEOFF + AIR, abs=0.08), seed
        assert result["band"] == WORK, seed


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_tracking_noise_is_not_counted_as_sway(fps):
    true_speed = 100 * np.abs(np.diff([balance(t / 200, 0.01)[23, 0] for t in range(3000)])).sum() / 15
    for noise in (0, 1, 3):
        still, _ = screen("balance_hop_l", balance, 15, noise=noise, fps=fps)
        assert part(still, "sway_speed")["value"] < 1.2 and still["band"] == STEADY
    for noise in (0, 1, 3) if fps >= 30 else (0, 1):
        moving, _ = screen("balance_hop_l", balance, 15, sway=0.01, noise=noise, fps=fps)
        assert part(moving, "sway_speed")["value"] == pytest.approx(true_speed, abs=0.5)


def test_noise_is_not_counted_as_knee_wobble():
    scores = [part(screen("landing", landing, 5, noise=3.0, seed=s)[0], "wobble")["score"] for s in range(10)]
    assert np.mean(np.array(scores) >= 30) <= 0.1


def test_jitter_size_is_recovered_and_predicted_after_filtering():
    t = np.arange(0, 60, 1 / 30)
    noise = np.random.default_rng(3).normal(0, 2, len(t))
    assert jitter(100 * np.sin(2 * t) + noise) == pytest.approx(2, rel=0.12)
    assert np.std(lowpass(noise, 4, 30)) == pytest.approx(jitter_left(2, 4, 30), rel=0.12)
    speed = np.std(np.diff(lowpass(noise, 4, 30)) * 30)
    assert speed == pytest.approx(jitter_left(2, 4, 30, speed=True), rel=0.12)


def test_shaky_and_jumping_tracking_are_mentioned():
    assert any("shaky" in n for n in run("deep_squat", noise=5.0)["quality_notes"])
    assert run("deep_squat", noise=1.0)["quality"] == "good"

    def second_person(track):
        track.xy[100:104] += [300, 0]
        track.xy[200:204] += [300, 0]

    result = run("deep_squat", change=second_person)
    assert result["quality"] == "partial" and "only person" in " ".join(result["quality_notes"])
    for slug in SLUGS:
        assert "only person" not in " ".join(run(slug, fps=15)["quality_notes"])


# The room, the keyboard and broken files

def test_landing_needs_floor_in_front_of_you():
    p = body()[:, :2] * [300, -300] + [640, 650]
    assert not room_to_land((p, None), 640, 0.2) and room_to_land((p, None), 720, 0.2)
    result = run("landing", change=lambda t: t.vis.__setitem__((slice(40, None), [L_ANK, R_ANK]), 0))
    assert result["total"] is None and "feet were out of the picture" in result["flags"][0]


def test_ctrl_c_keeps_finished_tests():
    source = DemoSource(draw=False)

    def keys(canvas):
        if source.scene[0] == "result":
            raise KeyboardInterrupt

    session = Session([by_slug()["overhead_reach"], by_slug()["landing"]], source, source, ui.NoWindow(keys),
                      hands_free=True, ready_s=0.5, log=lambda *a: None)
    assert session.run() is True and list(session.results) == ["overhead_reach"]


def test_unwritable_folder_is_caught_before_the_session(tmp_path, capsys):
    taken = tmp_path / "file"
    taken.write_text("not a folder")
    assert main.main(["--demo", "--headless", "--out", str(taken)]) == 1
    assert "can't save to" in capsys.readouterr().out


def test_a_finished_session_is_saved_elsewhere_if_the_folder_fails(tmp_path, monkeypatch, capsys):
    import screener.output
    real = screener.output.save_session

    def full_disk(root, *args, **kwargs):
        if root == "gone":
            raise OSError(28, "No space left on device")
        return real(str(tmp_path), *args, **kwargs)

    monkeypatch.setattr(screener.output, "save_session", full_disk)
    args = SimpleNamespace(out="gone", no_open=True, headless=True)
    meta = {"when": datetime(2026, 5, 1), "source": "demo", "side_check": "confirmed", "leg_cm": 85.0}
    assert main.finish(args, {"overhead_reach": run("overhead_reach")}, {}, meta, past=[]) == 0
    assert "No space left" in capsys.readouterr().out and any(tmp_path.glob("*/report.html"))


def test_a_file_that_is_not_a_model_is_a_clear_message(tmp_path, capsys):
    model, clip = tmp_path / "fake.task", tmp_path / "a.mp4"
    model.write_text("hello")
    clip.write_bytes(b"x")
    assert main.main(["--video", str(clip), "--station", "landing", "--model", str(model), "--out", str(tmp_path)]) == 1
    assert "isn't a working pose model" in capsys.readouterr().out


def test_one_broken_video_does_not_stop_the_batch(tmp_path, capsys):
    clips, out = tmp_path / "clips", tmp_path / "out"
    clips.mkdir()
    (clips / "deep_squat.mp4").write_bytes(b"broken")
    video = cv2.VideoWriter(str(clips / "landing.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    if not video.isOpened():
        pytest.skip("this OpenCV build can't write mp4")
    for _ in range(20):
        video.write(np.zeros((48, 64, 3), np.uint8))
    video.release()
    assert main.main(["--batch", str(clips), "--no-open", "--out", str(out)]) == 0
    assert "Couldn't open video" in capsys.readouterr().out
    assert [r["slug"] for r in json.loads(next(out.glob("*/session.json")).read_text())["results"]] == ["landing"]


@pytest.mark.parametrize("where,value", [
    (("when",), "2026-01-01T00:00:00+00:00"), (("source",), None), (("profile", "metrics", 0, "score"), "x"),
    (("results", 0, "sides"), None), (("results", 0, "sides", "Side reach"), 3),
    (("results", 0, "sides", "Side reach", "L"), [1]), (("results", 0), None), ((), [])])
def test_damaged_history_never_stops_the_program(tmp_path, where, value, capsys):
    meta = {"when": datetime(2026, 5, 1), "source": "camera", "side_check": "confirmed", "leg_cm": 85.0}
    folder = save_session(str(tmp_path), {"overhead_reach": run("overhead_reach")}, {}, meta, log=lambda *a: None)
    path = os.path.join(folder, "session.json")
    current = _read_session(path)
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if where:
        spot = data
        for step in where[:-1]:
            spot = spot[step]
        spot[where[-1]] = value
    else:
        data = value
    other = tmp_path / "20260601_000000"
    other.mkdir()
    (other / "session.json").write_text(json.dumps(data))
    sessions = load_sessions(str(tmp_path))
    assert sessions and sessions[0]["when"].tzinfo is None
    print_history(sessions)
    compare(current, sessions)


def test_report_says_what_set_the_overall_label(tmp_path):
    results = {s: run(s, Person(knee_in_l=24)) for s in SLUGS}
    meta = {"when": datetime(2026, 5, 1), "source": "camera", "side_check": "confirmed", "leg_cm": 85.0}
    folder = save_session(str(tmp_path), results, {}, meta, log=lambda *a: None)
    with open(os.path.join(folder, "report.html"), encoding="utf-8") as handle:
        page = handle.read()
    assert re.search(r'class="verdict">Work on this because of: ', page)
    assert "label set by knee moving inward" in page


@pytest.mark.parametrize("person,title", [
    (Person(knee_in_l=22), "Your left knee moved inward"), (Person(knee_in_r=22), "Your right knee moved inward"),
    (Person(knee_in_l=22, knee_in_r=22), "Your knees moved inward")])
def test_findings_name_the_knee_that_moved(person, title):
    results = [run("deep_squat", person), run("landing", person), run("single_leg_squat_l", person)]
    titles = [f["title"] for f in build_findings(results, build_profile(results))["work"]]
    assert title in titles
