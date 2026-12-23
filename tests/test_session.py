"""The whole guided session with a pretend camera, person and keyboard"""

import json
import os

import numpy as np
import pytest

import main
from screener import ui
from screener.session import Session, framing
from screener.sources import CameraLost, CameraSource, DemoSource
from screener.stations import by_slug
from screener.synth import Figure, Person


def session(slugs, keys=None, source=None, **options):
    source = source or DemoSource(draw=False)
    stations = [by_slug()[s] for s in slugs]
    options.setdefault("ready_s", 1.0)
    return Session(stations, source, source, ui.NoWindow(keys, every=20), log=lambda *a: None, **options)


def presses(source, script):
    """Presses script[scene] once each time that scene has been up for half a second"""
    seen = {}

    def keys(canvas):
        scene = source.scene[0]
        if source.began != seen.get("began"):
            seen.update(began=source.began, done=False)
        if not seen["done"] and source.t - source.began > 0.5 and script.get(scene):
            seen["done"] = True
            queue = script[scene]
            return queue.pop(0) if isinstance(queue, list) else queue
        return None

    return keys


def test_full_session_with_key_presses():
    source = DemoSource(Person(knee_in_l=18), draw=False)
    s = session(list(by_slug()), presses(source, {"setup": "space", "instructions": "space", "result": "space"}), source)
    assert s.run() is True
    assert list(s.results) == list(by_slug())
    assert s.side_check == "confirmed"
    assert all(r["quality"] == "good" for r in s.results.values())
    assert s.results["single_leg_squat_l"]["extra"]["knee_in"] == pytest.approx(18, abs=4)
    assert abs(s.results["single_leg_squat_r"]["extra"]["knee_in"]) < 4


def test_skip_and_redo():
    source = DemoSource(draw=False)
    keys = presses(source, {"setup": "space", "instructions": ["s", "space", "space"], "result": ["r", "space"]})
    s = session(["landing", "overhead_reach"], keys, source)
    assert s.run()
    assert list(s.results) == ["overhead_reach"]


def test_skip_during_a_recording():
    source = DemoSource(draw=False)
    s = session(["deep_squat"], presses(source, {"setup": "space", "instructions": "space", "deep_squat": "s"}), source)
    assert s.run() is False and not s.results


def test_q_quits_at_once_when_there_is_nothing_to_lose():
    s = session(["landing"], lambda c: "q")
    assert s.run() is False


@pytest.mark.parametrize("answer,kept", [("q", False), ("s", True)])
def test_q_asks_before_throwing_tests_away(answer, kept):
    source = DemoSource(draw=False)
    state = {"asked": False}
    normal = presses(source, {"setup": "space", "instructions": "space"})

    def keys(canvas):
        if state["asked"]:
            return answer
        if source.scene[0] == "result":
            state["asked"] = True
            return "q"
        return normal(canvas)

    s = session(["overhead_reach", "deep_squat"], keys, source)
    assert s.run() is kept
    assert len(s.results) == 1


def test_carrying_on_after_q_starts_an_interrupted_recording_over():
    source = DemoSource(draw=False)
    log, state = [], {"asked": None, "done": False}

    def keys(canvas):
        if state["asked"] is not None and not state["done"] and source.t - state["asked"] > 15:
            state["done"] = True        # answered after 15 seconds, longer than the test itself
            return "c"
        if state["asked"] is None and source.scene[0] == "tuck_jump" and source.t - source.began > 4:
            state["asked"] = source.t
            return "q"
        return None

    s = session(["overhead_reach", "tuck_jump"], keys, source, hands_free=True)
    s.log = log.append
    assert s.run() is True
    assert any("starts over" in line for line in log)
    assert s.results["tuck_jump"]["quality"] == "good"


def test_the_result_card_waits_while_the_quit_question_is_up():
    source = DemoSource(draw=False)
    state = {"asked": None, "answered": None, "next": None}

    def keys(canvas):
        if state["asked"] is None and source.scene[0] == "result":
            state["asked"] = source.t
            return "q"
        if state["asked"] and not state["answered"] and source.t - state["asked"] > 20:
            state["answered"] = source.t
            return "c"
        if state["answered"] and not state["next"] and source.scene[0] == "instructions":
            state["next"] = source.t
        return None

    assert session(["overhead_reach", "deep_squat"], keys, source, hands_free=True).run()
    assert state["next"] - state["answered"] > 4


def test_a_redo_that_is_not_finished_keeps_the_first_result():
    source = DemoSource(draw=False)
    s = session(["overhead_reach"], presses(source, {"setup": "space", "instructions": ["space", "s"], "result": "r"}), source)
    assert s.run() is True
    assert s.results["overhead_reach"]["band"] != "Not measured"


def test_closing_the_window_keeps_finished_tests():
    source = DemoSource(draw=False)
    s = session(["overhead_reach", "deep_squat"], lambda c: "closed" if source.scene[0] == "result" else None,
                source, hands_free=True)
    assert s.run() is True


class MirroringCamera(DemoSource):
    """A camera that flips its picture, so a real detector would swap the labels"""

    def detect(self, frame, t):
        xy, vis = super().detect(frame, t)
        if self.mirrored:       # the app has worked it out and flips it back
            return xy, vis
        pairs = np.arange(33)
        for a in range(11, 32, 2):
            pairs[a], pairs[a + 1] = a + 1, a
        xy = xy.copy()
        xy[:, 0] = self.figure.width - xy[:, 0]
        return xy[pairs], vis

    def read(self):
        out = super().read()
        if self.scene[0] == "side_check":
            # follows the instructions: left hand, down, then right hand
            u = (self.t - self.began) % 6
            arms = "wave_l" if 1 < u < 2.2 else "wave_r" if 3 < u else "down"
            self.points = self.figure._pose(arms=arms)
        return out


def test_a_mirroring_camera_is_caught_and_fixed():
    s = session(["single_leg_squat_l"], source=MirroringCamera(Person(knee_in_l=18), draw=False), hands_free=True)
    assert s.run()
    assert s.side_check == "corrected" and s.source.mirrored
    assert s.results["single_leg_squat_l"]["extra"]["knee_in"] == pytest.approx(18, abs=4)


class DyingCamera(DemoSource):
    def read(self):
        if self.scene[0] == "deep_squat" and self.t - self.began > 3:
            raise CameraLost("The camera stopped sending pictures.")
        return super().read()


def test_camera_dying_keeps_finished_tests():
    s = session(["overhead_reach", "deep_squat"], source=DyingCamera(draw=False), hands_free=True)
    assert s.run() is True
    assert list(s.results) == ["overhead_reach"] and "camera" in s.stopped.lower()


def test_dead_camera_gives_up_instead_of_looping():
    class Dead:
        def read(self):
            return False, None

        def release(self):
            pass

    now = [0.0]
    source = CameraSource(Dead(), clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
    with pytest.raises(CameraLost):
        source.read()
    assert now[0] < 3


def test_mirrored_camera_is_flipped_back_before_detection():
    class One:
        def read(self):
            picture = np.zeros((4, 6, 3), np.uint8)
            picture[:, 0] = 255
            return True, picture

    frame, _ = CameraSource(One(), mirrored=True).read()
    assert frame[0, -1, 0] == 255 and frame[0, 0, 0] == 0


def test_framing_hints():
    p, vis = Figure().stand(), np.ones(33)
    assert framing((p, vis), 1280, 720)[0]
    assert framing(None, 1280, 720)[1] == "Step into the picture"
    low = p + [0, 200]
    assert "feet" in framing((low, vis), 1280, 720)[1]
    small = (p - [640, 360]) * 0.3 + [640, 360]
    assert "closer" in framing((small, vis), 1280, 720)[1]


def test_demo_command_writes_everything(tmp_path):
    assert main.main(["--demo", "--headless", "--out", str(tmp_path)]) == 0
    folder = next(tmp_path.iterdir())
    names = set(os.listdir(folder))
    assert {"report.html", "session.json", "profile.png", "profile.csv", "landing_detail.png"} <= names
    assert {f"{s}.csv" for s in by_slug()} <= names
    page = (folder / "report.html").read_text(encoding="utf-8")
    assert "simulated person" in page
    assert json.loads((folder / "session.json").read_text())["source"] == "demo"


def test_no_camera_is_a_clear_message(monkeypatch, capsys):
    monkeypatch.setattr(CameraSource, "open", classmethod(lambda cls, *a: None))
    assert main.main(["--camera", "7"]) == 1
    assert "couldn't open camera 7" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["full", "heavy"])
def test_missing_model_is_a_clear_message(name, monkeypatch, capsys):
    monkeypatch.setattr(main, "HERE", "/nowhere")
    assert main.find_model(name) is None
    said = capsys.readouterr().out
    assert f"pose_landmarker_{name}/" in said and "lite" in said


@pytest.mark.parametrize("fps,changes", [(12, 1), (30, 0)])
def test_a_slow_computer_changes_to_the_lighter_model_once(fps, changes):
    class Slow(DemoSource):
        swaps = 0

        def go_faster(self):
            self.swaps += 1
            return self.swaps == 1

    source = Slow(draw=False, fps=fps)
    s = session(["overhead_reach"], presses(source, {}), source)
    s.screen.keys = lambda canvas: "space" if source.t > 9 else None
    s._setup()
    assert source.swaps >= 1 if changes else source.swaps == 0


def test_the_first_screen_only_ticks_what_it_can_see():
    """An empty room used to get ticks for facing the camera and for room to raise your arms"""
    source, shown = DemoSource(draw=False), []
    source.detect = lambda frame, t: None
    s = session(["landing"], source=source)

    def show(screen, frame, points, checks, *rest, **options):
        shown.append({label: ok for ok, label, _ in checks})
        return "closed"

    s.screen.show = show
    s.run()
    assert not any(shown[0][x] for x in ("Whole body in the picture", "Facing the camera", "Room to raise your arms"))
