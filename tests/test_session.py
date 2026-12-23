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
    return Session(stations, source, source, ui.NoWindow(keys), log=lambda *a: None, **options)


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


def test_missing_model_is_a_clear_message(capsys):
    assert main.main(["--model", "full"]) == 1
    assert "Download it from" in capsys.readouterr().out
