"""The threaded camera and pose pipeline: every picture must keep its own time and landmarks"""

import threading
import time

import numpy as np
import pytest

from screener import ui
from screener.live import LivePipeline
from screener.session import Session
from screener.sources import CameraLost, DemoSource
from screener.stations import by_slug
from screener.synth import Person


class NumberedCamera:
    """Every picture holds its own number, and its time is that number over 1000"""

    def __init__(self, delays, stop_after=None):
        self.n, self.mirrored, self.delays, self.stop_after = 0, False, delays, stop_after

    def cue(self, slug, phase):
        pass

    def read(self):
        time.sleep(self.delays[self.n % len(self.delays)])
        self.n += 1
        if self.stop_after and self.n > self.stop_after:
            raise CameraLost("The camera stopped sending pictures.")
        return np.full((2, 2), self.n + (100000 if self.mirrored else 0)), self.n / 1000


class NumberReader:
    """Pretend pose model that answers with the number in the picture, after an uneven wait"""

    def __init__(self, delays):
        self.delays, self.calls, self.restarts = delays, 0, 0

    def detect(self, frame, t):
        self.calls += 1
        time.sleep(self.delays[self.calls % len(self.delays)])
        return int(frame[0, 0])

    def restart(self):
        self.restarts += 1


@pytest.mark.parametrize("camera,model,screen", [((.001,), (.004, 0, .009), 0), ((.006, 0), (.001,), 0),
                                                 ((.001, .003), (0, .002), .005)])
def test_picture_time_and_landmarks_always_belong_together(camera, model, screen):
    live = LivePipeline(NumberedCamera(camera), NumberReader(model))
    try:
        last = 0
        for _ in range(120):
            frame, t = live.read()
            number = live.detect(frame, t)
            assert number == frame[0, 0] == round(t * 1000)
            assert number > last        # in order, never twice
            last = number
            time.sleep(screen)
        with pytest.raises(RuntimeError):
            live.detect(frame, t + 0.001)
    finally:
        live.close()
    assert not any(thread.is_alive() for thread in live._threads)


def test_old_pictures_are_dropped_when_the_mirror_setting_changes():
    detector = NumberReader((.003,))
    live = LivePipeline(NumberedCamera((.001,)), detector)
    try:
        live.read()
        live.mirrored = True
        assert detector.restarts == 1 and live.source.mirrored
        for _ in range(20):
            frame, t = live.read()
            assert live.detect(frame, t) == frame[0, 0] > 100000
    finally:
        live.close()


def test_a_lost_camera_reaches_the_session():
    live = LivePipeline(NumberedCamera((0,), stop_after=5), NumberReader((0,)))
    try:
        with pytest.raises(CameraLost):
            for _ in range(20):
                live.read()
    finally:
        live.close()


def test_a_crash_in_the_model_is_not_hidden():
    class Broken(NumberReader):
        def detect(self, frame, t):
            raise ValueError("model broke")

    live = LivePipeline(NumberedCamera((0,)), Broken((0,)))
    try:
        with pytest.raises(ValueError, match="model broke"):
            live.read()
    finally:
        live.close()


def test_a_session_runs_through_the_pipeline():
    person, joints = DemoSource(Person(), draw=False), {}
    free = threading.Semaphore(2)       # keeps the simulated clock from outrunning the detector

    class Camera:
        mirrored = False
        cue = staticmethod(person.cue)

        def read(self):
            free.acquire(timeout=0.5)
            frame, t = person.read()
            joints[t] = person.points.copy()
            return frame, t

    class Detector:
        def detect(self, frame, t):
            free.release()
            return joints[t], np.ones(33)

    live = LivePipeline(Camera(), Detector())
    try:
        s = Session([by_slug()["overhead_reach"]], live, live, ui.NoWindow(), hands_free=True, ready_s=0.5,
                    log=lambda *a: None)
        assert s.run() and s.results["overhead_reach"]["total"] is not None
        assert np.all(np.diff(s.tracks["overhead_reach"].t) > 0)
    finally:
        live.close()
