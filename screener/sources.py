"""Where pictures come from: a webcam, a video file or the simulated person.

read() returns (frame, seconds). Frames are raw, never mirrored.
"""

import time

import cv2
import numpy as np

from .synth import Figure, Person, draw_figure

LOST_AFTER_S = 2.0


class CameraLost(Exception):
    """The camera stopped giving pictures"""


class CameraSource:
    """A webcam. Gives up after two seconds without a picture."""

    def __init__(self, capture, mirrored=False, clock=time.monotonic, sleep=time.sleep):
        self.capture, self.mirrored = capture, mirrored
        self._clock, self._sleep = clock, sleep

    @classmethod
    def open(cls, index=0, mirrored=False):
        capture = cv2.VideoCapture(index)
        if not capture.isOpened():
            capture.release()
            return None
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        capture.set(cv2.CAP_PROP_FPS, 60)
        return cls(capture, mirrored)

    def cue(self, slug, phase):
        """Told what's happening on screen. Only the simulated person cares."""

    def read(self):
        failing_since = None
        while True:
            ok, frame = self.capture.read()
            now = self._clock()
            if ok and frame is not None and frame.size:
                return (cv2.flip(frame, 1) if self.mirrored else frame), now
            failing_since = failing_since if failing_since is not None else now
            if now - failing_since > LOST_AFTER_S:
                raise CameraLost("The camera stopped sending pictures.")
            self._sleep(0.02)

    def close(self):
        self.capture.release()


def video_frames(path, mirrored=False, fps=None):
    """Yields (frame, seconds) from a video file.

    fps overrides the file's own rate, for slow-motion clips saved at 30.
    """
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError(f"Couldn't open video: {path}")
    try:
        rate = fps or capture.get(cv2.CAP_PROP_FPS)
        if not rate or not np.isfinite(rate) or rate <= 0 or rate > 1000:
            rate = 30.0
        last, i = -1.0, 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            t = i / rate
            if not fps:
                # phones record at a varying rate, so trust the file's own times when they rise
                stamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if np.isfinite(stamp) and stamp > last:
                    t = stamp
            t = max(t, last + 1e-3)
            last, i = t, i + 1
            yield (cv2.flip(frame, 1) if mirrored else frame), t
    finally:
        capture.release()


class DemoSource:
    """The simulated person, acting out whatever test is on screen.

    Also stands in for the pose detector, since it knows where its joints are.
    """

    def __init__(self, person=None, fps=30.0, noise_px=1.0, speed=None, draw=True, size=(1280, 720)):
        self.figure = Figure(person or Person(), *size)
        self.fps, self.noise, self.speed, self.draw = fps, noise_px, speed, draw
        self.mirrored = False
        self.t = 0.0
        self.scene, self.began = ("stand", "stand"), 0.0
        self.rng = np.random.default_rng(7)
        self.points = None
        self._blank = np.zeros((size[1], size[0], 3), np.uint8)

    def cue(self, slug, phase):
        self.scene, self.began = (slug, phase), self.t

    def read(self):
        self.t += 1.0 / self.fps
        if self.speed:
            time.sleep(1.0 / (self.fps * self.speed))
        points = self.figure.at(*self.scene, self.t - self.began)
        self.points = points + self.rng.normal(0, self.noise, points.shape)
        frame = (draw_figure(points, self.figure.width, self.figure.height)
                 if self.draw else self._blank)
        return frame, self.t

    def detect(self, frame, t):
        return self.points.copy(), np.ones(len(self.points))

    def close(self):
        pass
