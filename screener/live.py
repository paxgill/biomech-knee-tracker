"""Camera, pose model and screen side by side instead of one after the other.

One thread keeps the newest picture, another runs the pose model on it, and the session
draws the last result meanwhile. A picture, its time and its landmarks travel as one item
the whole way, so a result can never end up with another picture's time.
"""

import threading
import time

from .sources import CameraLost

WAIT_S = 5.0        # longer than the camera's own limit, so its message comes first


class _Slot:
    """Holds one item. put() replaces it, or waits its turn with keep=True."""

    def __init__(self):
        self.item, self.error, self.closed = None, None, False
        self.ready = threading.Condition()

    def put(self, item, keep=False):
        with self.ready:
            while keep and self.item is not None and not self.closed:
                self.ready.wait(0.1)
            self.item = item
            self.ready.notify_all()

    def take(self, timeout):
        with self.ready:
            self.ready.wait_for(lambda: self.item is not None or self.error or self.closed, timeout)
            item, self.item = self.item, None
            self.ready.notify_all()
            if item is None and self.error:
                raise self.error
            return item

    def stop(self, error=None):
        with self.ready:
            self.closed, self.error = True, self.error or error
            self.ready.notify_all()


class LivePipeline:
    """Stands in for both the source and the detector of a session.

    read() hands out a picture that already has its landmarks, and detect() returns them.
    """

    def __init__(self, source, detector):
        self.source, self.detector = source, detector
        self._frames, self._found = _Slot(), _Slot()
        self._current = None
        self._lock = threading.Lock()       # held while the model runs or restarts
        self._generation = 0                # goes up when older pictures stop being valid
        self.delay_s = 0.0                  # picture taken to landmarks ready, last frame
        self._threads = [threading.Thread(target=self._grab, daemon=True),
                         threading.Thread(target=self._track, daemon=True)]
        for thread in self._threads:
            thread.start()

    def _grab(self):
        try:
            while not self._frames.closed:
                generation = self._generation
                frame, t = self.source.read()
                self._frames.put((generation, frame, t))
        except Exception as error:
            self._frames.stop(error)

    def _track(self):
        try:
            while not self._found.closed:
                item = self._frames.take(0.2)
                if item is None:
                    continue
                generation, frame, t = item
                with self._lock:
                    if generation != self._generation:
                        continue
                    found = self.detector.detect(frame, t)
                # waits if the last one hasn't been used, so nothing tracked is thrown away
                self._found.put((generation, frame, t, found), keep=True)
        except Exception as error:
            self._found.stop(error)

    @property
    def knee_delay(self):
        return getattr(self.detector, "knee_delay", 0.0)

    @property
    def mirrored(self):
        return self.source.mirrored

    @mirrored.setter
    def mirrored(self, value):
        self.source.mirrored = value
        self.restart()

    def restart(self):
        """Fresh tracker. Pictures already on their way are dropped."""
        with self._lock:
            self._generation += 1
            if hasattr(self.detector, "restart"):
                self.detector.restart()

    def go_faster(self):
        """Lets the detector change to its lighter model"""
        with self._lock:
            self._generation += 1
            return self.detector.go_faster()

    def lock(self):
        """From here on only the person being followed now counts"""
        getattr(self.detector, "lock", lambda: None)()

    def unlock(self):
        getattr(self.detector, "unlock", lambda: None)()

    def cue(self, slug, phase):
        self.source.cue(slug, phase)

    def read(self):
        waited = time.monotonic()
        while True:
            item = self._found.take(0.5)
            if item is not None and item[0] == self._generation:
                self._current = item
                self.delay_s = time.monotonic() - item[2]
                return item[1], item[2]
            if item is not None:
                waited = time.monotonic()
            elif time.monotonic() - waited > WAIT_S:
                raise CameraLost("The camera stopped sending pictures.")

    def detect(self, frame, t):
        _, own_frame, own_t, found = self._current
        if frame is not own_frame or t != own_t:
            raise RuntimeError("asked for landmarks of a different picture")
        return found

    def close(self):
        self._frames.stop()
        self._found.stop()
        for thread in self._threads:
            thread.join(timeout=3.0)
        getattr(self.detector, "close", lambda: None)()
