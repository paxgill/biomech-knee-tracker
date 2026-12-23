"""Makes sure it's you being measured, and not someone who walked into the picture.

The pose model follows one body and will quietly change to another. So this keeps an eye on
where you were a moment ago, and every second looks at the rest of the picture for a second person.
"""

import threading

import numpy as np

from .geometry import BODY, L_ANK, L_HIP, L_KNEE, NOSE, R_ANK, R_HIP, R_KNEE

LOOK_EVERY_S = 1.0
LOOK_AGAIN_S = 0.5          # while someone is there
SMALLEST = 0.4              # someone under this share of your height is far behind you and no trouble
OTHER, MOVED = "other", "moved"


def height(xy):
    return max(xy[L_ANK, 1], xy[R_ANK, 1]) - xy[NOSE, 1]


def without(frame, xy):
    """The picture with a tracked person painted over"""
    x, pad = xy[list(BODY), 0], 0.08 * height(xy)
    left, right = max(0, int(x.min() - pad)), max(0, int(x.max() + pad))
    rest = frame.copy()
    rest[:, left:right] = 128
    return rest


class OnePerson:
    """Wraps a PoseDetector. detect() -> (points, visibility, turn, alert, since) or None.

    alert is OTHER when a second person is in view and MOVED when the tracking left your spot.
    since is the first moment that can't be trusted. While locked, those frames have no points.
    """

    def __init__(self, detector, every=LOOK_EVERY_S, background=True):
        self.detector, self.every, self.background = detector, every, background
        self._worker = None
        self._forget()
        self._locked = False

    def _forget(self):
        self._last = None               # (hips, leg length, seconds) of the last trusted frame
        self._away = None               # when the tracking left you
        self._trail = []                # the last few seconds of those, to go back to
        self._other_since = None
        self._clear = self._asked = None        # when nobody else was seen, and the last look
        self._round = getattr(self, "_round", 0) + 1    # answers from before a restart don't count

    knee_delay = property(lambda self: getattr(self.detector, "knee_delay", 0.0))

    def restart(self):
        self.detector.restart()
        self._forget()

    def go_faster(self):
        return self.detector.go_faster()

    def lock(self):
        self._locked = True

    def unlock(self):
        self._locked, self._away = False, None

    # Looking for a second person

    def _look(self, frame, xy, t, round_):
        other = self.detector.somebody_else(without(frame, xy))
        there = other is not None and height(other) >= SMALLEST * height(xy)
        if round_ != self._round:
            return
        if not there:
            self._clear, self._other_since = t, None
        elif self._other_since is None:
            self._other_since = self._clear if self._clear is not None else t - self.every

    def _maybe_look(self, frame, xy, t):
        wait = self.every if self._other_since is None else min(self.every, LOOK_AGAIN_S)
        if (self._asked is not None and 0 <= t - self._asked < wait) or (self._worker and self._worker.is_alive()):
            return
        self._asked = t
        if not self.background:
            self._look(frame, xy, t, self._round)
            return
        self._worker = threading.Thread(target=self._look, args=(frame, xy, t, self._round), daemon=True)
        self._worker.start()

    def close(self):
        if self._worker:
            self._worker.join(timeout=3.0)

    # Staying with you

    @staticmethod
    def _place(xy):
        legs = [np.linalg.norm(xy[a] - xy[b]) for a, b in ((L_HIP, L_KNEE), (L_KNEE, L_ANK), (R_HIP, R_KNEE), (R_KNEE, R_ANK))]
        return (xy[L_HIP] + xy[R_HIP]) / 2, sum(legs) / 2

    def _is_you(self, xy, t):
        if self._last is None:
            return True
        hips, leg = self._place(xy)
        was, size, then = self._last
        reach = size * (0.3 + 4 * min(max(t - then, 0.0), 0.2))
        # squatting shortens a leg in the picture, so size can only rule out someone clearly bigger
        return bool(np.linalg.norm(hips - was) <= reach and leg < 1.6 * size)

    def _only_your_spot(self, frame):
        hips, size, _ = self._last
        view = np.full_like(frame, 128)
        a, b = max(0, int(hips[0] - 1.1 * size)), max(0, int(hips[0] + 1.1 * size))
        view[:, a:b] = frame[:, a:b]
        return view

    def _go_back(self, since):
        """Your spot from before someone walked in. The tracking may have been following them since."""
        before = [spot for spot in self._trail if spot[2] <= since] or self._trail[:1]
        if before:
            self._last, self._trail = before[-1], before[-1:]

    def detect(self, frame, t):
        crowd = self._other_since
        if crowd is not None and self._locked:
            self._go_back(crowd)
        found = self.detector.detect(frame if self._away is None else self._only_your_spot(frame), t)
        if found is not None and self._locked and not self._is_you(found[0], t):
            if self._away is None:
                self._away = t
                self.detector.restart()         # or it would stay with the other body
            found = None
        elif found is not None:
            self._away = None
            if crowd is None or not self._locked:       # who is who isn't certain in a crowd
                self._last = (*self._place(found[0]), t)
                self._trail = [spot for spot in self._trail if t - spot[2] < 4 * self.every] + [self._last]
            self._maybe_look(frame, found[0], t)
        since = self._other_since
        alert = OTHER if since is not None else MOVED if self._away is not None else None
        if self._away is not None:
            since = self._away if since is None else min(since, self._away)
        if alert is None:
            return found
        if found is None or self._locked:
            return np.full((33, 2), np.nan), np.zeros(33), float("nan"), alert, since
        return (*found, alert, since)
