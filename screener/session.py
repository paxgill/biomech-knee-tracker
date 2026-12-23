"""The guided session: setup, side check, calibration, each test, results.

Nothing here opens a camera or a window. It is handed a source, a detector and
a screen, so the whole thing can run in a test.
"""

import math
from datetime import datetime

import numpy as np

from .geometry import (BODY, DEFAULT_LEG_CM, L_ANK, L_HIP, L_SH, L_WRIST, NOSE, R_ANK, R_HIP,
                       R_SH, R_WRIST, Track, empty_landmarks, kinematics, make_baseline)
from .signals import MIN_VISIBILITY, OneEuro, gate
from .sources import CameraLost
from . import ui

CALIBRATION_S = 5.0
SIDE_CHECK_S = 20.0
LOST_POSE_S = 0.6           # without seeing you, before the timer pauses
RESULT_S = 6.0
HANDS_FREE_S = 4.0
CHECK_EVERY_S = 0.3         # how often reps are counted live


class Quit(Exception):
    """Leave now. save says whether to keep finished tests."""

    def __init__(self, save=False):
        super().__init__("quit")
        self.save = save


class Skip(Exception):
    pass


class Recorder:
    """Collects frames into a Track. A frame with nobody in it is kept as missing."""

    def __init__(self):
        self.t, self.xy, self.vis, self.phases = [], [], [], {}

    def add(self, t, found):
        xy, vis = found if found is not None else empty_landmarks()
        self.t.append(t)
        self.xy.append(xy)
        self.vis.append(vis)

    def track(self, size):
        n = len(self.t)
        return Track(np.array(self.t), np.array(self.xy).reshape(n, 33, 2),
                     np.array(self.vis).reshape(n, 33), size[0], size[1], dict(self.phases))


def framing(found, width, height):
    """(whole body in view, what to do about it)"""
    if found is None:
        return False, "Step into the picture"
    xy, vis = found
    inside = ((vis >= MIN_VISIBILITY) & (xy[:, 0] >= 0) & (xy[:, 0] < width)
              & (xy[:, 1] >= 0) & (xy[:, 1] < height))
    if not inside[[L_SH, R_SH]].any():
        return False, "Step into the picture"
    if not inside[[L_ANK, R_ANK]].all():
        return False, "Step back, feet out of view"
    if not inside[NOSE]:
        return False, "Step back, head out of view"
    if not inside[list(BODY)].all():
        return False, "Face the camera"
    hips = abs(xy[L_HIP, 0] - xy[R_HIP, 0])
    tall = max(xy[L_ANK, 1], xy[R_ANK, 1]) - xy[NOSE, 1]
    if hips < 0.08 * tall:
        return False, "Turn to face the camera"
    if tall < 0.35 * height:
        return False, "Come a little closer"
    return True, "You're in the picture"


def room_to_land(found, height, share):
    """Is there enough floor under the feet to jump toward the camera?"""
    xy = found[0]
    feet = max(xy[L_ANK, 1], xy[R_ANK, 1])
    leg = feet - (xy[L_HIP, 1] + xy[R_HIP, 1]) / 2
    return bool(feet + share * leg < height)


class Session:
    def __init__(self, stations, source, detector, screen, *, beeper=None, hands_free=False,
                 ready_s=5.0, leg_cm=DEFAULT_LEG_CM, log=print):
        self.stations, self.source, self.detector, self.screen = stations, source, detector, screen
        self.beeper, self.hands_free, self.ready_s = beeper, hands_free, ready_s
        self.leg_cm, self.log = leg_cm, log
        self.baseline = None
        self.results, self.tracks = {}, {}      # by station slug
        self.side_check = "not checked"
        self.size = (0, 0)
        self.stopped = None                     # why it ended early, if it did
        self.started = datetime.now()
        self._smooth = OneEuro()
        self._recent = []                       # recent frame times, for the live fps

    # One frame

    def _next(self):
        """Reads and tracks one frame. Returns (frame, seconds, found, smoothed points)."""
        frame, t = self.source.read()
        self.size = (frame.shape[1], frame.shape[0])
        found = self.detector.detect(frame, t)
        self._recent = [x for x in self._recent if t - x < 2.0] + [t]
        points = None
        if found is None:
            self._smooth.reset()
        else:
            xy = np.where(found[1][:, None] >= MIN_VISIBILITY, found[0], np.nan)
            points = self._smooth(xy, t)
        return frame, t, found, points

    @property
    def fps(self):
        r = self._recent
        return (len(r) - 1) / (r[-1] - r[0]) if len(r) > 5 and r[-1] > r[0] else None

    def _show(self, canvas):
        """Shows a frame and handles quit. Returns the key, if any."""
        key = self.screen.show(canvas)
        if key == "closed":
            raise Quit(save=True)
        if key == "q":
            self._confirm_quit()
            return None
        return key

    def _confirm_quit(self):
        """Q quits without saving, but asks first if there is something to lose"""
        if not self.results:
            raise Quit()
        done = len(self.results)
        lines = [f"You've finished {done} test{'s' if done > 1 else ''}."]
        keys = [("Q", "quit without saving"), ("S", "save and quit"), ("C", "carry on")]
        while True:
            frame, _, _, points = self._next()
            key = self.screen.show(ui.instruction_screen(
                frame, points, "PAUSED", "Quit?", lines + ["Q throws them away.", "S saves a report first."],
                True, "", keys, plain=True))
            if key == "q":
                raise Quit()
            if key in ("s", "closed"):
                raise Quit(save=True)
            if key is not None:
                return

    # Stages

    def run(self):
        """Runs everything. Returns True if there is something to save."""
        self.log("Movement screener started. Q quits at any time.")
        try:
            self._setup()
            self._check_sides()
            self.baseline = self._calibrate()
            for i, station in enumerate(self.stations):
                self._station(station, i)
        except Quit as quit_:
            self.stopped = "quit"
            return bool(quit_.save and self.results)
        except KeyboardInterrupt:
            self.stopped = "quit"       # Ctrl+C in the terminal: keep what's done
        except CameraLost as lost:
            self.stopped = str(lost)
            self.log(f"{lost} Keeping the {len(self.results)} finished test(s).")
        return bool(self.results)

    def _setup(self):
        self.source.cue("setup", "stand")
        names, ready_since = [s.name for s in self.stations], None
        while True:
            frame, t, found, points = self._next()
            ok, hint = framing(found, *self.size)
            ready_since = (ready_since if ready_since is not None else t) if ok else None
            fps = self.fps
            fast = fps is not None and fps >= 20
            checks = [(ok, hint), self._arm_room(found)]
            if fps is not None:
                checks.append((fast, f"{fps:.0f} pictures a second" + ("" if fast else ", a bit slow")))
            light = float(frame[::16, ::16].mean())
            checks.append((light > 45, "Light is fine" if light > 45 else "Too dark, add light"))
            key = self._show(ui.setup_screen(frame, points, checks, names, [("SPACE", "begin"), ("Q", "quit")]))
            if key == "space" or (self.hands_free and ready_since is not None and t - ready_since > HANDS_FREE_S):
                return

    def _arm_room(self, found):
        ok = self._headroom(found)
        return ok, "Room to raise your arms" if ok else "Step back, arms won't fit"

    @staticmethod
    def _headroom(found):
        if found is None or not (found[1][[NOSE, L_SH, R_SH]] >= MIN_VISIBILITY).all():
            return False
        xy = found[0]
        arm = 1.2 * abs((xy[L_HIP, 1] + xy[R_HIP, 1]) / 2 - xy[[L_SH, R_SH], 1].mean())
        return bool(xy[[L_SH, R_SH], 1].mean() - arm > 0)

    def _raised_hand(self, found):
        """'L', 'R' or None for the one hand held above its shoulder"""
        if found is None:
            return None
        xy, vis = found
        torso = abs(xy[L_HIP, 1] - xy[L_SH, 1])
        up = {s: vis[w] >= MIN_VISIBILITY and xy[sh, 1] - xy[w, 1] > 0.3 * torso
              for s, sh, w in (("L", L_SH, L_WRIST), ("R", R_SH, R_WRIST))}
        return "L" if up["L"] and not up["R"] else "R" if up["R"] and not up["L"] else None

    def _check_sides(self):
        """Asks for a hand up, to be sure left and right aren't swapped by the camera"""
        asked, swapped_once = "LEFT", False
        self.source.cue("side_check", "wave")
        start = held_since = None
        held = None
        while True:
            frame, t, found, points = self._next()
            start = t if start is None else start
            hand = self._raised_hand(found)
            if hand != held:
                held, held_since = hand, t
            key = self._show(ui.message_screen(
                frame, points, "Side check",
                ["Some cameras flip the picture. This makes sure left is left."]
                + (["That looked swapped. Now the other hand."] if swapped_once else []),
                cue=f"Raise your {asked} hand", progress=(t - start) / SIDE_CHECK_S,
                keys=[("S", "skip")]))
            if key == "s" or t - start > SIDE_CHECK_S:
                self.log("Side check skipped. Left and right rely on the camera not mirroring its picture.")
                return
            if hand is None or t - held_since < 0.6:
                continue
            if hand == asked[0]:
                self.side_check = "confirmed"
                return
            if not swapped_once:
                # could be the wrong hand, so ask for the other before changing anything
                swapped_once, asked, held, held_since = True, "RIGHT", None, t
                self._wait_hands_down()
                start = t
                continue
            # left looked right, and right looked left: the camera mirrors
            self.source.mirrored = not self.source.mirrored
            self.side_check = "corrected"
            self.log("Your camera mirrors its picture. Fixed for this session.")
            if hasattr(self.detector, "restart"):
                self.detector.restart()
            return

    def _wait_hands_down(self):
        start = None
        while True:
            frame, t, found, points = self._next()
            start = t if start is None else start
            self._show(ui.message_screen(frame, points, "Side check", ["Hands down for a moment."],
                                         cue="Hands down"))
            if self._raised_hand(found) is None or t - start > 5:
                return

    def _calibrate(self):
        """Measures you standing still. Pauses while you are out of the picture."""
        self.source.cue("calibration", "stand")
        while True:
            recorder, elapsed, last = Recorder(), 0.0, None
            while elapsed < CALIBRATION_S:
                frame, t, found, points = self._next()
                ok, hint = framing(found, *self.size)
                if ok:
                    elapsed += min(t - last, 0.5) if last is not None else 0.0
                    recorder.add(t, found)
                last = t
                self._show(ui.message_screen(
                    frame, points, "Calibration",
                    ["Stand still, feet shoulder-width, arms relaxed."],
                    cue="Stand still" if ok else hint, number=math.ceil(CALIBRATION_S - elapsed),
                    color=ui.COURT if ok else ui.CARE, progress=elapsed / CALIBRATION_S))
            baseline = make_baseline(gate(recorder.track(self.size)), self.leg_cm)
            if baseline is not None:
                self.log("Calibration done.")
                return baseline
            self.log("Calibration didn't get a clear view, trying again.")

    def _station(self, station, index):
        while True:
            try:
                self._instructions(station, index)
                self._get_ready(station)
                track = self._capture(station)
            except Skip:
                self.log(f"Skipped: {station.name}")
                return
            result = station.score(track, self.baseline)
            self.results[station.slug], self.tracks[station.slug] = result, track
            self._log_result(result)
            if self.beeper:
                self.beeper.stop()
            if self._result_card(result) != "r":
                return
            del self.results[station.slug], self.tracks[station.slug]

    def _log_result(self, result):
        total = "not measured" if result["total"] is None else f"{result['total']:.0f}/100, {result['band'].lower()}"
        if result["band_from"]:
            total += f" because of {result['band_from'].lower()}"
        self.log(f"\n{result['name']}: {total} ({result['quality']} recording)")
        for c in result["components"]:
            value = "not measured" if c["score"] is None else f"{c['score']:5.1f}"
            self.log(f"    {c['name']:24s} {value}")
        for flag in result["flags"]:
            self.log(f"    - {flag}")

    def _instructions(self, station, index):
        self.source.cue("instructions", "stand")
        ready_since = None
        while True:
            frame, t, found, points = self._next()
            ok, hint = framing(found, *self.size)
            if ok and station.floor_room and not room_to_land(found, self.size[1], station.floor_room):
                ok, hint = False, "Step back, room to land"
            ready_since = (ready_since if ready_since is not None else t) if ok else None
            waited = 0.0 if ready_since is None else t - ready_since
            auto = max(1, math.ceil(HANDS_FREE_S - waited)) if self.hands_free else None
            key = self._show(ui.instruction_screen(
                frame, points, f"TEST {index + 1} OF {len(self.stations)}", station.name, station.steps, ok, hint,
                [("SPACE", "start"), ("S", "skip"), ("Q", "quit")], auto))
            if key == "space" or (self.hands_free and waited >= HANDS_FREE_S):
                return
            if key == "s":
                raise Skip()

    def _get_ready(self, station):
        """Time to walk back from the keyboard. Only counts while you're in view."""
        left, last, spoken = self.ready_s, None, None
        while left > 0:
            frame, t, found, points = self._next()
            ok, hint = framing(found, *self.size)
            if last is not None and ok:
                left -= min(t - last, 0.5)
            last = t
            number = max(1, math.ceil(left))
            if self.beeper and ok and number != spoken and number <= 3:
                self.beeper.tick()
                spoken = number
            key = self._show(ui.capture_screen(
                frame, points, station.name, station.phases[0].cue, number=number,
                progress=1 - left / max(self.ready_s, 1e-6), hint=None if ok else hint, recording=False))
            if key == "s":
                raise Skip()

    def _capture(self, station):
        """Records every phase of a station into one track"""
        recorder, count, checked = Recorder(), None, None
        for phase in station.phases:
            self.source.cue(station.slug, phase.name)
            if self.beeper:
                self.beeper.go()
            start = None
            last_seen = None
            while True:
                frame, t, found, points = self._next()
                if start is None:
                    start, last_seen = t, t
                    recorder.phases[phase.name] = (t, t + phase.seconds)
                recorder.add(t, found)
                last_seen = t if found is not None else last_seen
                elapsed = t - start
                if checked is None or t - checked > CHECK_EVERY_S:
                    checked = t
                    so_far = gate(recorder.track(self.size))
                    count = station.live_count(so_far, self.baseline) if len(so_far) > 5 else None
                    if phase.event and station.finished(so_far, self.baseline):
                        break
                hint = None if t - last_seen < LOST_POSE_S else "Can't see you, step into view"
                key = self._show(ui.capture_screen(
                    frame, points, station.name, phase.cue,
                    number=math.ceil(max(0.0, phase.seconds - elapsed)) if phase.countdown else None,
                    progress=elapsed / phase.seconds if phase.countdown else None,
                    count=None if count is None else (count, station.counts),
                    live=self._live_knees(points), hint=hint))
                if key == "s":
                    raise Skip()
                if elapsed >= phase.seconds:
                    break
        return recorder.track(self.size)

    def _live_knees(self, points):
        """Smoothed inward angles for the screen only, never for scoring"""
        if points is None:
            return None
        p = points[None]
        k = kinematics(p, self.baseline.leg, self.baseline.thigh)
        out = {}
        for side in "LR":
            value = float(k[f"fppa_{side}"][0]) - self.baseline.fppa[side]
            out[side] = value if np.isfinite(value) else None
        return out

    def _result_card(self, result):
        self.source.cue("result", "stand")
        start = None
        while True:
            frame, t, _, points = self._next()
            start = t if start is None else start
            share = (t - start) / RESULT_S
            key = self._show(ui.result_screen(frame, points, result, [
                ("SPACE", "next"), ("R", "do it again"), ("Q", "quit")], share))
            if key is not None or share >= 1:
                return key
