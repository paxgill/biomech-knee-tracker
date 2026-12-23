"""The guided session: setup, side check, calibration, each test, results.

Nothing here opens a camera or a window. It is handed a source, a detector and
a screen, so the whole thing can run in a test.
"""

import math
from datetime import datetime

import numpy as np

from .geometry import (BODY, DEFAULT_LEG_CM, L_ANK, L_HIP, L_SH, L_WRIST, NOSE, R_ANK, R_HIP,
                       R_SH, R_WRIST, TURN_UNSURE, Track, empty_landmarks, kinematics,
                       leg_length, make_baseline)
from .signals import MIN_VISIBILITY, OneEuro, gate
from .person import MOVED, OTHER
from .sources import CameraLost
from . import ui

CALIBRATION_S = 5.0
SIDE_CHECK_S = 20.0
LOST_POSE_S = 0.6           # without seeing you, before the timer pauses
RESULT_S = 6.0
HANDS_FREE_S = 4.0
SLOW_S = 3.0                # this long under SLOW_FPS on the first screen, and the lighter model takes over
SLOW_FPS = 20
TURN_WAIT_S = 10.0          # asking you to turn holds things up this long at most, the check can be wrong
PAUSE_LIMIT_S = 20.0        # a recording waits this long for someone else to leave
ALERTS = {OTHER: "Only you in the picture", MOVED: "Go back to your spot"}
REP_FLASH_S = 1.0           # how long the screen shows that a rep counted
CHECK_EVERY_S = 0.3         # how often reps are counted live


class Quit(Exception):
    """Leave now. save says whether to keep finished tests."""

    def __init__(self, save=False):
        super().__init__("quit")
        self.save = save


class Skip(Exception):
    pass


class Restart(Exception):
    """A recording was interrupted, so the test starts over"""


class Recorder:
    """Collects frames into a Track. A frame with nobody in it is kept as missing."""

    def __init__(self, detector=None):
        self.t, self.xy, self.vis, self.turn, self.bad, self.phases = [], [], [], [], [], {}
        self.knee_delay = getattr(detector, "knee_delay", 0.0)

    def add(self, t, found):
        xy, vis = found[:2] if found is not None else empty_landmarks()
        self.t.append(t)
        self.xy.append(xy)
        self.vis.append(vis)
        self.turn.append(turn_of(found))
        self.bad.append(False)
        since = found[4] if alert_of(found) else None
        i = len(self.t) - 1
        # someone is only noticed a moment after walking in, so the frames before go too
        while since is not None and i >= 0 and self.t[i] >= since and not (self.bad[i] and i < len(self.t) - 2):
            self.xy[i], self.vis[i] = empty_landmarks()
            self.turn[i], self.bad[i] = float("nan"), True
            i -= 1

    def track(self, size):
        n = len(self.t)
        return Track(np.array(self.t), np.array(self.xy).reshape(n, 33, 2),
                     np.array(self.vis).reshape(n, 33), size[0], size[1], dict(self.phases),
                     knee_delay=self.knee_delay, turn=np.array(self.turn, float),
                     interrupted=self._interrupted())

    def _interrupted(self):
        return float(sum(b - a for a, b, bad in zip(self.t, self.t[1:], self.bad[1:]) if bad))


def turn_of(found):
    """Degrees turned away from the camera, NaN if the detector can't tell"""
    return found[2] if found is not None and len(found) > 2 else float("nan")


def alert_of(found):
    """OTHER, MOVED or None"""
    return found[3] if found is not None and len(found) > 3 else None


def framing(found, width, height):
    """(whole body in view, the one thing to do about it)"""
    if found is None:
        return False, "Step into the picture"
    xy, vis = found[:2]
    seen = vis >= MIN_VISIBILITY
    inside = seen & (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    if not inside[[L_SH, R_SH]].any():
        return False, "Step into the picture"
    body = xy[list(BODY)]
    off_side = (body[:, 0] < 0) | (body[:, 0] >= width)
    if off_side.any() and not off_side.all():
        return False, "Move to the middle"
    if not inside[[L_ANK, R_ANK]].all():
        return False, "Step back until your feet show"
    if not inside[NOSE]:
        return False, "Step back until your head shows"
    if not inside[list(BODY)].all():
        return False, "Turn to face the camera"
    hips = abs(xy[L_HIP, 0] - xy[R_HIP, 0])
    tall = max(xy[L_ANK, 1], xy[R_ANK, 1]) - xy[NOSE, 1]
    if hips < 0.08 * tall:
        return False, "Turn to face the camera"
    if tall < 0.35 * height:
        return False, "Come closer"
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
        self._turns = []                        # (time, degrees turned) over the last second
        self._turn_since = None                 # when it started asking you to turn
        self._turn_allowed = None               # a turn it stopped asking about
        self._last_t = self._paused = 0.0       # newest picture's time, and seconds spent on the quit question

    # One frame

    def _next(self):
        """Reads and tracks one frame. Returns (frame, seconds, found, smoothed points)."""
        frame, t = self.source.read()
        self.size = (frame.shape[1], frame.shape[0])
        found = self.detector.detect(frame, t)
        self._last_t, t = t, t - self._paused       # no timer runs while the quit question is up
        self._recent = [x for x in self._recent if t - x < 2.0] + [t]
        self._turns = [x for x in self._turns if 0 <= t - x[0] < 1.0] + [(t, turn_of(found))]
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

    @property
    def turned(self):
        """Degrees turned over the last second, or None"""
        known = [x for _, x in self._turns if np.isfinite(x)]
        return float(np.median(known)) if len(known) >= 5 else None

    def _is_turned(self):
        return self.turned is not None and abs(self.turned) >= TURN_UNSURE

    def _in_place(self, found, station=None):
        """(ready, what to do about it). Framing, then room to land, then facing the camera."""
        if alert_of(found):
            self._turn_since = None
            return False, ALERTS[found[3]]
        ok, hint = framing(found, *self.size)
        if ok and self.baseline:
            # a different distance would throw off every number that is compared with standing
            size = leg_length(found[0][None])[0] / self.baseline.leg
            if not 0.75 < size < 1.33:
                return False, "Come closer, back to your spot" if size < 1 else "Step back to your spot"
        if ok and station and station.floor_room and not room_to_land(found, self.size[1], station.floor_room):
            ok, hint = False, "Step back, room to land"
        turn, now = self.turned, self._turns[-1][0]
        if not ok or not self._is_turned():
            self._turn_since = None
            return ok, hint
        if self._turn_allowed is not None and abs(turn - self._turn_allowed) < 5:
            return ok, hint
        self._turn_since = self._turn_since if self._turn_since is not None else now
        if now - self._turn_since > TURN_WAIT_S:
            self._turn_allowed = turn       # results say so if you really were turned
            return ok, hint
        if self.side_check not in ("confirmed", "corrected"):
            return False, "Turn to face the camera"     # left and right may still be swapped
        return False, f"Turn a little to your {'right' if turn > 0 else 'left'}"

    def _show(self, screen, *args, **options):
        """Draws a screen, shows it and handles quit. Returns the key, if any."""
        key = self.screen.show(screen, *args, **options)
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
        paused, asked = self._paused, self._last_t
        while True:
            frame, _, _, points = self._next()
            key = self.screen.show(ui.instruction_screen,
                frame, points, "PAUSED", "Quit?", lines + ["Q throws them away.", "S saves a report first."],
                True, "", keys, plain=True)
            if key == "q":
                raise Quit()
            if key in ("s", "closed"):
                raise Quit(save=True)
            if key is not None:
                self._paused = paused + self._last_t - asked
                self._recent, self._turns = [], []
                self._smooth.reset()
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
        names, ready_since, slow_since = [s.name for s in self.stations], None, None
        while True:
            frame, t, found, points = self._next()
            ok, hint = self._in_place(found)
            ready_since = (ready_since if ready_since is not None else t) if ok else None
            fps = self.fps
            fast = fps is not None and fps >= SLOW_FPS
            slow_since = None if fast or fps is None else slow_since if slow_since is not None else t
            if slow_since is not None and t - slow_since > SLOW_S and getattr(self.detector, "go_faster", lambda: False)():
                self.log("This computer is a bit slow for the main pose model, so the lighter one is on.")
                slow_since, self._recent = None, []
            whole = framing(found, *self.size)[0]
            light = float(frame[::16, ::16].mean())
            checks = [(whole, "Whole body in the picture", hint), (whole and not self._is_turned(), "Facing the camera", "" if ok else hint),
                      (whole and self._headroom(found), "Room to raise your arms", "Step back, room for raised arms"),
                      (light > 45, "Enough light", "Too dark, turn on a light")]
            if alert_of(found):
                checks.insert(0, (False, "Only you in the picture", hint))
            if fps is not None and not fast:
                checks.append((False, f"Slow computer, {fps:.0f} pictures a second", "Slow computer. Close other apps"))
            wait = None if ready_since is None or not self.hands_free else math.ceil(HANDS_FREE_S - (t - ready_since))
            key = self._show(ui.setup_screen, frame, points, checks, names, [("SPACE", "begin"), ("Q", "quit")],
                             "" if wait is None else f"Starting in {max(1, wait)}")
            if key == "space" or (self.hands_free and ready_since is not None and t - ready_since > HANDS_FREE_S):
                return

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
        xy, vis = found[:2]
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
            key = self._show(ui.message_screen,
                frame, points, "Side check",
                ["Some cameras flip the picture. This makes sure left is left."]
                + (["That looked swapped. Now the other hand."] if swapped_once else []),
                cue=f"Raise your {asked} hand", progress=(t - start) / SIDE_CHECK_S,
                keys=[("S", "skip")])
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
            self._show(ui.message_screen, frame, points, "Side check", ["Hands down for a moment."],
                       cue="Hands down")
            if self._raised_hand(found) is None or t - start > 5:
                return

    def _calibrate(self):
        """Measures you standing still. Pauses while you are out of the picture."""
        self.source.cue("calibration", "stand")
        while True:
            recorder, elapsed, last = Recorder(self.detector), 0.0, None
            while elapsed < CALIBRATION_S:
                frame, t, found, points = self._next()
                ok, hint = self._in_place(found)
                if alert_of(found):
                    recorder, elapsed = Recorder(self.detector), 0.0    # may have been measuring them
                if ok:
                    elapsed += min(t - last, 0.5) if last is not None else 0.0
                    recorder.add(t, found)
                last = t
                self._show(ui.message_screen,
                    frame, points, "Your normal stance",
                    ["Feet shoulder-width, arms relaxed. The tests are compared with this."],
                    cue="Stand still" if ok else hint, number=math.ceil(CALIBRATION_S - elapsed),
                    color=ui.COURT if ok else ui.CARE, progress=elapsed / CALIBRATION_S)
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
            except Restart:
                self.log(f"Paused, so {station.name} starts over.")
                continue
            except Skip:
                self.log(f"Skipped: {station.name}")
                return
            result = station.score(track, self.baseline)
            self.results[station.slug], self.tracks[station.slug] = result, track
            self._log_result(result)
            if self.beeper:
                self.beeper.stop()
            if self._result_card(result, index) != "r":
                return      # after R, the old result stays until there is a new one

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
        self._turn_allowed = None       # worth asking again, a turned test can't be scored
        ready_since = None
        while True:
            frame, t, found, points = self._next()
            ok, hint = self._in_place(found, station)
            ready_since = (ready_since if ready_since is not None else t) if ok else None
            waited = 0.0 if ready_since is None else t - ready_since
            auto = max(1, math.ceil(HANDS_FREE_S - waited)) if self.hands_free else None
            key = self._show(ui.instruction_screen,
                frame, points, f"TEST {index + 1} OF {len(self.stations)}", station.name, station.steps, ok, hint,
                [("SPACE", "start"), ("S", "skip"), ("Q", "quit")], auto, slug=station.slug, t=t)
            if key == "space" or (self.hands_free and waited >= HANDS_FREE_S):
                return
            if key == "s":
                raise Skip()

    def _get_ready(self, station):
        """Time to walk back from the keyboard. Only counts while you're in view."""
        left, last, spoken = self.ready_s, None, None
        while left > 0:
            frame, t, found, points = self._next()
            ok, hint = self._in_place(found)
            if last is not None and ok:
                left -= min(t - last, 0.5)
            last = t
            number = max(1, math.ceil(left))
            if self.beeper and ok and number != spoken and number <= 3:
                self.beeper.tick()
                spoken = number
            key = self._show(ui.ready_screen, frame, points, station.name, station.phases[0].cue, number,
                             1 - left / max(self.ready_s, 1e-6), None if ok else hint, station.slug, t)
            if key == "s":
                raise Skip()

    def _capture(self, station):
        """Records every phase of a station into one track, of the person who is there now"""
        getattr(self.detector, "lock", lambda: None)()
        try:
            return self._record(station)
        finally:
            getattr(self.detector, "unlock", lambda: None)()

    def _record(self, station):
        recorder, count, checked, counted = Recorder(self.detector), None, None, None
        for phase in station.phases:
            self.source.cue(station.slug, phase.name)
            if self.beeper:
                self.beeper.go()
            start = None
            last_seen = last = None
            waited = 0.0
            while True:
                frame, t, found, points = self._next()
                if start is None:
                    start, last_seen = t, t
                    recorder.phases[phase.name] = (t, t + phase.seconds)
                recorder.add(t, found)
                alert = alert_of(found)
                if alert and last is not None and waited < PAUSE_LIMIT_S:
                    waited += t - last      # the clock stops until it's just you again
                    start += t - last
                    begun, _ = recorder.phases[phase.name]
                    recorder.phases[phase.name] = (begun, start + phase.seconds)
                last = t
                last_seen = t if found is not None else last_seen
                elapsed = t - start
                if checked is None or t - checked > CHECK_EVERY_S:
                    checked = t
                    so_far = gate(recorder.track(self.size))
                    before, count = count, station.live_count(so_far, self.baseline) if len(so_far) > 5 else None
                    if count and count > (before or 0):
                        counted = t
                        if self.beeper:
                            self.beeper.tick()
                    if phase.event and station.finished(so_far, self.baseline):
                        break
                hint = None if t - last_seen < LOST_POSE_S else "Can't see you, step into view"
                hint = ALERTS.get(alert, hint)
                paused = self._paused
                key = self._show(ui.capture_screen,
                    frame, points, station.name, phase.cue,
                    number=math.ceil(max(0.0, phase.seconds - elapsed)) if phase.countdown else None,
                    progress=elapsed / phase.seconds if phase.countdown else None,
                    count=None if count is None else (count, station.counts),
                    live=self._live_knees(points), hint=hint, goal=station.goal, slug=station.slug, t=t,
                    flash=counted is not None and t - counted < REP_FLASH_S)
                if self._paused != paused:
                    raise Restart()
                if key == "s":
                    raise Skip()
                if elapsed >= phase.seconds:
                    break
        return recorder.track(self.size)

    def _live_knees(self, points):
        """Smoothed inward angles for the screen only, never for scoring"""
        if points is None or self._is_turned():     # turned knees look inward when they aren't
            return None
        p = points[None]
        k = kinematics(p, self.baseline.leg, self.baseline.thigh)
        out = {}
        for side in "LR":
            value = float(k[f"fppa_{side}"][0]) - self.baseline.fppa[side]
            out[side] = value if np.isfinite(value) else None
        return out

    def _result_card(self, result, index):
        rest = self.stations[index + 1:]
        after = f"Next: {rest[0].name}" if rest else "All done. Making your report"
        self.source.cue("result", "stand")
        start = None
        while True:
            frame, t, _, points = self._next()
            start = t if start is None else start
            share = (t - start) / RESULT_S
            key = self._show(ui.result_screen, frame, points, result, [
                ("SPACE", "next"), ("R", "do it again"), ("Q", "quit")], share, after)
            if key is not None or share >= 1:
                return key
