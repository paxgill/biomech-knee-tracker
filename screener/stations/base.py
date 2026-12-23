"""What every station has: phases to record, and a score() that needs no camera"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..geometry import L_ANK, LEGS, R_ANK, SHOULDERS, TURN_TOO_FAR, TURN_UNSURE, kinematics
from ..scoring import CHECKED, band, close_call, label, weighted_total
from ..signals import clean, gate, jitter, leaps, seen_fraction

SIDE_WORD = {"L": "left", "R": "right"}
# what a turned body fakes. Knees and side lean, not depth, timing or the gap between the knees
TURN_SENSITIVE = {"knee_in", "knee_over_foot", "trunk", "wobble"}
INTERRUPTED_S = 0.2
SHAKY = 0.014                   # knee tracking noise as a share of leg length, about 1.2 cm


@dataclass(frozen=True)
class Phase:
    """One stretch of recording. seconds is the limit, `event` may end it sooner."""
    name: str
    seconds: float
    cue: str                    # a few words, readable from 8 feet
    event: bool = False         # ends when station.finished() says so
    countdown: bool = True


class Station(ABC):
    name = "Unnamed station"
    kind = "station"
    side = None
    steps = []                  # how to do it, short lines
    phases = []
    joints = LEGS + SHOULDERS
    cutoff = 6.0                # Hz, low-pass for scoring
    good_fps, min_fps = 20.0, 10.0
    good_reps, some_reps = 0, 0
    floor_room = 0.0            # floor needed below the feet in the picture, share of leg length
    counts = ""                 # what the live counter counts
    turn_matters = True         # does standing at an angle fake what it measures?
    goal = 0                    # how many of those it asks for

    @property
    def slug(self):
        return self.kind + (f"_{self.side.lower()}" if self.side else "")

    def finished(self, track, baseline):
        """For event phases: has the movement happened yet?"""
        return False

    def live_count(self, track, baseline):
        """Reps so far, for the on-screen counter. None if it doesn't count."""
        return None

    @abstractmethod
    def analyse(self, track, k, baseline):
        """Measures a cleaned track. k is its kinematics.

        Returns components, domain, sides, extra, flags, reps and chart data.
        """

    def prepare(self, track, baseline):
        cleaned = clean(track, self.cutoff)
        k = kinematics(cleaned.xy, baseline.leg, baseline.thigh)
        raw = kinematics(gate(track).xy)
        k["jitter"] = {name: jitter(raw[name]) for name in ("hip_x", "hip_y", "knee_in_L", "knee_in_R")}
        return cleaned, k

    def score(self, track, baseline):
        """Full result for a raw track"""
        gated = gate(track)
        fps, seen = track.fps, seen_fraction(gated, self.joints)
        base = {"name": self.name, "kind": self.kind, "slug": self.slug, "side": self.side,
                "fps": fps, "seen": seen, "seconds": track.duration}
        blocked = None
        if len(track) < 5:
            blocked = "No one was tracked during this test."
        elif fps < self.min_fps:
            blocked = (f"Only {fps:.0f} pictures a second were processed. "
                       f"This test needs at least {self.min_fps:.0f}.")
        elif seen < 0.5:
            blocked = f"The joints this test needs were only tracked {seen:.0%} of the time."
            if L_ANK in self.joints and seen_fraction(gated, (L_ANK, R_ANK)) < 0.6 <= seen_fraction(gated, SHOULDERS):
                blocked += " Your feet were out of the picture or hidden, so step back and tilt the camera down."
            if track.interrupted > 0.3 * track.duration:
                blocked = self._interruption(track) + " Do it again with only you in the picture."
        if blocked:
            return {**base, "total": None, "band": band(None), "band_from": None, "components": [], "domain": {},
                    "sides": {}, "extra": {}, "chart": {}, "reps": 0, "quality": "poor",
                    "quality_notes": [blocked], "flags": ["Not measured. " + blocked]}

        cleaned, k = self.prepare(track, baseline)
        turned = track.turned if self.turn_matters else None
        too_far = turned is not None and abs(turned) >= TURN_TOO_FAR
        unsure = turned is not None and not too_far and abs(turned) >= TURN_UNSURE
        if too_far:
            for name in ("fppa_L", "fppa_R", "knee_in_L", "knee_in_R", "trunk_lean"):
                k[name] = np.full(len(cleaned), np.nan)
        out = self.analyse(cleaned, k, baseline)
        shaky = max(k["jitter"]["knee_in_L"], k["jitter"]["knee_in_R"]) > SHAKY * baseline.leg
        notes = out.pop("notes", [])
        if track.interrupted > INTERRUPTED_S:
            notes = notes + [self._interruption(track)]
        elif leaps(gated, baseline.leg) >= 2:
            notes = notes + ["The tracking jumped around. Make sure you're the only person in view."]
        quality, notes = self._quality(fps, seen, out["reps"], notes, shaky)
        if too_far or unsure:
            quality = "poor" if too_far else "partial" if quality == "good" else quality
            way = "right" if turned > 0 else "left"
            notes = notes + [f"You were turned about {abs(turned):.0f} deg away from the camera. That fakes knee and "
                             f"side lean numbers{'' if too_far else ', so treat them as a hint'}."]
        if too_far:
            # the gap between the knees alone can't call the knees steady
            out["domain"].update({key: None for key in ("knee_valgus", "sl_knee_control", "trunk_control")
                                  if key in out["domain"]})
            for part in out["components"]:
                if part["key"] in TURN_SENSITIVE and part["score"] is None:
                    part["reason"] = "you were turned away from the camera"
            if out["reps"] or out["extra"].get("found"):
                out["flags"] = [f"You were turned away from the camera, so knees and lean weren't measured. "
                                f"Turn a little to your {way} and do it again."] + [
                                    f for f in out["flags"] if not f.startswith(("Even", "Soft", "Good")) and "couldn't be measured" not in f]
        # what's left could still average out to "looks steady", with the knees never seen
        total = None if too_far else weighted_total(out["components"])
        if total is None and quality != "poor":
            quality = "poor"
        name, reason = label(total, out["components"])
        for part in out["components"]:
            part["error"] = CHECKED.get((self.kind, part["key"]))
        return {**base, **out, "close_call": close_call(self.kind, out["components"], reason, name), "total": total,
                "band": name, "band_from": reason, "turned": turned, "quality": quality, "quality_notes": notes}

    @staticmethod
    def _interruption(track):
        return (f"Someone else was in view or the tracking left you for {max(1, round(track.interrupted))} s. "
                "That part wasn't measured.")

    def _quality(self, fps, seen, reps, notes, shaky=False):
        level, why = 0, list(notes)
        if notes:
            level = 1
        if fps < self.good_fps:
            level = max(level, 1)
            why.append(f"{fps:.0f} pictures a second is on the low side for this test "
                       f"({self.good_fps:.0f} or more is better).")
        if seen < 0.8:
            level = max(level, 1)
            why.append(f"The joints this test needs were tracked {seen:.0%} of the time.")
        if shaky:
            level = max(level, 1)
            why.append("The tracking was shaky, so small differences may not be real. More light or standing closer helps.")
        if self.good_reps and reps < self.good_reps:
            level = max(level, 1 if reps >= self.some_reps else 2)
            why.append(f"{reps} {self.counts[:-1] if reps == 1 else self.counts} counted, {self.good_reps} or more is better.")
        return ("good", "partial", "poor")[level], why


def deg(value):
    return f"{abs(value):.0f} deg"


def rounded(values, digits=2):
    """Lists for charts: short numbers, None where missing"""
    return [None if v is None or v != v else round(float(v), digits) for v in values]
