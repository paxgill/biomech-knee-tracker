"""What every station has: phases to record, and a score() that needs no camera"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..geometry import L_ANK, LEGS, R_ANK, SHOULDERS, kinematics
from ..scoring import band, label, weighted_total
from ..signals import clean, gate, jitter, leaps, seen_fraction

SIDE_WORD = {"L": "left", "R": "right"}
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
        if blocked:
            return {**base, "total": None, "band": band(None), "band_from": None, "components": [], "domain": {},
                    "sides": {}, "extra": {}, "chart": {}, "reps": 0, "quality": "poor",
                    "quality_notes": [blocked], "flags": ["Not measured. " + blocked]}

        cleaned, k = self.prepare(track, baseline)
        out = self.analyse(cleaned, k, baseline)
        shaky = max(k["jitter"]["knee_in_L"], k["jitter"]["knee_in_R"]) > SHAKY * baseline.leg
        notes = out.pop("notes", [])
        if leaps(gated, baseline.leg) >= 2:
            notes = notes + ["The tracking jumped around. Make sure you're the only person in view."]
        quality, notes = self._quality(fps, seen, out["reps"], notes, shaky)
        total = weighted_total(out["components"])
        if total is None and quality != "poor":
            quality = "poor"
        name, reason = label(total, out["components"])
        return {**base, **out, "total": total, "band": name, "band_from": reason,
                "quality": quality, "quality_notes": notes}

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
            why.append(f"{reps} {self.counts} counted, {self.good_reps} or more is better.")
        return ("good", "partial", "poor")[level], why


def deg(value):
    return f"{abs(value):.0f} deg"


def rounded(values, digits=2):
    """Lists for charts: short numbers, None where missing"""
    return [None if v is None or v != v else round(float(v), digits) for v in values]
