"""Balance on one leg, then 3 hops. Runs once per leg.

scoring.py compares the left and right hops.
"""

import numpy as np

from .base import SIDE_WORD, Phase, Station, rounded
from .common import TWO_FEET, standing_leg_share
from ..geometry import kinematics
from ..scoring import component
from ..signals import bumps, jitter_left, lowpass, path_length, spread, still_level, without_noise

MIN_HOP = 0.04              # hip rise as a share of leg length
BEST_HOPS = 3
LANDMARK_ERROR_NORM = 0.012 # about 1 cm of tracking error on an 85 cm leg
SWAY_CUTOFF = 2.0           # Hz, low so tracking jitter isn't counted as sway
LOW_HOP = 0.08
# Slow wander of the tracked hips with nobody moving, share of leg length. Measured against
# motion capture on 12 people: about 0.35 cm side to side.
DRIFT = 0.004


def find_hops(t, hip_y, baseline):
    """(start, top, end) of each hop and the standing height"""
    standing = still_level(t, hip_y, tolerance=0.02 * baseline.leg, tallest=True)
    if standing is None:
        return [], None
    return bumps(t, standing - hip_y, MIN_HOP * baseline.leg, 0.4 * MIN_HOP * baseline.leg,
                 min_s=0.1, max_s=1.5, settle=0.25), standing


class BalanceHop(Station):
    kind = "balance_hop"
    good_reps, some_reps = 3, 2
    counts, goal = "hops", 3
    turn_matters = False
    cutoff = 10.0

    def __init__(self, side):
        self.side = side
        leg = SIDE_WORD[side].upper()
        self.name = f"Balance + hop ({side})"
        self.steps = [f"Stand on your {leg} leg, hands on hips.",
                      "Hold still for 15 seconds, eyes open.",
                      f"Then 3 big hops straight up, {leg} leg."]
        self.phases = [Phase("balance", 15.0, f"Balance, {leg} leg"),
                       Phase("hops", 10.0, f"3 big hops, {leg} leg")]

    def live_count(self, track, baseline):
        if "hops" not in track.phases:
            return None
        part = track.between(track.phases["hops"][0], np.inf)
        return len(find_hops(part.t, kinematics(part.xy)["hip_y"], baseline)[0])

    @staticmethod
    def _split(track, k, baseline):
        """Masks for the two parts. A video has no marked phases, so use the first hop."""
        t = track.t
        if "hops" in track.phases:
            start = track.phases["hops"][0]
            return t < start, t >= start
        hops, _ = find_hops(t, k["hip_y"], baseline)
        if not hops:
            return np.ones(len(t), bool), np.zeros(len(t), bool)
        start = t[hops[0][0]] - 1.0
        return t < start, t >= start - 0.5

    def analyse(self, track, k, baseline):
        t = track.t
        balance, hopping = self._split(track, k, baseline)
        lifted, wrong = standing_leg_share(track.xy[balance], self.side, baseline)
        wrong_leg = wrong > 0.5
        two_feet = not wrong_leg and lifted < TWO_FEET
        scored = not wrong_leg and not two_feet
        notes = []
        if scored and lifted < 0.8:
            notes.append("Your other foot looked close to the floor for part of the balance.")

        speed = width = None
        points = np.stack([k["hip_x"], k["hip_y"]], axis=1)[balance]
        ok = np.isfinite(points).all(axis=1)
        seconds = float(ok.sum() * np.median(np.diff(t)))
        if seconds >= 5.0 and scored:
            smooth = points.copy()
            smooth[ok] = np.stack([lowpass(c, SWAY_CUTOFF, 1 / np.median(np.diff(t)))
                                   for c in points[ok].T], axis=1)
            points = smooth
            # Side to side only. Against motion capture, most of the up and down "sway" was tracking error.
            # Shaky and drifting tracking moves the hips too, so take their share back out.
            shake = k["jitter"]["hip_x"]
            false_speed = np.sqrt(2 / np.pi) * jitter_left(shake, SWAY_CUTOFF, track.fps, speed=True)
            speed = without_noise(baseline.cm(path_length(points[:, :1])) / seconds, baseline.cm(false_speed))
            wander = np.hypot(jitter_left(shake, SWAY_CUTOFF, track.fps), DRIFT * baseline.leg)
            # the middle 95% of where the hips were
            width = 3.92 * without_noise(baseline.cm(spread(points[:, 0])), baseline.cm(wander))

        rises = []
        if hopping.sum() > 5 and scored:
            hip_y = k["hip_y"][hopping]
            hops, standing = find_hops(t[hopping], hip_y, baseline)
            rises = [float((standing - hip_y[top]) / baseline.leg) for _, top, _ in hops]
        best = sorted(rises, reverse=True)[:BEST_HOPS]
        height = float(np.mean(best)) if len(best) >= 2 else None
        error = None
        if height is not None:
            # 95% band: spread between hops plus fixed tracking error
            error = 1.96 * float(np.hypot((spread(best) or 0.0) / np.sqrt(len(best)),
                                          LANDMARK_ERROR_NORM / np.sqrt(len(best))))

        none = ("you were on the other leg" if wrong_leg else "both feet looked on the floor" if two_feet
                else "needs at least 5 tracked seconds of balance")
        parts = [component("Sway speed", "sway_speed", speed, 0.5, none),
                 component("Sway width", "sway_width", width, 0.5, none)]
        scores = [p["score"] for p in parts]
        sway = None if None in scores else float(np.mean(scores))

        leg = SIDE_WORD[self.side]
        if wrong_leg:
            flags = ["It looks like you stood on the other leg, so this wasn't scored."]
        elif two_feet:
            other = SIDE_WORD["R" if self.side == "L" else "L"]
            flags = [f"Both feet looked like they were on the floor. Lift your {other} foot and do it again."]
        else:
            flags = []
            if sway is None:
                flags.append("Balance wasn't measured.")
            elif sway > 60:
                flags.append(f"You swayed a lot on your {leg} leg.")
            elif sway >= 30:
                flags.append(f"Some sway on your {leg} leg.")
            else:
                flags.append(f"Steady balance on your {leg} leg.")
            if height is None:
                flags.append("Fewer than 2 hops found, so hop height wasn't measured.")
            else:
                cm = height * baseline.leg_cm
                flags.append(f"Average hip rise {cm:.0f} cm, give or take {error * baseline.leg_cm:.0f}."
                             + (" That's a small hop." if height < LOW_HOP else ""))
        centre = np.nanmean(points, axis=0) if ok.any() else [0, 0]
        step = max(1, len(points) // 300)
        return {
            "components": parts, "reps": len(rises), "notes": notes, "flags": flags,
            "domain": {"postural_control": sway},
            "sides": {"Balance sway speed": {self.side: speed, "unit": "cm/s", "noise": 0.5},
                      "Hop height (hip rise)": {
                          self.side: None if height is None else height * baseline.leg_cm,
                          "unit": "cm", "noise": None,
                          f"err_{self.side}": None if error is None else error * baseline.leg_cm}},
            "extra": {"balance_score": sway, "hop_height_norm": height, "hop_error_norm": error,
                      "hop_rises_norm": rises, "wrong_leg": wrong_leg, "two_feet": two_feet},
            "chart": {"type": "sway",
                      "x": rounded(baseline.cm(points[::step, 0] - centre[0]) * np.nanmedian(k["left_dir"]) * -1),
                      "y": rounded(baseline.cm(-(points[::step, 1] - centre[1]))),
                      "hops": [round(r * baseline.leg_cm, 1) for r in rises]} if speed is not None else {},
        }
