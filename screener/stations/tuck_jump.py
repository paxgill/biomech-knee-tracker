"""Tuck jumps for 10 s, inspired by the tuck jump assessment.

Also compares the first landings to the last to see if form slips.
"""

import numpy as np

from .base import SIDE_WORD, Phase, Station, deg, rounded
from .common import airborne
from ..geometry import kinematics
from ..scoring import component, mean_known, score, worst_known
from ..signals import median, touchdown

MIN_RISE = 0.08
EDGE_LANDINGS = 3           # landings to average at the start and end
TIMING_FPS = 20.0


class TuckJump(Station):
    name = "Tuck jump"
    kind = "tuck_jump"
    steps = ["Tuck jumps on the spot for 10 seconds.",
             "Bring your knees up toward your chest.",
             "Stop early if anything hurts."]
    phases = [Phase("settle", 2.0, "Stand still"), Phase("jumps", 10.0, "Tuck jumps, go!")]
    cutoff = 12.0
    good_fps, min_fps = 25.0, 15.0
    good_reps, some_reps = 8, 5
    counts = "landings"

    def live_count(self, track, baseline):
        return len(airborne(track.t, kinematics(track.xy), baseline, MIN_RISE))

    def analyse(self, track, k, baseline):
        t = track.t
        rate = 1.0 / np.median(np.diff(t))
        rows = []
        frame_ms = 1000.0 / track.fps
        for start, top, end in airborne(t, k, baseline, MIN_RISE):
            stop = end + int(0.15 * rate)
            left = touchdown(t, k["ankle_y_L"], top, stop)
            right = touchdown(t, k["ankle_y_R"], top, stop)
            known = [x for x in (left, right) if x is not None]
            if not known:
                continue
            touched = min(known)
            down = (t >= touched) & (t <= touched + 0.4) & np.isfinite(k["hip_y"])
            if not down.any():
                continue
            # around the lowest point after touching down
            low = t[np.flatnonzero(down)[np.argmax(k["hip_y"][down])]]
            down = np.abs(t - low) <= 0.06
            peak = np.abs(t - t[top]) <= 0.05
            knees = {}
            for side in "LR":
                angle = median(k[f"fppa_{side}"][down])
                knees[side] = None if angle is None else angle - baseline.fppa[side]
            timed = len(known) == 2 and frame_ms <= 1000.0 / TIMING_FPS
            level = median((k["knee_y_L"] - k["knee_y_R"])[peak])
            width = median(k["ankle_sep"][down])
            rows.append({
                "L": knees["L"], "R": knees["R"],
                "timing": max(0.0, abs(left - right) * 1000 - frame_ms) if timed else None,
                "level": None if level is None else abs(baseline.cm(level)),
                "width": None if width is None else abs(baseline.cm(width - baseline.shoulder_width)),
                "tucked": bool(np.nanmean([k["knee_y_L"][top], k["knee_y_R"][top]])
                               < k["hip_y"][top] + 0.15 * baseline.leg),
                "at": float(t[top] - t[0]),
            })

        def mid(key):
            return median([np.nan if r[key] is None else r[key] for r in rows])

        left, right = mid("L"), mid("R")
        form = [mean_known(score("knee_in", worst_known(r["L"], r["R"])), score("timing", r["timing"]))
                for r in rows]
        form = [f for f in form if f is not None]
        slip = (float(np.mean(form[-EDGE_LANDINGS:]) - np.mean(form[:EDGE_LANDINGS]))
                if len(form) >= 2 * EDGE_LANDINGS else None)
        none = "no jumps found" if not rows else ""
        parts = [
            component("Knee moving inward", "knee_in", worst_known(left, right), 0.30, none),
            component("Thighs level", "thigh_level", mid("level"), 0.20, none),
            component("Foot width", "foot_width", mid("width"), 0.15, none),
            component("Foot timing, past 1 frame", "timing", mid("timing"), 0.15, none or "camera too slow"),
            component("Form slipping", "fatigue", slip, 0.20, none or "needs 6 or more landings"),
        ]
        by_key = {c["key"]: c["score"] for c in parts}
        tucked = sum(r["tucked"] for r in rows)
        return {
            "components": parts, "reps": len(rows),
            "flags": self._flags(rows, by_key, left, right, tucked),
            "domain": {"knee_valgus": by_key["knee_in"], "timing_asymmetry": by_key["timing"]},
            "sides": {"Knee inward, tuck jumps": {"L": left, "R": right, "unit": "deg", "noise": 8.3}},
            "extra": {"knee_in_L": left, "knee_in_R": right, "tucked": tucked, "per_rep": rows},
            "chart": {"type": "landings", "at": [round(r["at"], 2) for r in rows],
                      "L": rounded([r["L"] for r in rows], 1), "R": rounded([r["R"] for r in rows], 1)},
        }

    @staticmethod
    def _flags(rows, by_key, left, right, tucked):
        if not rows:
            return ["No tuck jumps found, so nothing was scored."]
        notes = []
        for side, value in (("L", left), ("R", right)):
            if (score("knee_in", value) or 0) >= 30:
                notes.append(f"{SIDE_WORD[side].capitalize()} knee moved inward {deg(value)} on landings.")
        if (by_key["thigh_level"] or 0) >= 50:
            notes.append("One knee came up higher than the other.")
        if (by_key["foot_width"] or 0) >= 50:
            notes.append("Your feet weren't landing shoulder-width.")
        if (by_key["timing"] or 0) >= 50:
            notes.append("Your feet weren't landing together.")
        if (by_key["fatigue"] or 0) >= 30:
            notes.append("Your landings got less tidy toward the end.")
        if not notes:
            notes.append("Consistent landings.")
        notes.append(f"Knees reached about hip height in {tucked} of {len(rows)} jumps.")
        return notes
