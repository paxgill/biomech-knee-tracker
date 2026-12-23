"""Deep squat: 5 slow squats. Uses the middle rep, not the single worst one.

Forward lean and heel lift need a side view so they aren't scored.
"""

import numpy as np

from .base import Phase, Station, deg, rounded
from .common import knee_in_at_bottom, near_bottom, squat_reps
from ..geometry import kinematics
from ..scoring import component, score, worst_known
from ..signals import median, minus, size

MIN_DEPTH = 0.10            # hip drop as a share of leg length


class DeepSquat(Station):
    name = "Deep squat"
    kind = "deep_squat"
    steps = ["Feet shoulder-width, arms reaching forward.",
             "5 slow squats, as deep as is comfortable.",
             "Stand fully up between each one."]
    phases = [Phase("squats", 22.0, "5 slow, deep squats")]
    good_reps, some_reps = 4, 3
    counts, goal = "squats", 5

    def live_count(self, track, baseline):
        return len(squat_reps(track.t, kinematics(track.xy), baseline, MIN_DEPTH)[0])

    def analyse(self, track, k, baseline):
        reps, depth = squat_reps(track.t, k, baseline, MIN_DEPTH)
        rows = []
        narrow = k["ankle_sep"] - k["knee_sep"]     # feet apart minus knees apart
        with np.errstate(invalid="ignore"):
            standing = median(narrow[depth < 0.04 * baseline.leg])
        for rep in reps:
            low = near_bottom(depth, rep)
            rows.append({
                "depth": 100.0 * float(np.nanmedian(depth[low])) / baseline.leg,
                "level": size(baseline.cm(minus(median(k["pelvis_px"][low]), baseline.pelvis_px))),
                "track": baseline.cm(None if standing is None else minus(median(narrow[low]), standing)),
                "lean": size(minus(median(k["trunk_lean"][low]), baseline.trunk)),
                "L": knee_in_at_bottom(k, depth, rep, "L", baseline),
                "R": knee_in_at_bottom(k, depth, rep, "R", baseline),
            })

        def mid(key):
            return median([np.nan if r[key] is None else r[key] for r in rows])

        left, right = mid("L"), mid("R")
        none = "no squats found" if not rows else ""
        parts = [
            component("Squat depth", "squat_depth", mid("depth"), 0.25, none),
            component("Hips level", "hip_level", mid("level"), 0.20, none),
            component("Knee moving inward", "knee_in", worst_known(left, right), 0.25,
                      none or "thighs pointed at the camera"),
            component("Knees closing in", "knee_track", mid("track"), 0.15, none),
            component("Trunk lean", "trunk", mid("lean"), 0.15, none),
        ]
        by_key = {c["key"]: c["score"] for c in parts}
        return {
            "components": parts, "reps": len(reps), "flags": self._flags(rows, by_key, mid, left, right),
            "domain": {"knee_valgus": worst_known(by_key["knee_in"], by_key["knee_track"]),
                       "trunk_control": by_key["trunk"],
                       "squat_quality": worst_known(by_key["squat_depth"], by_key["hip_level"])},
            "sides": {"Knee inward, deep squat": {"L": left, "R": right, "unit": "deg", "noise": 8.0}},
            "extra": {"knee_in_L": left, "knee_in_R": right, "depth": mid("depth"), "per_rep": rows},
            "chart": {"type": "reps", "t": rounded(track.t - track.t[0]),
                      "y": rounded(100 * depth / baseline.leg, 1),
                      "marks": [round(float(track.t[r[1]] - track.t[0]), 2) for r in reps],
                      "label": "Hip drop, % of leg length"},
        }

    @staticmethod
    def _flags(rows, by_key, mid, left, right):
        if not rows:
            return ["No squats found, so nothing was scored."]
        notes = []
        for word, value in (("Left", left), ("Right", right)):
            if (score("knee_in", value) or 0) >= 30:
                notes.append(f"{word} knee moved inward {deg(value)} at the bottom.")
        if (by_key["knee_track"] or 0) >= 30:
            notes.append(f"Your knees came {mid('track'):.0f} cm closer together as you went down.")
        if (by_key["squat_depth"] or 0) >= 30:
            notes.append(f"Shallow: hips dropped {mid('depth'):.0f}% of leg length.")
        if (by_key["hip_level"] or 0) >= 30:
            notes.append(f"Hips were {mid('level'):.0f} cm off level at the bottom.")
        if (by_key["trunk"] or 0) >= 30:
            notes.append("Your trunk leaned to one side.")
        return notes or ["Even, controlled squats."]
