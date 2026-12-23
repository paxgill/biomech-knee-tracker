"""Overhead reach: both arms up, then a reach to each side.

Reaching toward the camera isn't measured since one camera can't judge depth.
"""

import numpy as np

from .base import Phase, Station, rounded
from ..geometry import ARMS, L_SH, L_WRIST, R_SH, R_WRIST, SHOULDERS, L_HIP, R_HIP
from ..scoring import component, worst_known
from ..signals import held, median


class OverheadReach(Station):
    name = "Overhead reach"
    kind = "overhead_reach"
    turn_matters = False
    joints = ARMS + (L_HIP, R_HIP)
    steps = ["Feet together. Reach both arms straight up, hold.",
             "Then reach out to your LEFT side.",
             "Then reach out to your RIGHT side."]
    phases = [Phase("overhead", 4.0, "Both arms up, hold"),
              Phase("left", 4.0, "Reach to your LEFT"),
              Phase("right", 4.0, "Reach to your RIGHT")]

    def analyse(self, track, k, baseline):
        p, t = track.xy, track.t
        rise_l = p[:, L_SH, 1] - p[:, L_WRIST, 1]
        rise_r = p[:, R_SH, 1] - p[:, R_WRIST, 1]
        height = np.minimum(rise_l, rise_r) / baseline.arm
        up = height > 0.4       # both wrists well above the shoulders
        reach_pct = wrist = shoulder = None
        if up.sum() * np.median(np.diff(t)) >= 0.5:
            best = up & (height >= 0.92 * np.nanpercentile(height[up], 90))
            reach_pct = median(100 * (rise_l + rise_r)[best] / 2 / baseline.arm)
            wrist = baseline.cm(median(np.abs(p[:, L_WRIST, 1] - p[:, R_WRIST, 1])[best]))
            shoulder = baseline.cm(abs(median(k["shoulder_px"][best]) - baseline.shoulder_px))

        # how far each wrist is toward your left, from the hips
        out_l = (p[:, L_WRIST, 0] - k["hip_x"]) * k["left_dir"]
        out_r = (p[:, R_WRIST, 0] - k["hip_x"]) * k["left_dir"]
        far_left, far_right = np.fmax(out_l, out_r), np.fmax(-out_l, -out_r)
        # both arms spread wide is not a side reach
        with np.errstate(invalid="ignore"):
            spread_wide = np.minimum(far_left, far_right) > 0.6 * baseline.arm
        reaches = {}
        for side, series, other in (("L", far_left, far_right), ("R", far_right, far_left)):
            use = np.where((series > other) & ~spread_wide & ~up, series, np.nan)
            value = held(t, use)
            real = value is not None and value > 0.7 * baseline.arm
            reaches[side] = baseline.cm(value) if real else None
        gap = (abs(reaches["L"] - reaches["R"])
               if reaches["L"] is not None and reaches["R"] is not None else None)

        no_up = "both arms never went overhead" if reach_pct is None else ""
        parts = [
            component("Wrists level", "wrist_level", wrist, 0.30, no_up),
            component("Shoulders level", "shoulder_level", shoulder, 0.30, no_up),
            component("Reach height", "reach_height", reach_pct, 0.20, no_up),
            component("Side reach match", "side_reach", gap, 0.20, "needs a reach to each side"),
        ]
        by_key = {c["key"]: c["score"] for c in parts}
        flags, notes = [], []
        if reach_pct is None:
            flags.append("Both arms overhead wasn't seen, so it wasn't scored.")
        if gap is None:
            notes.append("A reach to each side wasn't seen.")
        if (by_key["wrist_level"] or 0) >= 30:
            flags.append("One arm reached higher than the other.")
        if (by_key["shoulder_level"] or 0) >= 30:
            flags.append("One shoulder sat higher overhead.")
        if (by_key["reach_height"] or 0) >= 30:
            flags.append(f"Arms got to {reach_pct:.0f}% of straight up.")
        if (by_key["side_reach"] or 0) >= 30:
            short = "left" if reaches["L"] < reaches["R"] else "right"
            flags.append(f"You reached {gap:.0f} cm less to your {short}.")
        return {
            "components": parts, "reps": 1 if reach_pct is not None else 0, "notes": notes,
            "flags": flags or ["Even reach on both sides."],
            "domain": {"shoulder_mobility": worst_known(by_key["wrist_level"], by_key["shoulder_level"],
                                                        by_key["reach_height"]),
                       "reach_asymmetry": by_key["side_reach"]},
            "sides": {"Side reach": {"L": reaches["L"], "R": reaches["R"], "unit": "cm", "noise": 4.0}},
            "extra": {"reach_pct": reach_pct, "reach_L": reaches["L"], "reach_R": reaches["R"]},
            "chart": {"type": "reps", "t": rounded(t - t[0]), "y": rounded(np.maximum(100 * height, 0), 1),
                      "marks": [], "label": "Height of the lower wrist above the shoulder, % of arm"},
        }
