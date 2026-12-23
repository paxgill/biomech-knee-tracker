"""Single-leg squat: 5 small squats, once per leg.

The hardest test to track. It also checks you stood on the leg it asked for.
"""

import numpy as np

from .base import SIDE_WORD, Phase, Station, deg, rounded
from .common import TWO_FEET, knee_in_at_bottom, near_bottom, squat_reps, standing_leg_share
from ..geometry import kinematics
from ..scoring import component, worst_known
from ..signals import median, minus, size

MIN_DEPTH = 0.05


class SingleLegSquat(Station):
    kind = "single_leg_squat"
    good_reps, some_reps = 4, 3
    counts, goal = "squats", 5

    def __init__(self, side):
        self.side = side
        leg = SIDE_WORD[side]
        self.name = f"Single-leg squat ({side})"
        self.steps = [f"Stand on your {leg.upper()} leg, other foot off the floor.",
                      "5 small, slow squats. Arms out for balance.",
                      "Try to keep the knee over the foot."]
        self.phases = [Phase("squats", 18.0, f"5 small squats, {leg.upper()} leg")]

    def live_count(self, track, baseline):
        return len(squat_reps(track.t, kinematics(track.xy), baseline, MIN_DEPTH)[0])

    def analyse(self, track, k, baseline):
        side, other = self.side, "R" if self.side == "L" else "L"
        reps, depth = squat_reps(track.t, k, baseline, MIN_DEPTH)
        busy = (np.concatenate([np.arange(a, c + 1) for a, _, c in reps])
                if reps else np.arange(len(track)))
        lifted, wrong = standing_leg_share(track.xy[busy], side, baseline)
        wrong_leg = wrong > 0.5
        two_feet = not wrong_leg and lifted < TWO_FEET
        sign = 1 if side == "R" else -1      # makes "lifted side lower" positive
        rows = []
        for rep in ([] if wrong_leg or two_feet else reps):
            low = near_bottom(depth, rep)
            span = np.arange(rep[0], rep[2] + 1)
            sway = k["hip_x"][span]
            ok = np.isfinite(sway)
            rest = (sway[ok] - np.polyval(np.polyfit(span[ok], sway[ok], 1), span[ok])
                    if ok.sum() > 3 else [np.nan, np.nan])
            rows.append({
                "knee": knee_in_at_bottom(k, depth, rep, side, baseline),
                "drop": baseline.cm(minus(median(sign * k["pelvis_px"][low]), sign * baseline.pelvis_px)),
                "foot": baseline.cm(median(k[f"knee_in_{side}"][low])),
                "lean": size(minus(median(k["trunk_lean"][low]), baseline.trunk)),
                "sway": baseline.cm(float(np.std(rest))),
            })

        def mid(key):
            return median([np.nan if r[key] is None else r[key] for r in rows])

        none = ("you were on the other leg" if wrong_leg else "both feet looked on the floor" if two_feet
                else "no squats found") if not rows else ""
        parts = [
            component("Knee moving inward", "knee_in", mid("knee"), 0.30, none),
            component("Hip drop", "pelvic_drop", mid("drop"), 0.30, none),
            component("Knee inside the foot", "knee_over_foot", mid("foot"), 0.15, none),
            component("Trunk lean", "trunk", mid("lean"), 0.15, none),
            component("Steadiness", "steadiness", mid("sway"), 0.10, none),
        ]
        by_key = {c["key"]: c["score"] for c in parts}
        control = worst_known(by_key["knee_in"], by_key["knee_over_foot"])
        notes = []
        if rows and lifted < 0.7:
            notes.append("Your other foot looked close to the floor for part of this.")
        return {
            "components": parts, "reps": len(rows), "notes": notes,
            "flags": self._flags(wrong_leg, two_feet and bool(reps), rows, by_key, mid, SIDE_WORD[other]),
            "domain": {"sl_knee_control": control, "pelvic_drop": by_key["pelvic_drop"],
                       "trunk_control": by_key["trunk"]},
            "sides": {"Knee inward, single-leg squat": {side: mid("knee"), "unit": "deg", "noise": 8.9},
                      "Hip drop, single-leg squat": {side: mid("drop"), "unit": "cm", "noise": 2.0}},
            "extra": {"knee_in": mid("knee"), "hip_drop": mid("drop"), "wrong_leg": wrong_leg,
                      "per_rep": rows},
            "chart": {"type": "reps", "t": rounded(track.t - track.t[0]),
                      "y": rounded(k[f"fppa_{side}"] - baseline.fppa[side], 1),
                      "marks": [round(float(track.t[r[1]] - track.t[0]), 2) for r in reps],
                      "label": "Knee inward, degrees from standing"},
        }

    def _flags(self, wrong_leg, two_feet, rows, by_key, mid, other):
        leg = SIDE_WORD[self.side]
        if wrong_leg:
            return [f"It looks like you stood on your {other} leg, so this wasn't scored."]
        if two_feet:
            return [f"Both feet looked like they were on the floor. Lift your {other} foot and do it again."]
        if not rows:
            return ["No single-leg squats found, so nothing was scored."]
        notes = []
        if (by_key["knee_in"] or 0) >= 30:
            notes.append(f"{leg.capitalize()} knee moved inward {deg(mid('knee'))}.")
        if (by_key["pelvic_drop"] or 0) >= 30:
            notes.append(f"The hip on your lifted ({other}) side dropped {mid('drop'):.0f} cm.")
        if (by_key["knee_over_foot"] or 0) >= 30:
            notes.append("Knee drifted inside the foot.")
        if (by_key["trunk"] or 0) >= 30:
            notes.append("Your trunk leaned to one side.")
        if (by_key["steadiness"] or 0) >= 50:
            notes.append("Your hips moved side to side a lot.")
        return notes or [f"Good control on your {leg} leg."]
