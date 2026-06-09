"""Station 6 - Overhead reach: overhead hold + lateral reaches.

A front-camera FMS shoulder-mobility proxy. Lateral reach uses motion toward the
sides (reliable); reach toward the camera is not measured (depth is unreliable).
"""

import math

import numpy as np

from stations.base import Station
from stations.common import run_capture, measure_landmarks
from scoring import (saturate, to_cm, SAT_WRIST_SYM_CM, SAT_SHOULDER_SYM_CM,
                     SAT_REACH_ASYM_CM)

REACH_SECONDS = 12.0
OVERHEAD_END = 4.0          # 0-4 s overhead hold, 4-8 s left reach, 8-12 s right reach
LEFT_END = 8.0


def _phase_text(elapsed):
    if elapsed < OVERHEAD_END:
        return "Reach BOTH arms overhead, hold tall"
    if elapsed < LEFT_END:
        return "Reach to your LEFT side"
    return "Reach to your RIGHT side"


def _window(records, lo, hi):
    return [r for r in records if lo <= r["t"] < hi]


def _overhead_frame(records):
    return min(records, key=lambda r: (r["left_wrist_y"] + r["right_wrist_y"]) / 2.0)


def _arm_extension_px(record):
    left = math.hypot(record["left_wrist_x"] - record["left_sh_x"],
                      record["left_wrist_y"] - record["left_sh_y"])
    right = math.hypot(record["right_wrist_x"] - record["right_sh_x"],
                       record["right_wrist_y"] - record["right_sh_y"])
    return (left + right) / 2.0


def _max_lateral_reach_px(records):
    """Largest horizontal hip-to-wrist excursion in a window."""
    best = 0.0
    for record in records:
        best = max(best, abs(record["left_wrist_x"] - record["hip_x"]),
                   abs(record["right_wrist_x"] - record["hip_x"]))
    return best


class OverheadReach(Station):
    name = "Overhead reach"
    kind = "overhead_reach"
    instructions = [
        "OVERHEAD REACH",
        "",
        "Feet together. Reach both arms overhead and hold (3 s).",
        "Then reach to your left side, then your right side.",
        "",
        "Stay tall and keep your whole body in frame.",
    ]

    def run(self, cap, landmarker, baselines):
        return run_capture(
            cap, landmarker, "STATION 6 - OVERHEAD REACH",
            measure=measure_landmarks,
            should_stop=lambda elapsed, records: elapsed >= REACH_SECONDS,
            instruction=lambda elapsed, records: _phase_text(elapsed),
            show_live=False,
        )

    def score(self, raw_data, baselines):
        records = raw_data
        overhead = _window(records, 0.0, OVERHEAD_END)
        left = _window(records, OVERHEAD_END, LEFT_END)
        right = _window(records, LEFT_END, REACH_SECONDS)
        present = sum(1 for w in (overhead, left, right) if w)

        wrist_sym = shoulder_sym = reach_deficit = 0.0
        reach_capability = 100.0
        if overhead:
            frame = _overhead_frame(overhead)
            wrist_sym = saturate(to_cm(abs(frame["left_wrist_y"] - frame["right_wrist_y"]), baselines),
                                 SAT_WRIST_SYM_CM)
            shoulder_sym = saturate(to_cm(abs(frame["left_sh_y"] - frame["right_sh_y"]), baselines),
                                    SAT_SHOULDER_SYM_CM)
            expected = baselines.get("shoulder_width_bl", 1.0) * 1.2
            reach_capability = saturate(_arm_extension_px(frame), expected)
            reach_deficit = 100.0 - reach_capability

        lateral_asym = 0.0
        if left and right:
            reach_left = to_cm(_max_lateral_reach_px(left), baselines)
            reach_right = to_cm(_max_lateral_reach_px(right), baselines)
            lateral_asym = saturate(abs(reach_left - reach_right), SAT_REACH_ASYM_CM)

        shoulder_mobility = float(np.mean([wrist_sym, shoulder_sym, reach_deficit]))
        flags = []
        if wrist_sym > 50:
            flags.append("Asymmetric overhead reach")
        if shoulder_sym > 50:
            flags.append("Shoulder elevation asymmetry")
        if reach_capability < 30:
            flags.append("Reduced reach height")
        if not flags:
            flags.append("Symmetric overhead mobility")

        quality = "good" if present == 3 else ("partial" if present == 2 else "poor")
        return {
            "name": self.name, "kind": self.kind, "side": None,
            "total": shoulder_mobility,
            "components": [("Wrist symmetry", wrist_sym, 0.35),
                          ("Shoulder symmetry", shoulder_sym, 0.35),
                          ("Reach deficit", reach_deficit, 0.3)],
            "flags": flags,
            "capture_quality": quality,
            "domain": {"shoulder_mobility": shoulder_mobility,
                       "reach_asymmetry": lateral_asym},
            "extra": {"reach_capability": reach_capability, "lateral_asymmetry": lateral_asym},
        }
