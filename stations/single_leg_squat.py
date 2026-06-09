"""Station 3 - Single-leg squat: 5 mini-squats per leg, run once per side.

SLS is a known MediaPipe failure mode, so smoothing is heavier and
capture_quality is reported prominently (and downgraded when pose drops out).
"""

import numpy as np

from stations.base import Station
from stations.common import (run_capture, measure_landmarks, draw_seconds_left,
                             smooth_series, baseline_value, find_squat_reps)
from scoring import (saturate, to_cm, SAT_VALGUS, SAT_PELVIC_DROP_CM,
                     SAT_HIP_ADDUCTION_CM, SAT_TRUNK, SAT_STEADINESS_CM)

SLS_SECONDS = 18.0
SMOOTH_N = 5                 # heavier than the bilateral squat to absorb wobble
LOW_VISIBILITY = 0.5
MAX_DROP_FRACTION = 0.20     # >20% low-visibility frames -> partial at best


def _stance_fields(side):
    if side == "L":
        return "left_hip_y", "right_hip_y", "left_knee_x", "left_ankle_x", "left_FPPA", "left_FPPA_bl"
    return "right_hip_y", "left_hip_y", "right_knee_x", "right_ankle_x", "right_FPPA", "right_FPPA_bl"


def _knee_medial_offset(record, knee_x_key, ankle_x_key):
    """How far the knee sits medial of the ankle (positive = caving inward)."""
    midline = record["hip_x"]
    return abs(record[ankle_x_key] - midline) - abs(record[knee_x_key] - midline)


def _rep_metrics(records, segment, side, baselines):
    start, bottom, end = segment
    record = records[bottom]
    stance_y, swing_y, knee_x, ankle_x, fppa_key, fppa_bl = _stance_fields(side)

    excursion = baselines.get(fppa_bl, record[fppa_key]) - record[fppa_key]
    pelvic_drop = max(0.0, record[swing_y] - record[stance_y])   # swing side lower in pixels
    adduction = max(0.0, _knee_medial_offset(record, knee_x, ankle_x))
    hip_x = [records[i]["hip_x"] for i in range(start, end + 1)]
    return {
        "fppa": saturate(max(0.0, excursion), SAT_VALGUS),
        "pelvic": saturate(to_cm(pelvic_drop, baselines), SAT_PELVIC_DROP_CM),
        "adduction": saturate(to_cm(adduction, baselines), SAT_HIP_ADDUCTION_CM),
        "lean": saturate(abs(record["trunk_lean"]), SAT_TRUNK),
        "steadiness": saturate(to_cm(float(np.std(hip_x)) if len(hip_x) > 1 else 0.0, baselines),
                               SAT_STEADINESS_CM),
    }


def _quality(rep_count, drop_fraction):
    if rep_count >= 4 and drop_fraction <= MAX_DROP_FRACTION:
        return "good"
    if rep_count >= 3:
        return "partial"
    return "poor"


def _flags(worst):
    notes = []
    if worst["fppa"] > 50:
        notes.append("Stance-knee valgus")
    if worst["pelvic"] > 50:
        notes.append("Contralateral pelvic drop (Trendelenburg)")
    if worst["adduction"] > 50:
        notes.append("Knee caving inward")
    if worst["lean"] > 50:
        notes.append("Trunk lean")
    if worst["steadiness"] > 50:
        notes.append("Unsteady balance")
    if not notes:
        notes.append("Stable single-leg control")
    return notes


class SingleLegSquat(Station):
    kind = "single_leg_squat"

    def __init__(self, side):
        self.side = side
        leg = "LEFT" if side == "L" else "RIGHT"
        self.name = f"Single-leg squat ({side})"
        self.instructions = [
            f"SINGLE-LEG SQUAT - {leg} LEG",
            "",
            f"Balance on your {leg} leg.",
            "5 small single-leg squats, arms out for balance.",
            "",
            "Go slow and controlled; keep the knee over the foot.",
        ]

    def run(self, cap, landmarker, baselines):
        leg = "LEFT" if self.side == "L" else "RIGHT"
        return run_capture(
            cap, landmarker, f"STATION 3 - SINGLE-LEG SQUAT ({self.side})",
            measure=measure_landmarks,
            should_stop=lambda elapsed, records: elapsed >= SLS_SECONDS,
            instruction=lambda elapsed, records: f"5 mini-squats on your {leg} leg"
                                                 f"   ({max(0, int(SLS_SECONDS - elapsed))}s)",
            overlay=lambda frame, elapsed, records: draw_seconds_left(frame, SLS_SECONDS - elapsed),
        )

    def score(self, raw_data, baselines):
        records = raw_data
        hip_y = smooth_series([r["hip_y"] for r in records], SMOOTH_N)
        start_y = baseline_value(hip_y)
        leg_px = baselines.get("leg_length_bl", 300.0)
        reps = find_squat_reps(hip_y, start_y, min_depth_px=0.04 * leg_px)
        per_rep = [_rep_metrics(records, seg, self.side, baselines) for seg in reps]

        keys = ["fppa", "pelvic", "adduction", "lean", "steadiness"]
        worst = {k: (max(r[k] for r in per_rep) if per_rep else 0.0) for k in keys}
        means = {k: (float(np.mean([r[k] for r in per_rep])) if per_rep else 0.0) for k in keys}

        drop_fraction = (float(np.mean([r["visibility"] < LOW_VISIBILITY for r in records]))
                         if records else 1.0)
        knee_control = (worst["fppa"] + worst["adduction"]) / 2.0
        components = [
            ("Stance knee valgus", worst["fppa"], 0.3),
            ("Pelvic drop", worst["pelvic"], 0.3),
            ("Knee adduction", worst["adduction"], 0.15),
            ("Trunk lean", worst["lean"], 0.15),
            ("Steadiness", worst["steadiness"], 0.1),
        ]
        return {
            "name": self.name, "kind": self.kind, "side": self.side,
            "total": float(sum(v for _, v, _ in components) / len(components)),
            "components": components,
            "means": means,
            "flags": _flags(worst) if per_rep else ["No single-leg squats detected"],
            "capture_quality": _quality(len(reps), drop_fraction),
            "reps": len(reps),
            "domain": {"sl_knee_control": knee_control, "pelvic_drop": worst["pelvic"],
                       "trunk_control": worst["lean"]},
            "extra": {"knee_control": knee_control},
        }
