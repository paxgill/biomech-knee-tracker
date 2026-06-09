"""Station 2 - Deep squat: 5 slow bodyweight squats, scored worst-of-reps.

Front-camera limitation: forward lean and heel rise need a side view, so they
are not scored here.
"""

from stations.base import Station
from stations.common import (run_capture, measure_landmarks, draw_seconds_left,
                             smooth_series, baseline_value, find_squat_reps)
from scoring import (saturate, to_cm, SAT_DEPTH_CM, SAT_DESCENT_SYM_CM,
                     SAT_VALGUS, SAT_KNEE_TRACK_CM, SAT_TRUNK)

SQUAT_SECONDS = 22.0
SMOOTH_N = 3
TARGET_REPS = 5


def _rep_metrics(record, depth_px, baselines):
    """The five frontal-plane scores at one squat's bottom frame."""
    depth_cm = to_cm(depth_px, baselines)
    valgus_left = baselines.get("left_FPPA_bl", record["left_FPPA"]) - record["left_FPPA"]
    valgus_right = baselines.get("right_FPPA_bl", record["right_FPPA"]) - record["right_FPPA"]
    knee_sep = abs(record["left_knee_x"] - record["right_knee_x"])
    narrowing = max(0.0, baselines.get("stance_width_bl", knee_sep) - knee_sep)
    return {
        # shallow squats score high (more flagged); 20 cm depth -> 0
        "depth": saturate(max(0.0, SAT_DEPTH_CM - depth_cm), SAT_DEPTH_CM),
        "symmetry": saturate(to_cm(abs(record["left_hip_y"] - record["right_hip_y"]), baselines),
                             SAT_DESCENT_SYM_CM),
        "fppa": saturate(max(0.0, (valgus_left + valgus_right) / 2.0), SAT_VALGUS),
        "tracking": saturate(to_cm(narrowing, baselines), SAT_KNEE_TRACK_CM),
        "lean": saturate(abs(record["trunk_lean"]), SAT_TRUNK),
    }


def _quality(rep_count):
    if rep_count >= 4:
        return "good"
    if rep_count >= 3:
        return "partial"
    return "poor"


def _flags(worst):
    notes = []
    if worst["depth"] > 50:
        notes.append("Shallow squat depth")
    if worst["symmetry"] > 50:
        notes.append("Asymmetric descent")
    if worst["fppa"] > 60:
        notes.append("Knee valgus in the hole")
    if worst["tracking"] > 50:
        notes.append("Knees caving in")
    if worst["lean"] > 50:
        notes.append("Trunk lean")
    if not notes:
        notes.append("Clean squat pattern")
    return notes


class DeepSquat(Station):
    name = "Deep squat"
    kind = "deep_squat"
    instructions = [
        "DEEP SQUAT",
        "",
        "5 slow bodyweight squats, as deep as is comfortable.",
        "Arms reaching forward, feet shoulder-width.",
        "",
        "Stay facing the camera, full body in frame.",
    ]

    def run(self, cap, landmarker, baselines):
        def instruction(elapsed, records):
            return f"Do {TARGET_REPS} slow, deep squats   ({max(0, int(SQUAT_SECONDS - elapsed))}s)"

        return run_capture(
            cap, landmarker, "STATION 2 - DEEP SQUAT",
            measure=measure_landmarks,
            should_stop=lambda elapsed, records: elapsed >= SQUAT_SECONDS,
            instruction=instruction,
            overlay=lambda frame, elapsed, records: draw_seconds_left(frame, SQUAT_SECONDS - elapsed),
        )

    def score(self, raw_data, baselines):
        records = raw_data
        hip_y = smooth_series([r["hip_y"] for r in records], SMOOTH_N)
        start_y = baseline_value(hip_y)
        leg_px = baselines.get("leg_length_bl", 300.0)
        reps = find_squat_reps(hip_y, start_y, min_depth_px=0.06 * leg_px)

        per_rep = [_rep_metrics(records[bottom], hip_y[bottom] - start_y, baselines)
                   for _, bottom, _ in reps]
        keys = ["depth", "symmetry", "fppa", "tracking", "lean"]
        worst = {k: (max(r[k] for r in per_rep) if per_rep else 0.0) for k in keys}

        valgus = (worst["fppa"] + worst["tracking"]) / 2.0
        squat_quality = (worst["depth"] + worst["symmetry"]) / 2.0
        components = [
            ("Squat depth", worst["depth"], 0.25),
            ("Descent symmetry", worst["symmetry"], 0.2),
            ("Knee valgus", worst["fppa"], 0.25),
            ("Knee tracking", worst["tracking"], 0.15),
            ("Trunk lean", worst["lean"], 0.15),
        ]
        return {
            "name": self.name, "kind": self.kind, "side": None,
            "total": float(sum(v for _, v, _ in components) / len(components)),
            "components": components,
            "flags": _flags(worst) if per_rep else ["No squats detected"],
            "capture_quality": _quality(len(reps)),
            "reps": len(reps),
            "domain": {"knee_valgus": valgus, "trunk_control": worst["lean"],
                       "squat_quality": squat_quality},
        }
