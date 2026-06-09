"""Station 4 - Tuck jump: continuous tuck jumps for 10 s.

The value-add here is technique decline across the bout (fatigue): comparing the
first few landings against the last few.
"""

import numpy as np

from stations.base import Station
from stations.common import (run_capture, measure_landmarks, draw_seconds_left,
                             smooth_series, baseline_value, find_jump_cycles)
from scoring import (saturate, to_cm, _clamp, SAT_VALGUS, SAT_THIGH_SYM_DEG,
                     SAT_FOOT_WIDTH_CM, SAT_ASYMMETRY)

PREP_SECONDS = 3.0
BOUT_SECONDS = 10.0
SMOOTH_N = 3
EDGE_LANDINGS = 3            # how many landings define "early" vs "late"


def _landing_valgus(record, baselines):
    left = baselines.get("left_FPPA_bl", record["left_FPPA"]) - record["left_FPPA"]
    right = baselines.get("right_FPPA_bl", record["right_FPPA"]) - record["right_FPPA"]
    return max(0.0, (left + right) / 2.0)


def _cycle_timing_ms(records, start, landing):
    """Gap between when each ankle reaches its lowest point in one cycle."""
    span = range(start, landing + 1)
    left = max(span, key=lambda i: records[i]["left_ankle_y"])
    right = max(span, key=lambda i: records[i]["right_ankle_y"])
    return abs(records[left]["timestamp_ms"] - records[right]["timestamp_ms"])


def _foot_width_dev_cm(record, baselines):
    ankle_sep = to_cm(abs(record["left_ankle_x"] - record["right_ankle_x"]), baselines)
    shoulder = to_cm(baselines.get("shoulder_width_bl", 0.0), baselines)
    return abs(ankle_sep - shoulder)


def _fatigue(values):
    """Percentage rise from the first few landings to the last few (clipped)."""
    if len(values) < 2 * EDGE_LANDINGS:
        return 0.0
    early = float(np.mean(values[:EDGE_LANDINGS]))
    late = float(np.mean(values[-EDGE_LANDINGS:]))
    return _clamp((late - early) / max(early, 1.0) * 100.0)


def _quality(landing_count):
    if landing_count >= 10:
        return "good"
    if landing_count >= 7:
        return "partial"
    return "poor"


def _flags(scores):
    notes = []
    if scores["valgus"] > 50:
        notes.append("Knee valgus at landing")
    if scores["thigh"] > 50:
        notes.append("Asymmetric thighs at peak")
    if scores["width"] > 50:
        notes.append("Foot placement off")
    if scores["timing"] > 50:
        notes.append("Contact-timing asymmetry")
    if scores["fatigue"] > 30:
        notes.append("Fatigue - technique declined over the bout")
    if not notes:
        notes.append("Consistent jump technique")
    return notes


class TuckJump(Station):
    name = "Tuck jump"
    kind = "tuck_jump"
    instructions = [
        "TUCK JUMP",
        "",
        "After a 3-2-1 countdown, do continuous tuck jumps",
        "for 10 seconds - bring your knees up toward your chest.",
        "",
        "Jump in place; stay centered in the frame.",
    ]

    def run(self, cap, landmarker, baselines):
        prep = run_capture(
            cap, landmarker, "STATION 4 - TUCK JUMP",
            measure=measure_landmarks,
            should_stop=lambda elapsed, records: elapsed >= PREP_SECONDS,
            instruction=lambda elapsed, records: "Get ready to tuck jump!",
            overlay=lambda frame, elapsed, records: draw_seconds_left(frame, PREP_SECONDS - elapsed),
            show_live=False,
        )
        if prep is None:
            return None
        return run_capture(
            cap, landmarker, "STATION 4 - TUCK JUMP",
            measure=measure_landmarks,
            should_stop=lambda elapsed, records: elapsed >= BOUT_SECONDS,
            instruction=lambda elapsed, records: f"TUCK JUMPS - go!   ({max(0, int(BOUT_SECONDS - elapsed))}s)",
            leg_color=(60, 60, 235),
        )

    def score(self, raw_data, baselines):
        records = raw_data
        hip_y = smooth_series([r["hip_y"] for r in records], SMOOTH_N)
        start_y = baseline_value(hip_y)
        leg_px = baselines.get("leg_length_bl", 300.0)
        cycles = find_jump_cycles(hip_y, start_y, min_rise_px=0.05 * leg_px)

        valgus_per = [_landing_valgus(records[landing], baselines) for _, _, landing in cycles]
        timing_per = [_cycle_timing_ms(records, start, landing) for start, _, landing in cycles]
        thigh_per = [abs(records[apex]["left_FPPA"] - records[apex]["right_FPPA"])
                     for _, apex, _ in cycles]
        width_per = [_foot_width_dev_cm(records[landing], baselines) for _, _, landing in cycles]

        combined = [(v + t) / 2.0 for v, t in zip([saturate(x, SAT_VALGUS) for x in valgus_per],
                                                   [saturate(x, SAT_ASYMMETRY) for x in timing_per])]
        scores = {
            "valgus": saturate(float(np.mean(valgus_per)) if valgus_per else 0.0, SAT_VALGUS),
            "thigh": saturate(float(np.mean(thigh_per)) if thigh_per else 0.0, SAT_THIGH_SYM_DEG),
            "width": saturate(float(np.mean(width_per)) if width_per else 0.0, SAT_FOOT_WIDTH_CM),
            "timing": saturate(float(np.mean(timing_per)) if timing_per else 0.0, SAT_ASYMMETRY),
            "fatigue": _fatigue(combined),
        }
        components = [
            ("Landing valgus", scores["valgus"], 0.3),
            ("Thigh symmetry", scores["thigh"], 0.2),
            ("Foot width", scores["width"], 0.15),
            ("Contact timing", scores["timing"], 0.15),
            ("Fatigue decline", scores["fatigue"], 0.2),
        ]
        return {
            "name": self.name, "kind": self.kind, "side": None,
            "total": float(sum(v for _, v, _ in components) / len(components)),
            "components": components,
            "flags": _flags(scores) if cycles else ["No tuck-jump landings detected"],
            "capture_quality": _quality(len(cycles)),
            "landings": len(cycles),
            "domain": {"knee_valgus": scores["valgus"], "timing_asymmetry": scores["timing"]},
        }
