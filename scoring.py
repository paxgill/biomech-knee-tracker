"""Risk scoring. Higher is always worse.

Scores use the change in angle during a movement instead of the raw angle,
since raw 2D angles are less accurate (Asaeda et al. 2024).
"""

import numpy as np

from drawing import GREEN, AMBER, RED

# Values that give a score of 100
SAT_VALGUS = 25.0          # deg, change in knee angle
SAT_TRUNK = 20.0           # deg
SAT_ASYMMETRY = 100.0      # ms between feet landing
SAT_WOBBLE = 0.15          # knee x std dev / stance width
SAT_DEPTH_CM = 20.0        # hip drop for a full squat
SAT_DESCENT_SYM_CM = 5.0   # left/right hip height at the bottom
SAT_KNEE_TRACK_CM = 10.0   # knees moving inward
SAT_HIP_ADDUCTION_CM = 10.0
SAT_PELVIC_DROP_CM = 5.0   # hip dropping on the lifted side
SAT_STEADINESS_CM = 5.0    # hip x std dev on one leg
SAT_THIGH_SYM_DEG = 20.0   # left/right knee angle at the top of the jump
SAT_FOOT_WIDTH_CM = 10.0   # landing stance vs shoulder width
SAT_SWAY_PATH_CM = 30.0    # how far the hips travel while balancing
SAT_SWAY_AREA_CM2 = 10.0   # 95% sway ellipse
SAT_REACH_ASYM_CM = 20.0   # left/right side reach
SAT_WRIST_SYM_CM = 5.0     # left/right wrist height overhead
SAT_SHOULDER_SYM_CM = 3.0  # left/right shoulder height
LSI_GOOD = 90.0            # left/right symmetry %, fine above this
LSI_FLOOR = 50.0           # scores 100 at or below this

# One camera can't tell distance, so assume an average leg length
# to turn pixels into cm. This is only an estimate.
ASSUMED_LEG_LENGTH_CM = 85.0


def _clamp(value, lo=0.0, hi=100.0):
    return float(max(lo, min(hi, value)))


def saturate(value, sat):
    """Scales a value to 0-100, sat or higher gives 100"""
    return _clamp(value / sat * 100.0)


def to_cm(pixels, baselines):
    """Pixels to cm (estimate, based on leg length)"""
    leg_px = baselines.get("leg_length_bl") or 1.0
    return pixels * ASSUMED_LEG_LENGTH_CM / leg_px


def risk_color_label(score):
    """Color and label for a score"""
    if score < 30:
        return GREEN, "Low risk"
    if score <= 60:
        return AMBER, "Caution"
    return RED, "High risk"


def risk_band(score):
    """Short label for a score"""
    if score is None:
        return "Not tested"
    if score < 30:
        return "Low"
    if score <= 60:
        return "Caution"
    return "High"


# Landing score
WEIGHTS = {"valgus": 0.40, "trunk": 0.30, "asymmetry": 0.15, "wobble": 0.15}
WOBBLE_FRAMES = 30
FLAG_THRESHOLD = 40.0


def _foot_contact_timing(window):
    """Time between each foot hitting its lowest point, and which foot was first.

    Pixel y goes down, so the lowest point is the max y.
    """
    left_low = int(np.argmax([f["left_ankle_y"] for f in window]))
    right_low = int(np.argmax([f["right_ankle_y"] for f in window]))
    asymmetry_ms = abs(window[left_low]["timestamp_ms"] - window[right_low]["timestamp_ms"])
    leading = "Left" if window[left_low]["timestamp_ms"] <= window[right_low]["timestamp_ms"] else "Right"
    return asymmetry_ms, leading


def _knee_wobble(window, stance_width):
    segment = window[1:1 + WOBBLE_FRAMES] if len(window) >= 3 else window
    stance = stance_width or 1.0
    left = float(np.std([f["left_knee_x"] for f in segment])) / stance
    right = float(np.std([f["right_knee_x"] for f in segment])) / stance
    return left, right


def _landing_flags(valgus, trunk, asymmetry, wobble, deltas, trunk_max, asym_ms, lead, wob):
    delta_left, delta_right = deltas
    wob_left, wob_right = wob
    notes = []
    if valgus > FLAG_THRESHOLD:
        for side, delta in (("Left", delta_left), ("Right", delta_right)):
            if delta > 8:
                notes.append(f"{side} knee valgus collapsed {delta:.0f} deg on landing")
    if trunk > FLAG_THRESHOLD:
        notes.append(f"Trunk leaned {trunk_max:.0f} deg from vertical")
    if asymmetry > FLAG_THRESHOLD:
        notes.append(f"{lead} foot landed {asym_ms:.0f} ms before the other")
    if wobble > FLAG_THRESHOLD:
        worse = "Left" if wob_left >= wob_right else "Right"
        notes.append(f"High wobble / instability in {worse} knee")
    if not notes:
        notes.append("No major risk factors - clean, stable landing")
    return notes


def compute_risk(landing):
    """Scores the landing window"""
    window = landing["window"]
    contact = window[0]
    peak = window[landing["peak_idx"]]
    stance_width = landing["baselines"].get("stance_width_bl")

    delta_left = contact["left_FPPA"] - peak["left_FPPA"]
    delta_right = contact["right_FPPA"] - peak["right_FPPA"]
    trunk_max = max(abs(f["trunk_lean"]) for f in window)
    asym_ms, lead = _foot_contact_timing(window)
    wob_left, wob_right = _knee_wobble(window, stance_width)

    valgus = saturate(np.mean([delta_left, delta_right]), SAT_VALGUS)
    trunk = saturate(trunk_max, SAT_TRUNK)
    asymmetry = saturate(asym_ms, SAT_ASYMMETRY)
    wobble = saturate(np.mean([wob_left, wob_right]), SAT_WOBBLE)

    total = _clamp(WEIGHTS["valgus"] * valgus + WEIGHTS["trunk"] * trunk
                   + WEIGHTS["asymmetry"] * asymmetry + WEIGHTS["wobble"] * wobble)
    components = [
        ("Knee valgus", valgus, WEIGHTS["valgus"]),
        ("Trunk lean", trunk, WEIGHTS["trunk"]),
        ("Asymmetry", asymmetry, WEIGHTS["asymmetry"]),
        ("Wobble", wobble, WEIGHTS["wobble"]),
    ]
    flags = _landing_flags(valgus, trunk, asymmetry, wobble,
                           (delta_left, delta_right), trunk_max, asym_ms, lead,
                           (wob_left, wob_right))
    return {
        "delta_FPPA_left": delta_left, "delta_FPPA_right": delta_right,
        "trunk_max": trunk_max, "asym_ms": asym_ms, "lead": lead,
        "wobble_left": wob_left, "wobble_right": wob_right,
        "valgus_c": valgus, "trunk_c": trunk, "asym_c": asymmetry, "wobble_c": wobble,
        "total": total, "components": components, "flags": flags,
    }


# The 10 metrics
# (key, label) in the order they show on the charts
METRIC_DEFS = [
    ("knee_valgus", "Knee valgus"),
    ("sl_knee_control", "SL knee control"),
    ("timing_asymmetry", "Landing timing"),
    ("power_lsi", "Power LSI"),
    ("reach_asymmetry", "Reach asymmetry"),
    ("postural_control", "Balance / sway"),
    ("pelvic_drop", "Pelvic drop"),
    ("trunk_control", "Trunk lean"),
    ("squat_quality", "Squat depth"),
    ("shoulder_mobility", "Shoulder mobility"),
]
METRIC_WEIGHTS = {key: 0.1 for key, _ in METRIC_DEFS}

_QUALITY_RANK = {"good": 0, "partial": 1, "poor": 2}


def lsi_to_score(lsi_percent):
    """Turns left/right symmetry % into a risk score"""
    return _clamp((LSI_GOOD - lsi_percent) / (LSI_GOOD - LSI_FLOOR) * 100.0)


def _worst_quality(qualities):
    if not qualities:
        return "n/a"
    return max(qualities, key=lambda q: _QUALITY_RANK.get(q, 0))


def _power_lsi(results):
    """Symmetry score from the two hop heights, or None if a side is missing"""
    by_side = {s.get("side"): s for s in results if s.get("kind") == "balance_hop"}
    left, right = by_side.get("L"), by_side.get("R")
    if not (left and right):
        return None, []
    hop_left = left["extra"].get("hop_height_norm")
    hop_right = right["extra"].get("hop_height_norm")
    if not hop_left or not hop_right or max(hop_left, hop_right) <= 0:
        return None, []
    lsi = min(hop_left, hop_right) / max(hop_left, hop_right) * 100.0
    return lsi_to_score(lsi), [left["name"], right["name"]]


def _asymmetry_panel(results):
    """Left and right values for the tests done on both sides"""
    by_key = {(s.get("kind"), s.get("side")): s for s in results}
    panel = {}
    landing = next((s for s in results if s.get("kind") == "landing"), None)
    if landing:
        extra = landing.get("extra", {})
        panel["Knee valgus"] = (extra.get("valgus_left"), extra.get("valgus_right"))
    sls_l, sls_r = by_key.get(("single_leg_squat", "L")), by_key.get(("single_leg_squat", "R"))
    if sls_l and sls_r:
        panel["SL knee control"] = (sls_l["extra"]["knee_control"], sls_r["extra"]["knee_control"])
    bh_l, bh_r = by_key.get(("balance_hop", "L")), by_key.get(("balance_hop", "R"))
    if bh_l and bh_r:
        panel["Balance"] = (bh_l["extra"]["balance_score"], bh_r["extra"]["balance_score"])
        panel["Hop height"] = (bh_l["extra"]["hop_height_norm"] * 100.0,
                               bh_r["extra"]["hop_height_norm"] * 100.0)
    return panel


def compute_10_metrics(all_scores):
    """Combines the station scores into 10 metrics and a total.

    Skipped stations aren't in all_scores, so their metrics show "Not tested".
    """
    results = list(all_scores.values())
    quality_by_name = {s["name"]: s.get("capture_quality", "good") for s in results}
    lsi_score, lsi_sources = _power_lsi(results)

    metrics = []
    for key, name in METRIC_DEFS:
        if key == "power_lsi":
            score, sources = lsi_score, lsi_sources
        else:
            contributors = [s for s in results if key in s.get("domain", {})]
            sources = [s["name"] for s in contributors]
            score = (float(np.mean([s["domain"][key] for s in contributors]))
                     if contributors else None)
        quality = _worst_quality([quality_by_name[n] for n in sources])
        metrics.append({"key": key, "name": name, "score": score,
                        "band": risk_band(score), "tested": score is not None,
                        "sources": sources, "quality": quality})

    tested = [m for m in metrics if m["tested"]]
    if tested:
        weight_sum = sum(METRIC_WEIGHTS[m["key"]] for m in tested)
        composite = sum(METRIC_WEIGHTS[m["key"]] * m["score"] for m in tested) / weight_sum
    else:
        composite = None

    return {
        "metrics": metrics,
        "composite": composite,
        "composite_band": risk_band(composite),
        "asymmetry": _asymmetry_panel(results),
        "stations": quality_by_name,
    }
