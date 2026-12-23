"""Turning measurements into 0-100 scores. Higher always means more to work on.

A score is 0 up to `start` and climbs in a straight line to 100 at `full`.
Something that wasn't measured has score None. It never becomes 0.
"""

from dataclasses import dataclass

import numpy as np

STEADY, WATCH, WORK, UNMEASURED = ("Looks steady", "Worth watching", "Work on this", "Not measured")
WATCH_FROM, WORK_FROM = 30.0, 60.0

OWN = "app's choice"
INFORMED = "app's choice, informed by research"
CONVENTION = "common convention"


@dataclass(frozen=True)
class Threshold:
    start: float
    full: float
    unit: str
    basis: str
    why: str


# None of these is a proven injury cut-off. I couldn't find one that holds up.
THRESHOLDS = {
    "knee_in": Threshold(
        5, 25, "deg", INFORMED,
        "Healthy adults average about 5-11 deg in single-leg squats and landings (Munro 2012), "
        "so small angles are ordinary. In the 18 healthy adults I checked, 98% of jump landings moved inward "
        "less than 5 deg. The 25 deg end is a round number."),
    "trunk": Threshold(5, 20, "deg", INFORMED,
                       "Healthy adults lean about 5 deg (SD 5) in single-leg squats (Werner 2019). In the 18 healthy "
                       "adults I checked, 95% of jump landings stayed under 9 deg."),
    "timing": Threshold(0, 100, "ms", OWN,
                        "Counted only beyond one camera frame, since the camera can't see finer than that."),
    "wobble": Threshold(0.5, 3, "cm", OWN, "Side-to-side knee shake left after removing the smooth movement."),
    "squat_depth": Threshold(45, 15, "% of leg", INFORMED,
                             "Thighs level with the floor is a hip drop of roughly half a leg length. "
                             "Seen from the front it reads a little less, so 45% gets full marks."),
    "hip_level": Threshold(1, 5, "cm", OWN, "Left/right hip height difference at the bottom."),
    "knee_track": Threshold(4, 20, "cm", OWN,
                            "How much closer the knees get, compared with the feet, on the way down. "
                            "Set so both knees moving in scores about the same here as on the angle."),
    "pelvic_drop": Threshold(2, 7, "cm", INFORMED,
                             "Hip on the lifted side dropping below the standing side. Healthy adults average about "
                             "6 or 7 deg in single-leg squats (Werner 2019), which is near 3 cm across the hips."),
    "knee_over_foot": Threshold(3, 10, "cm", OWN, "Knee drifting inside the standing foot."),
    "steadiness": Threshold(1, 5, "cm", OWN, "Side-to-side hip movement during a rep."),
    "thigh_level": Threshold(3, 15, "cm", OWN,
                             "One knee higher than the other at the top. Idea from the tuck jump assessment."),
    "foot_width": Threshold(3, 15, "cm", OWN,
                            "Feet wider or narrower than shoulders. Idea from the tuck jump assessment."),
    "fatigue": Threshold(5, 40, "points", OWN, "How much the landing score rose from first to last jumps."),
    "sway_speed": Threshold(1, 4, "cm/s", OWN,
                            "Side-to-side speed of the hips. Force-plate norms don't apply here."),
    "sway_width": Threshold(2, 5, "cm", OWN,
                            "How wide the hips wander side to side. The same cut-offs as the old sway area, as a width."),
    "wrist_level": Threshold(2, 8, "cm", OWN, "Left/right wrist height with both arms up."),
    "shoulder_level": Threshold(1, 5, "cm", OWN, "Left/right shoulder height, compared with standing."),
    "reach_height": Threshold(95, 60, "% of arm", OWN, "Wrist height above the shoulder. 100% is a straight vertical arm."),
    "side_reach": Threshold(3, 20, "cm", OWN, "Left/right difference in side reach."),
    "hop_lsi": Threshold(90, 50, "%", CONVENTION,
                         "90% left/right match is a common return-to-sport habit, not proof of safety. "
                         "The 50% end is my choice."),
}


# How much (less, more) the true value can be than the one shown. From 6 people kept out of all
# the tuning, against motion capture and force plates: 95% of errors were within this. Anything
# not listed has only been tried on simulated people.
CHECKED = {
    ("landing", "knee_in"): (-5, 7),
    ("landing", "timing"): (-34, 28),
    # Reads knees about 6 deg too far outward. Not corrected, because nobody I checked had knees
    # going inward, and the error got smaller the straighter the knees were.
    ("deep_squat", "knee_in"): (-2, 13),
    ("deep_squat", "squat_depth"): (-2, 2),
}


def close_call(kind, parts, name, result=None):
    """(measure, less, more) if its known error could change the label, else None.

    name is the measure that set the label, or None if the average did. Then it looks for a
    main measure that could really be bad enough to beat that label, `result`.
    """
    order = (STEADY, WATCH, WORK)
    for p in parts:
        error = CHECKED.get((kind, p["key"]))
        if not error or p["score"] is None:
            continue
        ends = [band(score(p["key"], p["value"] + step)) for step in (error[0], 0, error[1])]
        if name is None and (result not in order or p["key"] not in MAIN
                             or max(map(order.index, ends)) <= order.index(result)):
            continue
        if name in (None, p["name"]) and len(set(ends)) > 1:
            return (p["name"], *error)
    return None


def clamp(value, lo=0.0, hi=100.0):
    return float(max(lo, min(hi, value)))


def score(key, value):
    """0-100 for one measurement, or None if there is nothing to score"""
    if value is None or not np.isfinite(value):
        return None
    t = THRESHOLDS[key]
    return clamp((value - t.start) / (t.full - t.start) * 100.0)


def band(value):
    if value is None:
        return UNMEASURED
    if value < WATCH_FROM:
        return STEADY
    return WATCH if value <= WORK_FROM else WORK


# The measures this app is really about. An average must never hide one of these.
MAIN = {"knee_in", "knee_track", "knee_over_foot", "pelvic_drop", "trunk",
        "knee_valgus", "sl_knee_control", "trunk_control"}


def label(average, parts):
    """(band, name of the part that set it, or None if the average did).

    A good average can hide one bad knee, so the band is the worst of the
    average and every main measure. Any other measure in the "work on this"
    range still stops the band from being "looks steady".
    """
    result, reason = band(average), None
    if average is None:
        return result, reason
    order = (STEADY, WATCH, WORK)
    for p in sorted((p for p in parts if p["score"] is not None), key=lambda p: -p["score"]):
        own = band(p["score"])
        if p["key"] not in MAIN:
            own = WATCH if own == WORK else STEADY
        if order.index(own) > order.index(result):
            result, reason = own, p["name"]
    return result, reason


def component(name, key, value, weight, reason="", detail=""):
    """One scored line of a station result"""
    s = score(key, value)
    return {"name": name, "key": key, "score": s, "weight": weight,
            "value": None if s is None else float(value), "unit": THRESHOLDS[key].unit,
            "reason": "" if s is not None else (reason or "not seen clearly enough"),
            "detail": detail}


def weighted_total(components):
    """Weighted mean of what was measured. None if under half the weight was."""
    got = [(c["score"], c["weight"]) for c in components if c["score"] is not None]
    have, want = sum(w for _, w in got), sum(c["weight"] for c in components)
    if not got or have < 0.5 * want:
        return None
    return float(sum(s * w for s, w in got) / have)


def mean_known(*values):
    got = [v for v in values if v is not None]
    return float(np.mean(got)) if got else None


def worst_known(*values):
    got = [v for v in values if v is not None]
    return float(max(got)) if got else None


# The 10 metrics, in the order they show on the charts
METRIC_DEFS = [
    ("knee_valgus", "Knee moving inward"),
    ("sl_knee_control", "Single-leg knee control"),
    ("timing_asymmetry", "Landing timing"),
    ("power_lsi", "Hop left/right match"),
    ("reach_asymmetry", "Side reach match"),
    ("postural_control", "Balance"),
    ("pelvic_drop", "Hip drop"),
    ("trunk_control", "Trunk lean"),
    ("squat_quality", "Squat depth and level"),
    ("shoulder_mobility", "Overhead reach"),
]
MIN_METRICS_FOR_OVERALL = 3
QUALITY_RANK = {"good": 0, "partial": 1, "poor": 2}


def hop_symmetry(results):
    """Left/right hop comparison with its error band, or None if a side is missing"""
    sides = {r["side"]: r for r in results if r["kind"] == "balance_hop"}
    if "L" not in sides or "R" not in sides:
        return None
    left, right = (sides[s]["extra"].get("hop_height_norm") for s in "LR")
    if not left or not right:
        hopped = {"L": left, "R": right}
        missing = [s for s in "LR" if not hopped[s] and sides[s]["quality"] != "poor"
                   and not sides[s]["extra"].get("wrong_leg") and not sides[s]["extra"].get("two_feet")]
        missing += [s for s in "LR" if not hopped[s] and s not in missing and sides[s]["seen"] >= 0.8
                    and not sides[s]["extra"].get("wrong_leg") and not sides[s]["extra"].get("two_feet")]
        # one leg hopped and the other didn't: no percentage, but worth saying loudly
        one_sided = missing[0] if len(missing) == 1 and (left or right) else None
        return {"lsi": None, "error": None, "score": None, "beyond_error": False, "sources": [],
                "no_hop_side": one_sided} if one_sided else None
    err_l, err_r = (sides[s]["extra"].get("hop_error_norm") or 0.0 for s in "LR")
    lsi = min(left, right) / max(left, right) * 100.0
    error = lsi * float(np.hypot(err_l / left, err_r / right))
    real = lsi + error < 100.0
    # only counts when it's clearly under 90%, even after allowing for the error
    clear = lsi + error < THRESHOLDS["hop_lsi"].start
    return {"lsi": lsi, "error": error, "lower_side": "left" if left < right else "right",
            "beyond_error": real, "score": score("hop_lsi", lsi) if clear else 0.0,
            "sources": [sides["L"]["name"], sides["R"]["name"]]}


def _metric_score(results, key):
    """The worst result of any side in any test, so a good one can't cancel a bad one"""
    got = [(r["domain"][key], r["name"]) for r in results if r.get("domain", {}).get(key) is not None]
    return worst_known(*(v for v, _ in got)), [name for _, name in got]


def build_profile(results):
    """Combines station results into the 10 metrics and an overall score"""
    results = list(results)
    quality = {r["name"]: r["quality"] for r in results}
    hop = hop_symmetry(results)
    metrics = []
    for key, name in METRIC_DEFS:
        if key == "power_lsi":
            value, sources = (hop["score"], hop["sources"]) if hop else (None, [])
        else:
            value, sources = _metric_score(results, key)
        worst = max((quality[s] for s in sources), key=QUALITY_RANK.get, default="n/a")
        metrics.append({"key": key, "name": name, "score": value, "band": band(value),
                        "tested": value is not None, "sources": sources, "quality": worst})
    tested = [m["score"] for m in metrics if m["tested"]]
    overall = float(np.mean(tested)) if len(tested) >= MIN_METRICS_FOR_OVERALL else None
    overall_band, reason = label(overall, metrics)
    if hop and hop.get("no_hop_side") and overall_band == STEADY:
        overall_band, reason = WATCH, "No hops on one leg"
    return {"metrics": metrics, "composite": overall, "composite_band": overall_band, "composite_band_from": reason,
            "tested_count": len(tested), "hop": hop, "sides": side_panel(results)}


def side_panel(results):
    """Left/right pairs in real units: {label: {L, R, unit, noise}}"""
    panel = {}
    for r in results:
        for label, pair in r.get("sides", {}).items():
            entry = panel.setdefault(label, {"L": None, "R": None})
            entry.update({k: v for k, v in pair.items() if v is not None})
    return panel
