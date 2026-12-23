"""Plain-language findings: what stood out, how sure it is, what to try.

It says what the camera saw. It never predicts injury.
"""

from .scoring import WATCH, WATCH_FROM, WORK, WORK_FROM, score

ADVICE = {
    "knee_valgus": ("Your knees moved inward",
                    "Land and squat in front of a mirror. Aim your knees over your second toe, at half speed first."),
    "sl_knee_control": ("Both knees drifted inward in single-leg squats",
                        "Slow step-downs from a low step, 3 seconds down, keeping the knee over the foot."),
    "timing_asymmetry": ("One foot landed before the other",
                         "Small two-foot jumps on the spot. Listen for one sound, not two."),
    "power_lsi": ("One leg hopped lower than the other",
                  "Add a few extra single-leg calf raises and small hops on the lower side."),
    "reach_asymmetry": ("You reached further to one side",
                        "Slow side bends, spending a little longer on the shorter side."),
    "postural_control": ("You swayed a lot on one leg",
                         "Balance on one leg for 30 seconds while brushing your teeth, each side."),
    "pelvic_drop": ("Your hip dropped on the lifted side",
                    "Side planks and slow single-leg bridges, keeping your hips level."),
    "trunk_control": ("Your trunk leaned to one side",
                      "Squat slowly with hands on hips, and keep your shoulders level."),
    "squat_quality": ("Your squat was shallow or uneven",
                      "Squat to a chair, then a lower one as it gets easy. Keep weight even on both feet."),
    "shoulder_mobility": ("Your overhead reach was uneven or short",
                          "Slide your arms up a wall, only as high as both sides can go together."),
}


def _evidence(key, results, profile):
    """The measured lines behind a metric"""
    if key == "power_lsi":
        hop = profile["hop"]
        return [f"Your {hop['lower_side']} leg reached {hop['lsi']:.0f}% of the other, "
                f"give or take {hop['error']:.0f}."]
    parts = {"knee_valgus": ("knee_in", "knee_track"), "sl_knee_control": ("knee_in", "knee_over_foot"),
             "timing_asymmetry": ("timing",), "reach_asymmetry": ("side_reach",),
             "postural_control": ("sway_speed", "sway_area"), "pelvic_drop": ("pelvic_drop",),
             "trunk_control": ("trunk",), "squat_quality": ("squat_depth", "hip_level"),
             "shoulder_mobility": ("wrist_level", "shoulder_level", "reach_height")}[key]
    lines = []
    for r in results:
        if key not in r["domain"]:
            continue
        for c in r["components"]:
            if c["key"] in parts and c["score"] is not None and c["score"] >= WATCH_FROM:
                value = f"{c['value']:.0f} {c['unit']}".replace("cm2", "cm²").replace(" %", "%")
                if c["key"] == "timing" and r["extra"].get("timing_ms"):
                    value = f"{r['extra']['timing_ms']:.0f} ms apart"
                lines.append((c["score"], f"{r['name']}: {c['name'].lower()}, {value}"))
    return [text for _, text in sorted(lines, reverse=True)[:3]]


def _title(key, results):
    """Names the knee when only one of them moved inward"""
    title = ADVICE[key][0]
    if key not in ("knee_valgus", "sl_knee_control"):
        return title
    if key == "sl_knee_control":
        inward = {r["side"] for r in results if (r["domain"].get(key) or 0) >= WATCH_FROM}
        ending = "drifted inward in the single-leg squat"
    else:
        # knees that only closed in as a pair say nothing about one side
        inward = {s for r in results for s in "LR" if key in r["domain"]
                  and (score("knee_in", r["extra"].get(f"knee_in_{s}")) or 0) >= WATCH_FROM}
        ending = "moved inward"
    if len(inward) != 1:
        return title
    return f"Your {'left' if inward == {'L'} else 'right'} knee {ending}"


def build_findings(results, profile):
    """{"work": [...], "good": [...], "missing": [...], "headline": str}"""
    results = list(results)
    work, good, missing = [], [], []
    for m in profile["metrics"]:
        key = m["key"]
        if not m["tested"]:
            missing.append(m["name"])
        elif m["score"] >= WATCH_FROM:
            title, tip = _title(key, results), ADVICE[key][1]
            work.append({"key": key, "title": title, "score": m["score"], "band": m["band"], "try": tip,
                         "evidence": _evidence(key, results, profile), "quality": m["quality"]})
        else:
            good.append({"key": key, "title": m["name"], "score": m["score"]})
    work.sort(key=lambda f: -f["score"])

    hop = profile["hop"]
    if hop and hop.get("no_hop_side"):
        side = "left" if hop["no_hop_side"] == "L" else "right"
        work.insert(0, {"key": "no_hop", "title": f"No hops seen on your {side} leg", "score": None,
                        "band": "Worth watching", "quality": "partial",
                        "evidence": ["The other leg hopped fine, so there is nothing to compare it with."],
                        "try": "If you just ran out of time, do the test again. If you tried and couldn't, "
                               "that's worth showing a physio."})

    measured = profile["tested_count"]
    if not measured:
        headline = "Nothing could be measured this time."
    elif not work and any(r["band"] in (WATCH, WORK) for r in results):
        headline = "Mostly steady. One of the tests below is still worth a look."
    elif not work:
        headline = "Nothing stood out. Your movement looked steady today."
    else:
        first = work[0]["title"]
        rest = len(work) - 1
        headline = first + (f", plus {rest} more thing{'s' if rest > 1 else ''} to look at." if rest else ".")
        if work[0]["score"] is not None and work[0]["score"] <= WORK_FROM:
            headline = headline[:-1] + ", mildly." if not rest else headline
    return {"work": work, "good": good, "missing": missing, "headline": headline}
