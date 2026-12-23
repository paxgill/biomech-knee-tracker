"""Plain-language findings: what stood out, how sure it is, what to try.

It says what the camera saw. It never predicts injury.
"""

from .geometry import TURN_TOO_FAR, TURN_UNSURE
from .scoring import CHECKED, MIN_METRICS_FOR_OVERALL, UNMEASURED, WATCH, WATCH_FROM, WORK, WORK_FROM, score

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
             "postural_control": ("sway_speed", "sway_width"), "pelvic_drop": ("pelvic_drop",),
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
    if key == "squat_quality":
        high = {c["key"] for r in results if key in r["domain"] for c in r["components"] if (c["score"] or 0) >= WATCH_FROM}
        return {(True, False): "Your squat was shallow", (False, True): "Your hips weren't level in the squat"}.get(
            ("squat_depth" in high, "hip_level" in high), title)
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
    elif not work and (measured < MIN_METRICS_FOR_OVERALL or all(r["band"] == UNMEASURED for r in results)):
        headline = "Nothing stood out, but only a little could be measured."
    elif not work:
        headline = "Nothing stood out. Your movement looked steady today."
    else:
        first = work[0]["title"]
        rest = len(work) - 1
        headline = first + (f", plus {rest} more thing{'s' if rest > 1 else ''} to look at." if rest else ".")
        if work[0]["score"] is not None and work[0]["score"] <= WORK_FROM:
            headline = headline[:-1] + ", mildly." if not rest else headline
    return {"work": work, "good": good, "missing": missing, "headline": headline}


# In the summary's "how sure": the measure behind each finding that was compared with a lab
LAB_CHECKED = {"knee_valgus": "knee_in", "timing_asymmetry": "timing", "squat_quality": "squat_depth"}


def _sources(key, results):
    """Tests that put this metric where it is: the ones with its worst score"""
    got = [(r["domain"][key], r) for r in results if (r.get("domain") or {}).get(key) is not None]
    worst = max((v for v, _ in got), default=None)
    return [r for v, r in got if v == worst]


def _how_sure(results, findings):
    """(level, reasons). Never more than "fairly sure", since this is one camera on one day."""
    measured = [r for r in results if r["band"] != UNMEASURED]
    if not measured and not findings["work"]:
        return "Not sure of anything", ["No test gave a clear enough recording to score."]
    reasons, doubts, checked = [], 0 if measured else 2, False
    if findings["work"]:
        key = findings["work"][0]["key"]
        behind = _sources(key, results) or [r for r in results if r["kind"] == "balance_hop" and r["quality"] != "good"]
        measure = LAB_CHECKED.get(key)
        # a finding can also come from a measure next to the checked one
        checked = bool(behind) and all((r["kind"], measure) in CHECKED and r["domain"].get(key) == next(
            (c["score"] for c in r["components"] if c["key"] == measure), None) for r in behind)
        reasons.append("The first finding uses a measure I checked against a motion capture lab, on 6 healthy adults."
                       if checked else "The first finding uses a measure that has only been tried on simulated people.")
        if any(r["quality"] != "good" for r in behind):
            doubts += 1
            reasons.append(f"Its recording wasn't clean ({behind[0]['name'].lower()}).")
    else:
        reasons.append("Steady means nothing big enough for one camera to see. Small things can be missed.")
    turned = [r["name"].lower() for r in results if r.get("turned") is not None and abs(r["turned"]) >= TURN_UNSURE]
    if turned:
        doubts += 1
        reasons.append(f"You were turned away from the camera in {_listed(turned)}, which fakes knee and lean numbers.")
    close = [r["name"].lower() for r in measured if r.get("close_call")]
    if close:
        doubts += 1
        reasons.append(f"Close call in {_listed(close)}: the known error is big enough to change the label.")
    clean = sum(r["quality"] == "good" for r in results)
    if clean < len(results) / 2:
        doubts += 1
    if doubts >= 2:
        return "Not very sure", reasons
    if doubts or not checked:
        return "Somewhat sure", reasons
    return "Fairly sure", reasons


def _listed(names):
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1] if len(names) < 4 else f"{len(names)} tests"


def build_summary(results, findings):
    """The report's first screen: {"found": [...], "level": str, "clean": str, "why": [...], "now": [...]}"""
    results = list(results)
    found = [f["title"] for f in findings["work"][:3]]
    if findings["good"]:
        found.append("Steady: " + ", ".join(g["title"].lower() for g in findings["good"][:4]))
    if not found:
        found = ["No test could be scored."]
    now = []
    redo = [r for r in results if r["band"] == UNMEASURED]
    if redo:
        turned = [r for r in redo if r.get("turned") is not None and abs(r["turned"]) >= TURN_TOO_FAR]
        names = _listed([r["name"].lower() for r in (turned or redo)])
        now.append(f"Do {names} again, " + ("facing the camera squarely." if turned else "since it couldn't be scored."
                                            if len(turned or redo) == 1 else "since they couldn't be scored."))
    if findings["work"]:
        now.append(findings["work"][0]["try"])
        now.append("Run this again in a week or two. One session is only a snapshot.")
    elif findings["good"]:
        now.append("Nothing to work on from this. Run it again in a few weeks to see if it holds.")
    level, why = _how_sure(results, findings)
    clean = sum(r["quality"] == "good" for r in results)
    return {"found": found, "level": level, "clean": f"{clean} of {len(results)} recording{'' if len(results) == 1 else 's'} clean",
            "why": why, "now": now[:3]}
