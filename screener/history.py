"""Past sessions, and whether a change is bigger than the usual noise.

Two sessions on the same day can differ by several degrees for no reason other
than how you stood. So every change is compared with a noise band first.
"""

import csv
import glob
import json
import os
from datetime import datetime

import numpy as np

from . import SCORING_VERSION
from .scoring import METRIC_DEFS

USUAL_FROM = 5              # recent sessions that make up "your usual"
SCORE_NOISE = 15.0          # points, app's choice
HOP_NOISE_CM = 2.0

# (key, label, words for up and down, True if up is worse, None if neither is)
WORDS = {
    "Knee inward, landing": ("more inward", "less inward", True),
    "Knee inward, deep squat": ("more inward", "less inward", True),
    "Knee inward, single-leg squat": ("more inward", "less inward", True),
    "Knee inward, tuck jumps": ("more inward", "less inward", True),
    "Hip drop, single-leg squat": ("more drop", "less drop", True),
    "Balance sway speed": ("more sway", "less sway", True),
    "Hop height (hip rise)": ("higher", "lower", False),
    "Side reach": ("further", "shorter", False),
}

# Names used by the first version of this app
OLD_NAMES = {"Knee valgus": "knee_valgus", "SL knee control": "sl_knee_control",
             "Landing timing": "timing_asymmetry", "Power LSI": "power_lsi",
             "Reach asymmetry": "reach_asymmetry", "Balance / sway": "postural_control",
             "Pelvic drop": "pelvic_drop", "Trunk lean": "trunk_control",
             "Squat depth": "squat_quality", "Shoulder mobility": "shoulder_mobility"}


def _number(value):
    """A finite number or None. Anything else means the file is damaged."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not abs(value) < 1e6:
        raise ValueError("not a sensible number")
    return float(value)


def _read_session(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    profile = data["profile"]
    trusted = [r for r in data["results"] if r["quality"] != "poor"]
    sides = {}
    for result in trusted:
        for label, pair in result.get("sides", {}).items():
            known = {k: v if k == "unit" else _number(v) for k, v in pair.items()}
            sides.setdefault(label, {}).update({k: v for k, v in known.items() if v is not None})
    return {"when": datetime.fromisoformat(data["when"]).replace(tzinfo=None), "version": data["version"],
            "source": str(data["source"]), "overall": _number(profile["composite"]), "sides": sides,
            "metrics": {str(m["key"]): _number(m["score"]) for m in profile["metrics"]}, "path": path}


def _read_old_csv(path):
    """A session_*_profile.csv from the first version. Scores only."""
    stamp = os.path.basename(path)[len("session_"):-len("_profile.csv")]
    metrics, overall = {}, None
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            value = _number(float(row["normalized_score"])) if row.get("normalized_score") else None
            if row["metric_name"] == "COMPOSITE":
                overall = value
            elif row["metric_name"] in OLD_NAMES:
                metrics[OLD_NAMES[row["metric_name"]]] = value
    return {"when": datetime.strptime(stamp, "%Y%m%d_%H%M%S"), "version": 1, "source": "camera",
            "overall": overall, "sides": {}, "metrics": metrics, "path": path}


def load_sessions(folder, old_folder=None, demo=False):
    """Every readable past session, oldest first. Broken files are skipped."""
    found = []
    readers = [(p, _read_session) for p in glob.glob(os.path.join(folder, "*", "session.json"))]
    if old_folder:
        readers += [(p, _read_old_csv) for p in glob.glob(os.path.join(old_folder, "session_*_profile.csv"))]
    for path, reader in readers:
        try:
            session = reader(path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            print(f"Couldn't read a past session, skipping it: {path}")
            continue
        if (session["source"] == "demo") == demo:
            found.append(session)
    return sorted(found, key=lambda s: s["when"])


def judge(now, before, floor, words=("higher", "lower")):
    """Compares a value with your usual. before is oldest first, without missing values."""
    if now is None:
        return None
    if not before:
        return {"now": now, "usual": None, "change": None, "noise": floor, "verdict": "First time",
                "real": False}
    recent = before[-USUAL_FROM:]
    usual = float(np.median(recent))
    noise = floor
    if len(recent) >= 4:
        # your own session-to-session scatter, if it's larger than the default
        noise = max(floor, 2.77 * float(np.std(recent, ddof=1)))
    change = now - usual
    real = abs(change) > noise
    return {"now": now, "usual": usual, "change": change, "noise": noise, "real": real,
            "verdict": (words[0] if change > 0 else words[1]) if real else "Within normal noise"}


def compare(current, past):
    """Rows of change since your usual. Only uses sessions scored by the same rules."""
    past = [s for s in past if s["version"] == SCORING_VERSION]
    rows = []
    for label, pair in current["sides"].items():
        for side in "LR":
            now = pair.get(side)
            if now is None:
                continue
            series = [s["sides"][label][side] for s in past
                      if s["sides"].get(label, {}).get(side) is not None]
            floor = pair.get("noise")
            if floor is None:
                floor = max(HOP_NOISE_CM, 1.41 * (pair.get(f"err_{side}") or 0.0))
            up, down, up_is_worse = WORDS.get(label, ("higher", "lower", None))
            row = judge(now, series, floor, (up, down))
            row.update(label=label, side=side, unit=pair.get("unit", ""), series=series + [now],
                       worse=bool(row["real"] and up_is_worse is not None
                                  and (row["change"] > 0) == up_is_worse))
            rows.append(row)
    return rows


def compare_scores(current, past):
    past = [s for s in past if s["version"] == SCORING_VERSION]
    rows = []
    for key, name in METRIC_DEFS:
        now = current["metrics"].get(key)
        series = [s["metrics"][key] for s in past if s["metrics"].get(key) is not None]
        row = judge(now, series, SCORE_NOISE, ("more to work on", "steadier"))
        if row:
            row.update(label=name, key=key, series=series + [now])
            rows.append(row)
    return rows


def print_history(sessions):
    if not sessions:
        print("No past sessions yet.")
        return
    print(f"{'Date':18s} {'Source':8s} {'Overall':>8s}   Measured")
    for s in sessions:
        overall = "-" if s["overall"] is None else f"{s['overall']:.0f}"
        measured = sum(v is not None for v in s["metrics"].values())
        old = "   (older scoring rules, not comparable)" if s["version"] != SCORING_VERSION else ""
        print(f"{s['when']:%Y-%m-%d %H:%M}   {s['source']:8s} {overall:>8s}   {measured} of 10{old}")
    latest = sessions[-1]
    rows = [r for r in compare(latest, sessions[:-1]) if r["usual"] is not None]
    if rows:
        print(f"\nLatest session against your usual (middle of the last {USUAL_FROM}):")
        for r in rows:
            side = "left" if r["side"] == "L" else "right"
            print(f"  {r['label']} ({side}): {r['now']:.1f} {r['unit']}, usually {r['usual']:.1f}. "
                  f"{r['verdict']} (noise is about {r['noise']:.1f})")
