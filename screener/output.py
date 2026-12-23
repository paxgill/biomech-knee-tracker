"""Saves a session: its own folder with the report, pictures, CSVs and session.json"""

import csv
import json
import os

import numpy as np

from . import SCORING_VERSION
from .findings import build_findings
from .geometry import (L_ANK, L_HIP, L_KNEE, L_SH, L_WRIST, R_ANK, R_HIP, R_KNEE, R_SH, R_WRIST, kinematics)
from .history import _read_session, compare, compare_scores, load_sessions
from .report_html import render_report
from .report_image import save_landing_image, save_profile_image
from .scoring import build_profile
from .signals import gate


def _plain(value):
    """numpy to plain JSON types. NaN becomes null."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def save_track_csv(track, path):
    """One row per frame, as recorded. Joints that weren't seen are left empty."""
    seen = gate(track)
    p, k = seen.xy, kinematics(seen.xy)
    columns = {"timestamp_ms": (track.t - track.t[0]) * 1000 if len(track) else track.t,
               "left_FPPA": k["fppa_L"], "right_FPPA": k["fppa_R"], "trunk_lean": k["trunk_lean"],
               "hip_x": k["hip_x"], "hip_y": k["hip_y"]}
    for name, joint in (("left_sh", L_SH), ("right_sh", R_SH), ("left_wrist", L_WRIST), ("right_wrist", R_WRIST),
                        ("left_hip", L_HIP), ("right_hip", R_HIP), ("left_knee", L_KNEE), ("right_knee", R_KNEE),
                        ("left_ankle", L_ANK), ("right_ankle", R_ANK)):
        columns[f"{name}_x"], columns[f"{name}_y"] = p[:, joint, 0], p[:, joint, 1]
    columns["leg_visibility"] = track.vis[:, [L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK]].min(axis=1)
    phase = np.full(len(track), "", dtype=object)
    for name, (start, end) in track.phases.items():
        phase[(track.t >= start) & (track.t < end)] = name
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(columns) + ["phase"])
        for i in range(len(track)):
            writer.writerow([f"{c[i]:.3f}" if np.isfinite(c[i]) else "" for c in columns.values()] + [phase[i]])


def save_profile_csv(profile, path):
    """One row per metric plus the total, same columns as the first version"""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric_name", "raw_value", "normalized_score", "band", "source_stations", "capture_quality"])
        for m in profile["metrics"]:
            score = "" if m["score"] is None else f"{m['score']:.1f}"
            writer.writerow([m["name"], score, score, m["band"], "; ".join(m["sources"]), m["quality"]])
        overall = "" if profile["composite"] is None else f"{profile['composite']:.1f}"
        writer.writerow(["COMPOSITE", overall, overall, profile["composite_band"], "all tested metrics", ""])


def session_folder(root, when, demo=False):
    """A new folder named after the time. Never reuses an existing one."""
    base = os.path.join(root, ("demo_" if demo else "") + when.strftime("%Y%m%d_%H%M%S"))
    folder, n = base, 2
    while os.path.exists(folder):
        folder, n = f"{base}_{n}", n + 1
    os.makedirs(folder)
    return folder


def save_session(root, results, tracks, meta, baseline=None, old_folder=None, past=None, log=print):
    """Writes everything and returns the folder.

    results and tracks are dicts by station slug. meta needs when, source,
    side_check and leg_cm. past overrides the sessions found on disk.
    """
    demo = meta["source"] == "demo"
    ordered = list(results.values())
    profile = build_profile(ordered)
    findings = build_findings(ordered, profile)
    folder = session_folder(root, meta["when"], demo)

    data = _plain({"version": SCORING_VERSION, "when": meta["when"].isoformat(), "source": meta["source"],
                   "side_check": meta["side_check"], "leg_cm": meta["leg_cm"], "note": meta.get("note", ""),
                   "baseline": baseline.to_dict() if baseline else None,
                   "results": ordered, "profile": profile})
    path = os.path.join(folder, "session.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=1, allow_nan=False)

    if past is None:
        past = [s for s in load_sessions(root, old_folder, demo) if os.path.dirname(s["path"]) != folder]
    past = [s for s in past if s["when"] <= meta["when"]]
    current = _read_session(path)
    same_rules = sum(s["version"] == SCORING_VERSION for s in past)
    history = (compare(current, past), compare_scores(current, past), (same_rules, len(past) - same_rules))

    with open(os.path.join(folder, "report.html"), "w", encoding="utf-8") as handle:
        handle.write(render_report(ordered, profile, findings, meta, history))
    save_profile_image(profile, os.path.join(folder, "profile.png"), demo)
    save_profile_csv(profile, os.path.join(folder, "profile.csv"))
    for slug, track in tracks.items():
        save_track_csv(track, os.path.join(folder, f"{slug}.csv"))
    if results.get("landing"):
        save_landing_image(results["landing"], os.path.join(folder, "landing_detail.png"))
    print_summary(profile, findings, log)
    log(f"\nSaved to {folder}")
    return folder


def print_summary(profile, findings, log=print):
    overall = profile["composite"]
    why = f" because of {profile['composite_band_from'].lower()}" if profile["composite_band_from"] else ""
    log("\n" + "=" * 56)
    log("  " + findings["headline"])
    log("  Overall: " + ("not enough measured for a score" if overall is None
                         else f"{overall:.0f}/100, {profile['composite_band'].lower()}{why} (lower is steadier)"))
    for i, f in enumerate(findings["work"][:3], 1):
        score = "" if f["score"] is None else f" ({f['score']:.0f})"
        log(f"    {i}. {f['title']}{score}")
    log(f"  Measured: {profile['tested_count']} of 10 metrics")
    log("  A training aid. It doesn't diagnose or predict injury.")
    log("=" * 56)
