"""Scores recorded video files with the same code the live session uses"""

import os

import numpy as np

from .geometry import DEFAULT_LEG_CM, L_ANK, LEGS, R_ANK, SHOULDERS, kinematics, make_baseline
from .session import Recorder
from .signals import clean, median
from .person import LOOK_EVERY_S, OnePerson
from .sources import video_frames

VIDEO_TYPES = (".mp4", ".mov", ".avi", ".m4v", ".mkv", ".webm")
STANDING_S = 0.8


def track_video(path, detector, mirrored=False, fps=None, progress=None):
    """Runs the pose detector over a whole file. Returns a raw Track."""
    if hasattr(detector, "somebody_else"):
        detector = OnePerson(detector, LOOK_EVERY_S / 2, background=False)
    if hasattr(detector, "restart"):
        detector.restart()
    recorder, size = Recorder(detector), (0, 0)
    for frame, t in video_frames(path, mirrored, fps):
        size = (frame.shape[1], frame.shape[0])
        recorder.add(t, detector.detect(frame, t))
        if len(recorder.t) == 1 and hasattr(detector, "lock"):
            detector.lock()
        if progress and len(recorder.t) % 100 == 0:
            progress(len(recorder.t))
    if not recorder.t:
        raise ValueError(f"No pictures could be read from {path}")
    return recorder.track(size)


def standing_baseline(track, leg_cm=DEFAULT_LEG_CM):
    """Finds the first calm two-footed stand in a clip. Returns (baseline, note).

    The note says so when there wasn't one and a stand-in had to be used.
    """
    cleaned = clean(track, 6.0)
    p = cleaned.xy
    seen = np.isfinite(p[:, list(LEGS + SHOULDERS)]).all(axis=(1, 2))
    if seen.sum() < 5:
        return None, "Your whole body was never clearly visible."
    k = kinematics(p)
    leg = float(np.nanpercentile(k["hip_ankle"][seen], 95))
    n = max(5, int(round(STANDING_S / np.median(np.diff(cleaned.t)))))
    for i in range(0, len(p) - n + 1, max(1, n // 6)):
        part = slice(i, i + n)
        if not seen[part].all():
            continue
        moving = max(np.ptp(k[name][part]) for name in ("hip_x", "hip_y", "ankle_y_L", "ankle_y_R"))
        tall = np.median(k["hip_ankle"][part]) > 0.95 * leg
        level = abs(np.median(p[part][:, L_ANK, 1] - p[part][:, R_ANK, 1])) < 0.05 * leg
        if moving < 0.03 * leg and tall and level:
            t = cleaned.t
            return make_baseline(cleaned.between(t[i], t[min(i + n, len(t) - 1)] + 1e-6), leg_cm), None
    rough = make_baseline(cleaned, leg_cm)
    if rough is None:
        return None, "Your whole body was never clearly visible."
    # no calm stand: use your tallest moments for size and a straight leg for angles
    rough.leg, rough.thigh = max(rough.leg, leg), max(rough.thigh, leg / 2)
    rough.fppa = {"L": 0.0, "R": 0.0}
    rough.trunk = rough.pelvis_px = rough.shoulder_px = 0.0
    rough.stance_width = median(k["ankle_sep"]) or rough.stance_width
    return rough, ("No still standing moment was found, so angles are compared with a perfectly straight leg. "
                   "Stand still for 2 seconds at the start next time.")


def score_clip(path, station, detector, baseline=None, leg_cm=DEFAULT_LEG_CM, **options):
    """(result, track, baseline) for one clip of one test"""
    track = track_video(path, detector, **options)
    note = None
    if baseline is None:
        baseline, note = standing_baseline(track, leg_cm)
    if baseline is None:
        # never clearly seen: score() needs a baseline only when there is something to measure
        track.vis[:] = 0.0
    result = station.score(track, baseline)
    if note and result["quality"] != "poor":
        result["quality"] = "partial"
    if note:
        result["quality_notes"].append(note)
    result["file"] = os.path.basename(path)
    return result, track, baseline


def match_batch(folder, slugs):
    """Matches files like landing.mp4 or deep_squat_tuesday.mov to tests.

    Returns ({slug: path}, calibration path or None, files that matched nothing).
    """
    found, calibration, unknown = {}, None, []
    for name in sorted(os.listdir(folder)):
        stem, ext = os.path.splitext(name.lower())
        if ext not in VIDEO_TYPES:
            continue
        path = os.path.join(folder, name)
        slug = next((s for s in sorted(slugs, key=len, reverse=True) if stem.startswith(s)), None)
        if stem.startswith("calibration"):
            calibration = path
        elif slug and slug not in found:
            found[slug] = path
        else:
            unknown.append(name)
    return found, calibration, unknown
