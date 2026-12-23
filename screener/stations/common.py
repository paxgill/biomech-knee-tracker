"""Pieces shared by more than one station"""

import numpy as np

from ..geometry import L_ANK, R_ANK
from ..signals import bumps, median, still_level


def squat_reps(t, k, baseline, min_depth):
    """Finds squats. Returns (reps, depth series in pixels).

    Standing height is the high end of where the hips spent their time, so it
    doesn't matter if you had already started moving.
    """
    hip_y = k["hip_y"]
    if not np.isfinite(hip_y).any():
        return [], np.zeros(len(t))
    standing = float(np.nanpercentile(hip_y, 10))
    depth = hip_y - standing
    enter = max(min_depth * baseline.leg, 0.5 * float(np.nanpercentile(depth, 95)))
    return bumps(t, depth, enter, 0.4 * enter, min_s=0.4, max_s=10.0), depth


def near_bottom(depth, rep, share=0.8):
    """Indexes of the deepest part of a rep, a short window instead of one frame"""
    start, bottom, end = rep
    idx = np.arange(start, end + 1)
    with np.errstate(invalid="ignore"):
        return idx[depth[start:end + 1] >= share * depth[bottom]]


def knee_in_at_bottom(k, depth, rep, side, baseline):
    """Inward knee change from standing, at the bottom of a rep.

    In a deep squat the thigh points at the camera and the angle is unusable
    there, so it steps back to the deepest part that can be read.
    """
    for share in (0.8, 0.6, 0.4):
        value = median(k[f"fppa_{side}"][near_bottom(depth, rep, share)])
        if value is not None:
            return value - baseline.fppa[side]
    return None


def airborne(t, k, baseline, min_rise, max_s=1.5):
    """Jumps, from both feet leaving the floor. Returns (start, top, end) indexes."""
    ankles = (k["ankle_y_L"] + k["ankle_y_R"]) / 2
    floor = still_level(t, ankles, tolerance=0.02 * baseline.leg)
    if floor is None:
        return []
    return bumps(t, floor - ankles, min_rise * baseline.leg, 0.35 * min_rise * baseline.leg,
                 min_s=0.1, max_s=max_s)


def standing_leg_share(xy, side, baseline):
    """Share of time the other foot is clearly lifted, and share it's the wrong one"""
    stance, swing = (L_ANK, R_ANK) if side == "L" else (R_ANK, L_ANK)
    lift = (xy[:, stance, 1] - xy[:, swing, 1]) / baseline.leg
    lift = lift[np.isfinite(lift)]
    if not len(lift):
        return 0.0, 0.0
    return float((lift > 0.04).mean()), float((lift < -0.04).mean())
