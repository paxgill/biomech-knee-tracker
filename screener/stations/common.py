"""Pieces shared by more than one station"""

import numpy as np

from ..geometry import L_ANK, R_ANK
from ..signals import bumps, latest_still_level, median, still_level


# Hips rose at least 17% of leg length in 93 real jumps, and at most 6% while people lifted one leg.
JUMP_HIP_RISE = 0.08
TWO_FEET = 0.2              # lifted less of the time than this, it wasn't a single-leg test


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


def airborne(t, k, baseline, min_rise, max_s=1.5, travels=False):
    """Jumps, from both feet leaving the floor. Returns (start, top, end) indexes.

    travels is for jumping forward and stepping back again, which moves the floor in the picture.
    """
    rises = []
    for side in "LR":
        level = latest_still_level if travels else still_level
        floor = level(t, k[f"ankle_y_{side}"], tolerance=0.02 * baseline.leg) if len(t) > 2 else None
        if floor is None:
            return []
        rises.append(floor - k[f"ankle_y_{side}"])
    # the lower foot decides, so lifting one leg isn't a jump
    found = bumps(t, np.minimum(*rises), min_rise * baseline.leg, 0.35 * min_rise * baseline.leg,
                  min_s=0.1, max_s=max_s, settle=0.25)
    standing = still_level(t, k["hip_y"], tolerance=0.02 * baseline.leg, tallest=True)
    if standing is None:
        return found
    # a lifted leg can drag the other foot's tracking up with it, but the hips stay put
    return [(a, top, b) for a, top, b in found
            if standing - np.nanmin(k["hip_y"][a:b + 1]) > JUMP_HIP_RISE * baseline.leg]


def standing_leg_share(xy, side, baseline):
    """Share of time the other foot is clearly lifted, and share it's the wrong one"""
    stance, swing = (L_ANK, R_ANK) if side == "L" else (R_ANK, L_ANK)
    lift = (xy[:, stance, 1] - xy[:, swing, 1]) / baseline.leg
    lift = lift[np.isfinite(lift)]
    if not len(lift):
        return 0.0, 0.0
    return float((lift > 0.04).mean()), float((lift < -0.04).mean())
