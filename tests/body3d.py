"""A second simulated person, built differently from screener/synth.py on purpose.

This one has rigid 3D legs seen through a perspective camera, so jumping toward
the camera makes it bigger and moves the floor, like a real clip. The knee
angle isn't set directly. truth() works it out from the clean points instead.
"""

import numpy as np

from screener.geometry import Track, make_baseline
from screener.stations import by_slug

THIGH, SHANK = 0.42, 0.43       # metres. X to the right of the picture, Y up, Z toward the camera
AIR, CROUCH = 0.38, 0.48        # seconds in the air, then bending and rising again
TAKEOFF = 1.6


def hump(u):
    return 0.5 - 0.5 * np.cos(2 * np.pi * u) if 0 <= u <= 1 else 0.0


def knee(hip, ankle, inward, turn):
    """Where the knee has to be. turn swings it from straight ahead toward the other leg."""
    line = ankle - hip
    length = min(np.linalg.norm(line), THIGH + SHANK - 1e-6)
    line = line / np.linalg.norm(line)
    along = (THIGH ** 2 - SHANK ** 2 + length ** 2) / (2 * length)
    out = np.sqrt(max(THIGH ** 2 - along ** 2, 0.0))
    ahead = np.array([0, 0, 1.0]) - line[2] * line
    ahead /= np.linalg.norm(ahead)
    side = np.array([inward, 0, 0.0]) - inward * line[0] * line
    side -= ahead * (side @ ahead)
    side /= np.linalg.norm(side)
    return hip + along * line + out * (np.cos(turn) * ahead + np.sin(turn) * side)


def body(hip_x=0.0, hip_y=0.90, z=0.0, feet=(0.0, 0.0), foot_x=(0.17, -0.17), turn=(0.0, 0.0), sit_back=0.0):
    p = np.zeros((33, 3))
    hip = np.array([hip_x, hip_y, z - sit_back])
    p[23], p[24] = hip + [0.12, 0, 0], hip - [0.12, 0, 0]
    for i, inward in ((0, -1), (1, 1)):
        p[27 + i] = [foot_x[i], 0.08 + feet[i], z]
        p[25 + i] = knee(p[23 + i], p[27 + i], inward, np.radians(turn[i]))
        p[29 + i], p[31 + i] = p[27 + i] + [0, -0.05, -0.05], p[27 + i] + [0, -0.06, 0.13]
        shoulder = hip + [0.18 - 0.36 * i, 0.5, 0]
        p[11 + i], p[13 + i], p[15 + i] = shoulder, shoulder - [0, 0.28, 0], shoulder - [0, 0.55, 0]
        for finger in (17, 19, 21):
            p[finger + i] = p[15 + i] - [0, 0.07, 0]
    p[0:11] = hip + [0, 0.72, 0.08]
    return p


def landing(t, turn=(0, 0), gap_ms=0.0, forward=0.4):
    """Jump toward the camera, land, crouch, jump straight up"""
    def fly(u, air):
        return 4.905 * u * (air - u) if 0 < u < air else 0.0

    u, gap = t - TAKEOFF, gap_ms / 1000
    z = forward * np.clip(u / AIR, 0, 1)
    left, right = fly(u, AIR), fly(u * AIR / (AIR + gap), AIR)
    bend = hump((u - AIR) / CROUCH)
    again = fly(u - AIR - CROUCH, 0.45)
    return body(0.003 * np.sin(1.3 * t), 0.90 - 0.24 * bend - 0.13 * hump((u + 0.6) / 0.75) + left + again, z,
                (left + again, right + again), turn=[a * min(1, 3 * bend) for a in turn])


def squats(t, turn=(0, 0), depth=0.42):
    """Five squats, sitting back"""
    n, u = divmod(t - 1.0, 3.8)
    bend = hump(u / 3.2) if 0 <= n < 5 else 0.0
    return body(0.003 * np.sin(1.3 * t), 0.90 - depth * bend, foot_x=(0.18, -0.18), sit_back=0.22 * bend,
                turn=[a * min(1, 3 * bend) for a in turn])


def balance(t, sway=0.0, **_):
    move = sway * (np.sin(2.1 * t) + 0.7 * np.sin(3.7 * t + 2))
    return body(0.09 + move, 0.89, foot_x=(0.10, -0.13), feet=(0.0, 0.18))


def film(move, seconds, fps=30, noise=0.0, seed=0, away=3.2, **how):
    """(track, clean points) of a movement through a 1280x720 webcam about hip high"""
    t = np.arange(int(seconds * fps)) / fps
    world = np.array([move(x, **how) for x in t])
    clean = np.stack([640 + 942 * world[..., 0] / (away - world[..., 2]),
                      374 - 942 * (world[..., 1] - 0.95) / (away - world[..., 2])], axis=-1)
    xy = clean + np.random.default_rng(seed).normal(0, noise, clean.shape)
    return Track(t, xy, np.ones(xy.shape[:2]), 1280, 720), clean


def screen(slug, move, seconds, **options):
    fps, noise, seed = options.get("fps", 30), options.get("noise", 0.0), options.get("seed", 0)
    still, _ = film(lambda t, **_: body(0.003 * np.sin(t)), 4, fps, noise, seed + 500)
    track, clean = film(move, seconds, **options)
    return by_slug()[slug].score(track, make_baseline(still)), clean


def truth(points, side):
    """Inward knee angle of one clean frame, from cross products"""
    i, inward = (0, -1) if side == "L" else (1, 1)
    thigh, shank = points[25 + i] - points[23 + i], points[27 + i] - points[25 + i]
    # turning from thigh to shank: one way is knee-in on the left leg, and the reverse on the right
    turn = np.degrees(np.arctan2(thigh[0] * shank[1] - thigh[1] * shank[0], thigh @ shank))
    return inward * turn
