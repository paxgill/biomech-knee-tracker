"""The small moving figure that shows each test. Same simulated body as the demo, drawn as a mannequin."""

import cv2
import numpy as np

from .geometry import (L_ANK, L_ELB, L_HIP, L_KNEE, L_SH, L_TOE, L_WRIST, NOSE, R_ANK, R_ELB, R_HIP,
                       R_KNEE, R_SH, R_TOE, R_WRIST)
from .synth import Figure, Person

# knees go out over the feet, the way the steps ask for
MODEL = Person(knee_in_l=-46, knee_in_r=-46, squat_depth=0.40, sway_cm=0.3)
HOPPER = Person(knee_in_l=-12, knee_in_r=-12, hop_l_cm=18, hop_r_cm=18, sway_cm=0.3)

# per test: (phase, from, to, speed, caption), played one after the other and over again
LOOPS = {"landing": [("jump", 0.7, 3.7, 0.7, "")],
         "deep_squat": [("squats", 0.9, 4.7, 1.0, "")],
         "single_leg_squat": [("squats", 0.9, 4.1, 1.0, "")],
         "tuck_jump": [("jumps", 0.0, 1.8, 0.7, "")],
         "balance_hop": [("balance", 0.0, 2.5, 1.0, "First hold"), ("hops", 1.1, 5.4, 0.8, "Then hop")],
         "overhead_reach": [("overhead", 0, 1.8, 1.0, "Up"), ("left", 0, 1.8, 1.0, "Left"),
                            ("right", 0, 1.8, 1.0, "Right")]}
BLEND_S = 0.35


def moment(slug, t, width, height):
    """(landmarks, caption) of the looping example at time t"""
    kind = slug[:-2] if slug[-2:] in ("_l", "_r") else slug
    loop = LOOPS.get(kind)
    figure = Figure(HOPPER if kind != slug else MODEL, width, height)
    if not loop:
        return figure.stand(t), ""
    lengths = [(b - a) / speed for _, a, b, speed, _ in loop]
    t = t % sum(lengths)
    i = 0
    while t >= lengths[i] and i < len(loop) - 1:
        t, i = t - lengths[i], i + 1
    phase, start, _, speed, caption = loop[i]
    points = figure.at(slug, phase, start + t * speed)
    if kind == "overhead_reach" and t < BLEND_S:
        share = t / BLEND_S
        points = share * points + (1 - share) * figure.at(slug, loop[i - 1][0], 0)
    if kind == "tuck_jump":     # room above for the jump
        points = (points - [width / 2, 0.88 * height]) * 0.82 + [width / 2, 0.88 * height]
    if kind == "landing":       # coming toward you makes it bigger
        near = 1 + 0.16 * np.clip((start + t * speed - 1.5) / 0.4, 0, 1)
        points = (points - [width / 2, 0.88 * height]) * near + [width / 2, (0.83 + 0.45 * (near - 1)) * height]
    return points, caption


def draw(canvas, slug, t, x, y, width, height, colors):
    """Draws the example into a box, mirrored like the camera picture. Returns its caption.

    colors has "body", "back", "left", "right" and "floor" as BGR.
    """
    points, caption = moment(slug, t, width, height)
    p = np.round(points).astype(int)
    p[:, 0] = width - p[:, 0]
    box = canvas[y:y + height, x:x + width]
    unit = height / 100
    floor = int(0.93 * height)
    cv2.line(box, (0, floor), (width, floor), colors["floor"], max(2, int(unit)), cv2.LINE_AA)

    def limb(joints, color, thick):
        for grow, shade in ((int(1.6 * unit), colors["back"]), (0, color)):
            for a, b in zip(joints, joints[1:]):
                cv2.line(box, tuple(p[a]), tuple(p[b]), shade, int(thick * unit) + grow, cv2.LINE_AA)

    limb((L_HIP, L_KNEE, L_ANK, L_TOE), colors["left"], 5)
    limb((R_HIP, R_KNEE, R_ANK, R_TOE), colors["right"], 5)
    trunk = np.array([p[L_SH], p[R_SH], p[R_HIP], p[L_HIP]])
    cv2.fillPoly(box, [trunk], colors["body"], cv2.LINE_AA)
    cv2.polylines(box, [trunk], True, colors["body"], int(5 * unit), cv2.LINE_AA)
    limb((L_SH, L_ELB, L_WRIST), colors["body"], 3.4)
    limb((R_SH, R_ELB, R_WRIST), colors["body"], 3.4)
    cv2.line(box, tuple((p[L_SH] + p[R_SH]) // 2), tuple(p[NOSE]), colors["body"], int(4 * unit), cv2.LINE_AA)
    cv2.circle(box, tuple(p[NOSE]), int(5.6 * unit), colors["body"], -1, cv2.LINE_AA)
    return caption
