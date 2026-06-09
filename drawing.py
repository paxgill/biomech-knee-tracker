"""All OpenCV rendering: palette, manual skeleton, headers, and text.

No MediaPipe drawing utilities are used anywhere — the skeleton is drawn by hand
with cv2 lines and circles.
"""

import time

import cv2
import numpy as np

from pose import (detect_pose, L_SH, R_SH, L_HIP, R_HIP,
                  L_KNEE, R_KNEE, L_ANK, R_ANK)

WINDOW_NAME = "Biomech Knee Screener"
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Palette (BGR). GREEN/AMBER/RED double as the risk-band colors in scoring.
GREEN = (80, 220, 80)
RED = (60, 60, 235)
AMBER = (40, 180, 250)
GRAY = (170, 170, 170)
WHITE = (255, 255, 255)
YELLOW = (40, 220, 250)
CYAN = (235, 210, 80)
DARK = (25, 25, 25)

# Skeleton: leg lines are highlighted; everything else is drawn plain.
LEG_CONNECTIONS = [(L_HIP, L_KNEE), (L_KNEE, L_ANK), (R_HIP, R_KNEE), (R_KNEE, R_ANK)]
BODY_CONNECTIONS = [
    (L_SH, R_SH), (L_SH, L_HIP), (R_SH, R_HIP), (L_HIP, R_HIP),
    (11, 13), (13, 15), (12, 14), (14, 16),         # arms
    (27, 29), (29, 31), (27, 31),                   # left foot
    (28, 30), (30, 32), (28, 32),                   # right foot
]
JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]


def draw_skeleton(frame, landmarks, w, h, leg_color=GREEN):
    """Draw the manual skeleton; hip-knee-ankle lines use `leg_color`."""
    def pixel(index):
        return (int(landmarks[index].x * w), int(landmarks[index].y * h))

    for a, b in BODY_CONNECTIONS:
        cv2.line(frame, pixel(a), pixel(b), GRAY, 2)
    for a, b in LEG_CONNECTIONS:
        cv2.line(frame, pixel(a), pixel(b), leg_color, 3)
    for index in JOINTS:
        cv2.circle(frame, pixel(index), 4, WHITE, -1)
    cv2.circle(frame, pixel(L_KNEE), 8, leg_color, 2)
    cv2.circle(frame, pixel(R_KNEE), 8, leg_color, 2)


def draw_header(frame, title, instruction):
    """Title + instruction on a dark strip across the top (always visible)."""
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 58), DARK, -1)
    cv2.putText(frame, title, (12, 24), FONT, 0.7, YELLOW, 2)
    cv2.putText(frame, instruction, (12, 48), FONT, 0.52, WHITE, 1)


def draw_live_metrics(frame, left_fppa, right_fppa, lean):
    """Small live FPPA / trunk readouts in the bottom-left corner."""
    h = frame.shape[0]
    cv2.rectangle(frame, (0, h - 70), (250, h), DARK, -1)
    cv2.putText(frame, f"L FPPA: {left_fppa:5.1f} deg", (10, h - 48), FONT, 0.5, CYAN, 1)
    cv2.putText(frame, f"R FPPA: {right_fppa:5.1f} deg", (10, h - 28), FONT, 0.5, CYAN, 1)
    cv2.putText(frame, f"Trunk : {lean:5.1f} deg", (10, h - 8), FONT, 0.5, AMBER, 1)


def center_lines(frame, lines, y0=None, scale=0.8, gap=42, color=WHITE,
                 highlight_last=False):
    """Draw a block of horizontally centered text lines."""
    h, w = frame.shape[:2]
    if y0 is None:
        y0 = h // 2 - (len(lines) * gap) // 2
    for k, line in enumerate(lines):
        line_color, line_scale, thick = color, scale, 2
        if highlight_last and k == len(lines) - 1:
            line_color, line_scale, thick = YELLOW, scale + 0.15, 3
        (text_w, _), _ = cv2.getTextSize(line, FONT, line_scale, thick)
        cv2.putText(frame, line, ((w - text_w) // 2, y0 + k * gap),
                    FONT, line_scale, line_color, thick)


def dim(frame, factor=0.45):
    """Darken a frame so overlaid text stays readable."""
    return (frame.astype(np.float32) * factor).astype(np.uint8)


def show_message(cap, landmarker, seconds, lines, leg_color=GREEN):
    """Show centered text over the live feed for a few seconds. Q -> 'quit'."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        landmarks = detect_pose(landmarker, frame)
        if landmarks is not None:
            draw_skeleton(frame, landmarks, w, h, leg_color)
        frame = dim(frame, 0.55)
        center_lines(frame, lines, scale=1.0)
        cv2.imshow(WINDOW_NAME, frame)
        if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q')):
            return "quit"
    return "ok"
