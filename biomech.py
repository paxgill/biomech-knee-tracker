"""
biomech.py — Front-facing knee injury-risk screener (Prompt 1: detection pipeline).

Stack: mediapipe TASKS API only (mp.Image, mp.ImageFormat, mp.tasks,
PoseLandmarker in RunningMode.IMAGE), OpenCV, NumPy.

Phases:
  0  Instruction screen   (wait for SPACE)
  1  Calibration          (5 s, sample baselines)
  2  Prepare              (3 s countdown)
  3  Landing detection    (auto-detect initial contact, capture 41-frame window)

This prompt only confirms the detection pipeline works. Nothing is saved to disk
and matplotlib is not used yet. Results/CSV/report come in Prompt 2.

NOTE: never import mediapipe.solutions / mediapipe.framework / mp.solutions —
they do not exist in this install and crash on import.
"""

import os
import csv
import math
import time
import datetime

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")            # headless backend — must precede pyplot import
import matplotlib.pyplot as plt
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "pose_landmarker.task")

# Landmark indices
L_SH, R_SH = 11, 12
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANK, R_ANK = 27, 28

# Skeleton connections
LEG_CONNS = [(L_HIP, L_KNEE), (L_KNEE, L_ANK), (R_HIP, R_KNEE), (R_KNEE, R_ANK)]
OTHER_CONNS = [
    (L_SH, R_SH), (L_SH, L_HIP), (R_SH, R_HIP), (L_HIP, R_HIP),
    (11, 13), (13, 15), (12, 14), (14, 16),         # arms
    (27, 29), (29, 31), (27, 31),                   # left foot
    (28, 30), (30, 32), (28, 32),                   # right foot
]
JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]

# Colors (BGR)
GREEN = (80, 220, 80)
RED = (60, 60, 235)
AMBER = (40, 180, 250)
GRAY = (170, 170, 170)
WHITE = (255, 255, 255)
YELLOW = (40, 220, 250)
CYAN = (235, 210, 80)
DARK = (25, 25, 25)

FONT = cv2.FONT_HERSHEY_SIMPLEX
WIN = "Biomech Knee Screener"

# Landing detection tuning
SMOOTH_N = 3            # frames of moving average on hip-y
RISE_THRESHOLD = 25     # px the hip must rise above start to confirm a real jump
DESCENT_THRESHOLD = 20  # px the hip must fall below apex to confirm a descent
WINDOW_AFTER = 40       # frames after IC
WINDOW_LEN = WINDOW_AFTER + 1   # IC .. IC+40 inclusive


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def xy(lm, i, w, h):
    """Pixel coordinates of landmark i as a float numpy array."""
    return np.array([lm[i].x * w, lm[i].y * h], dtype=np.float64)


def angle_at(b, a, c):
    """Angle (deg) at vertex b formed by points a and c, via dot-product arccos."""
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def fppa(lm, hip_i, knee_i, ankle_i, w, h):
    """Frontal-plane projection angle at the knee (hip->knee->ankle)."""
    return angle_at(xy(lm, knee_i, w, h), xy(lm, hip_i, w, h), xy(lm, ankle_i, w, h))


def trunk_lean(lm, w, h):
    """Angle (deg) of shoulder-midpoint -> hip-midpoint vector off vertical."""
    sh = (xy(lm, L_SH, w, h) + xy(lm, R_SH, w, h)) / 2.0
    hp = (xy(lm, L_HIP, w, h) + xy(lm, R_HIP, w, h)) / 2.0
    v = hp - sh
    n = np.linalg.norm(v) + 1e-6
    return float(np.degrees(np.arccos(np.clip(v[1] / n, -1.0, 1.0))))


def dist(lm, i, j, w, h):
    return float(np.linalg.norm(xy(lm, i, w, h) - xy(lm, j, w, h)))


def frame_metrics(lm, w, h, t0):
    """All per-frame quantities collected during the landing window."""
    hip_mid = (xy(lm, L_HIP, w, h) + xy(lm, R_HIP, w, h)) / 2.0
    ank_mid = (xy(lm, L_ANK, w, h) + xy(lm, R_ANK, w, h)) / 2.0
    return {
        "timestamp_ms": int((time.monotonic() - t0) * 1000),
        "left_FPPA": fppa(lm, L_HIP, L_KNEE, L_ANK, w, h),
        "right_FPPA": fppa(lm, R_HIP, R_KNEE, R_ANK, w, h),
        "trunk_lean": trunk_lean(lm, w, h),
        "hip_y": float(hip_mid[1]),
        "left_knee_x": float(xy(lm, L_KNEE, w, h)[0]),
        "right_knee_x": float(xy(lm, R_KNEE, w, h)[0]),
        "left_ankle_y": float(xy(lm, L_ANK, w, h)[1]),
        "right_ankle_y": float(xy(lm, R_ANK, w, h)[1]),
        "hip_ankle_dist": float(np.linalg.norm(hip_mid - ank_mid)),
    }


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #
def detect_pose(landmarker, frame):
    """Run PoseLandmarker (IMAGE mode) on a BGR frame; return landmark list or None."""
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                      data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    res = landmarker.detect(mp_img)
    return res.pose_landmarks[0] if res.pose_landmarks else None


def draw_skeleton(frame, lm, w, h, leg_color=GREEN):
    """Manual OpenCV skeleton; hip->knee->ankle lines use leg_color."""
    def P(i):
        return (int(lm[i].x * w), int(lm[i].y * h))

    for a, b in OTHER_CONNS:
        cv2.line(frame, P(a), P(b), GRAY, 2)
    for a, b in LEG_CONNS:
        cv2.line(frame, P(a), P(b), leg_color, 3)
    for i in JOINTS:
        cv2.circle(frame, P(i), 4, WHITE, -1)
    cv2.circle(frame, P(L_KNEE), 8, leg_color, 2)
    cv2.circle(frame, P(R_KNEE), 8, leg_color, 2)


def draw_header(frame, phase_name, instruction):
    """Phase name + instruction, top-left, on a dark strip (always visible)."""
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 58), DARK, -1)
    cv2.putText(frame, phase_name, (12, 24), FONT, 0.7, YELLOW, 2)
    cv2.putText(frame, instruction, (12, 48), FONT, 0.52, WHITE, 1)


def draw_live_metrics(frame, lfppa, rfppa, lean):
    """Small live readouts (bottom-left) to confirm the math pipeline."""
    h = frame.shape[0]
    cv2.rectangle(frame, (0, h - 70), (250, h), DARK, -1)
    cv2.putText(frame, f"L FPPA: {lfppa:5.1f} deg", (10, h - 48), FONT, 0.5, CYAN, 1)
    cv2.putText(frame, f"R FPPA: {rfppa:5.1f} deg", (10, h - 28), FONT, 0.5, CYAN, 1)
    cv2.putText(frame, f"Trunk : {lean:5.1f} deg", (10, h - 8), FONT, 0.5, AMBER, 1)


def center_lines(frame, lines, y0=None, scale=0.8, gap=42, color=WHITE,
                 highlight_last=False):
    """Draw a block of centered text lines."""
    h, w = frame.shape[:2]
    if y0 is None:
        y0 = h // 2 - (len(lines) * gap) // 2
    for k, line in enumerate(lines):
        col = color
        sc = scale
        thick = 2
        if highlight_last and k == len(lines) - 1:
            col = YELLOW
            sc = scale + 0.15
            thick = 3
        (tw, _), _ = cv2.getTextSize(line, FONT, sc, thick)
        x = (w - tw) // 2
        cv2.putText(frame, line, (x, y0 + k * gap), FONT, sc, col, thick)


def dim(frame, factor=0.45):
    return (frame.astype(np.float32) * factor).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Small blocking helper: show a timed message while keeping the feed live
# --------------------------------------------------------------------------- #
def show_message(cap, landmarker, seconds, lines, leg_color=GREEN):
    """Display centered lines for `seconds`, keeping the camera live. Q -> 'quit'."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        lm = detect_pose(landmarker, frame)
        if lm is not None:
            draw_skeleton(frame, lm, w, h, leg_color)
        frame = dim(frame, 0.55)
        center_lines(frame, lines, scale=1.0)
        cv2.imshow(WIN, frame)
        if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q')):
            return "quit"
    return "ok"


# --------------------------------------------------------------------------- #
# Phase 0 — Instructions
# --------------------------------------------------------------------------- #
def phase0_instructions(cap, landmarker):
    lines = [
        "KNEE INJURY-RISK SCREENER",
        "",
        "Measures: knee valgus, trunk lean, landing asymmetry, wobble",
        "",
        "Camera setup: stand ~8 feet back, face the camera,",
        "full body in frame, feet AND shoulders visible",
        "",
        "Coming up:  calibration  ->  get ready  ->  jump  ->  results",
        "",
        "Press SPACE to begin    (Q to quit)",
    ]
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        lm = detect_pose(landmarker, frame)
        if lm is not None:
            draw_skeleton(frame, lm, w, h, GREEN)
        frame = dim(frame, 0.4)
        draw_header(frame, "PHASE 0 - SETUP", "Read the instructions, then press SPACE")
        center_lines(frame, lines, scale=0.62, gap=30, highlight_last=True)
        cv2.imshow(WIN, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 32:            # SPACE
            return "start"
        if key in (ord('q'), ord('Q')):
            return "quit"


# --------------------------------------------------------------------------- #
# Phase 1 — Calibration (5 s)
# --------------------------------------------------------------------------- #
def phase1_calibration(cap, landmarker):
    CALIB_SECS = 5.0
    s_shoulder, s_hip, s_lf, s_rf, s_stance, s_hipy = [], [], [], [], [], []

    elapsed = 0.0
    last = time.monotonic()
    last_pose_t = time.monotonic()

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        now = time.monotonic()
        dt = now - last
        last = now

        lm = detect_pose(landmarker, frame)
        if lm is not None:
            last_pose_t = now
            draw_skeleton(frame, lm, w, h, GREEN)
            lf = fppa(lm, L_HIP, L_KNEE, L_ANK, w, h)
            rf = fppa(lm, R_HIP, R_KNEE, R_ANK, w, h)
            s_shoulder.append(dist(lm, L_SH, R_SH, w, h))
            s_hip.append(dist(lm, L_HIP, R_HIP, w, h))
            s_lf.append(lf)
            s_rf.append(rf)
            s_stance.append(dist(lm, L_ANK, R_ANK, w, h))
            s_hipy.append((xy(lm, L_HIP, w, h)[1] + xy(lm, R_HIP, w, h)[1]) / 2.0)
            draw_live_metrics(frame, lf, rf, trunk_lean(lm, w, h))

        paused = (now - last_pose_t) > 2.0
        if not paused:
            elapsed += dt
        remaining = max(0.0, CALIB_SECS - elapsed)

        draw_header(frame, "PHASE 1 - CALIBRATION",
                    "Stand still, feet shoulder-width apart, face the camera")
        big = str(int(math.ceil(remaining)))
        (tw, _), _ = cv2.getTextSize(big, FONT, 4.0, 6)
        cv2.putText(frame, big, ((w - tw) // 2, h // 2 + 40), FONT, 4.0, YELLOW, 6)
        cv2.putText(frame, f"samples: {len(s_lf)}", (12, h - 80), FONT, 0.5, GRAY, 1)

        if paused:
            strip = frame.copy()
            cv2.rectangle(strip, (0, h // 2 + 70), (w, h // 2 + 120), DARK, -1)
            frame = cv2.addWeighted(strip, 0.6, frame, 0.4, 0)
            center_lines(frame, ["Step back - full body not visible"],
                         y0=h // 2 + 105, scale=0.8, color=RED)

        cv2.imshow(WIN, frame)
        if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q')):
            return None
        if elapsed >= CALIB_SECS:
            break

    if not s_lf:
        print("Calibration failed — no pose was detected. Aborting.")
        return None

    baselines = {
        "shoulder_width_bl": float(np.mean(s_shoulder)),
        "hip_width_bl": float(np.mean(s_hip)),
        "left_FPPA_bl": float(np.mean(s_lf)),
        "right_FPPA_bl": float(np.mean(s_rf)),
        "stance_width_bl": float(np.mean(s_stance)),
        "hip_y_bl": float(np.mean(s_hipy)),   # internal: used to gate takeoff
    }
    print("Calibration complete. Baselines:")
    for k, v in baselines.items():
        print(f"    {k:18s} = {v:7.2f}")

    if show_message(cap, landmarker, 1.0, ["Calibration complete"], GREEN) == "quit":
        return None
    return baselines


# --------------------------------------------------------------------------- #
# Phase 2 — Prepare (3 s countdown)
# --------------------------------------------------------------------------- #
def phase2_prepare(cap, landmarker):
    PREP_SECS = 3.0
    start = time.monotonic()
    print("Get ready to jump...")
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        lm = detect_pose(landmarker, frame)
        if lm is not None:
            draw_skeleton(frame, lm, w, h, GREEN)

        remaining = PREP_SECS - (time.monotonic() - start)
        draw_header(frame, "PHASE 2 - GET READY",
                    "Jump forward off both feet, land, then jump straight up")
        center_lines(frame,
                     ["GET READY",
                      "Jump forward, land soft,",
                      "then immediately jump up!"],
                     y0=h // 2 - 80, scale=0.85, gap=46)
        big = str(int(math.ceil(max(0.0, remaining))))
        (tw, _), _ = cv2.getTextSize(big, FONT, 3.5, 6)
        cv2.putText(frame, big, ((w - tw) // 2, h // 2 + 110), FONT, 3.5, YELLOW, 6)

        cv2.imshow(WIN, frame)
        if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q')):
            return False
        if remaining <= 0:
            return True


# --------------------------------------------------------------------------- #
# Phase 3 — Landing detection
# --------------------------------------------------------------------------- #
def phase3_detection(cap, landmarker, baselines):
    """Auto-detect initial contact and collect the 41-frame landing window."""
    t0 = time.monotonic()

    raw_hist = []          # raw hip-y (px)
    prev_smooth = None
    prev_metrics = None
    prev_display = None

    apex_y = None          # smallest pixel-y seen (highest body position)
    took_off = False
    ic_detected = False

    window = []            # list of frame_metrics dicts (IC .. IC+40)
    ic_frame_img = None

    print("Waiting for jump / landing...")

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        lm = detect_pose(landmarker, frame)

        capturing = ic_detected and len(window) < WINDOW_LEN
        leg_color = RED if capturing else GREEN
        if lm is not None:
            draw_skeleton(frame, lm, w, h, leg_color)

        if not ic_detected:
            instr = "Jump NOW - detecting your landing automatically"
        elif capturing:
            instr = f"LANDING! capturing window {len(window)}/{WINDOW_LEN}"
        else:
            instr = "Landing captured"
        draw_header(frame, "PHASE 3 - JUMP & LAND", instr)

        if lm is not None:
            m = frame_metrics(lm, w, h, t0)
            draw_live_metrics(frame, m["left_FPPA"], m["right_FPPA"], m["trunk_lean"])

            # --- smooth hip-y and track motion ---
            raw_hist.append(m["hip_y"])
            smooth = float(np.mean(raw_hist[-SMOOTH_N:]))
            if apex_y is None:
                apex_y = smooth
                phase3_start_y = smooth
            apex_y = min(apex_y, smooth)

            # confirm a genuine jump (hip rose clearly above the start position)
            if not took_off and apex_y <= phase3_start_y - RISE_THRESHOLD:
                took_off = True

            # --- detect initial contact: descent then velocity reversal ---
            if (not ic_detected and took_off
                    and prev_smooth is not None and prev_metrics is not None):
                descent = smooth - apex_y          # how far below apex (px)
                rising = smooth < prev_smooth - 1.0  # hip now moving back up
                if descent >= DESCENT_THRESHOLD and rising:
                    ic_detected = True
                    window = [prev_metrics]          # previous frame = bottom = IC
                    ic_frame_img = (prev_display.copy()
                                    if prev_display is not None else frame.copy())
                    print(f"Initial contact detected at t="
                          f"{prev_metrics['timestamp_ms']} ms")

            # --- collect the landing window ---
            if ic_detected and len(window) < WINDOW_LEN:
                # avoid re-adding the IC frame we just seeded with prev_metrics
                if not (len(window) == 1 and m is prev_metrics):
                    window.append(m)

            prev_smooth = smooth
            prev_metrics = m
            prev_display = frame.copy()
        else:
            if not ic_detected:
                center_lines(frame, ["(step into frame)"], scale=0.7, color=RED)

        cv2.imshow(WIN, frame)
        if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q')):
            return None

        if ic_detected and len(window) >= WINDOW_LEN:
            break

    # --- summarize the captured window (no disk output in Prompt 1) ---
    peak_idx = int(np.argmin([r["hip_ankle_dist"] for r in window]))
    print(f"Landing captured ({len(window)} frames). "
          f"Peak-flexion frame = {peak_idx} of {len(window)} "
          f"(t={window[peak_idx]['timestamp_ms']} ms).")
    return {"window": window, "ic_frame_img": ic_frame_img,
            "peak_idx": peak_idx, "baselines": baselines}


# --------------------------------------------------------------------------- #
# Risk score (excursion deltas, not raw absolute angles — Asaeda et al. 2024)
# --------------------------------------------------------------------------- #
# Component normalization saturation points
SAT_VALGUS = 25.0    # deg of mean FPPA excursion  -> 100
SAT_TRUNK = 20.0     # deg of trunk lean           -> 100
SAT_ASYM = 100.0     # ms of landing asymmetry     -> 100
SAT_WOBBLE = 0.15    # normalized knee-x stdev     -> 100
WEIGHTS = {"valgus": 0.40, "trunk": 0.30, "asymmetry": 0.15, "wobble": 0.15}


def _clamp(x, lo=0.0, hi=100.0):
    return float(max(lo, min(hi, x)))


def risk_color_label(score):
    """BGR color + plain-English label for a 0-100 score."""
    if score < 30:
        return GREEN, "Low risk"
    if score <= 60:
        return AMBER, "Caution"
    return RED, "High risk"


def compute_risk(landing):
    """Turn the landing window into normalized components + weighted total."""
    window = landing["window"]
    peak = landing["peak_idx"]
    bl = landing["baselines"]
    n = len(window)
    ic = window[0]
    pk = window[peak]

    # --- raw excursion metrics ---
    delta_l = ic["left_FPPA"] - pk["left_FPPA"]          # +ve = valgus collapse
    delta_r = ic["right_FPPA"] - pk["right_FPPA"]
    trunk_max = max(abs(f["trunk_lean"]) for f in window)

    # foot-contact timing: frame each ankle reaches its lowest physical point.
    # OpenCV y grows downward, so "minimum y" (lowest position) == max pixel-y.
    ly = [f["left_ankle_y"] for f in window]
    ry = [f["right_ankle_y"] for f in window]
    il, ir = int(np.argmax(ly)), int(np.argmax(ry))
    asym_ms = abs(window[il]["timestamp_ms"] - window[ir]["timestamp_ms"])
    lead = "Left" if window[il]["timestamp_ms"] <= window[ir]["timestamp_ms"] else "Right"

    # wobble: stdev of knee-x over 30 frames post-IC, normalized by stance width
    seg = window[1:31] if n >= 3 else window
    stance = bl.get("stance_width_bl") or 1.0
    wob_l = float(np.std([f["left_knee_x"] for f in seg])) / stance
    wob_r = float(np.std([f["right_knee_x"] for f in seg])) / stance

    # --- normalize each component to 0-100 ---
    valgus_c = _clamp(np.mean([delta_l, delta_r]) / SAT_VALGUS * 100.0)
    trunk_c = _clamp(trunk_max / SAT_TRUNK * 100.0)
    asym_c = _clamp(asym_ms / SAT_ASYM * 100.0)
    wobble_c = _clamp(np.mean([wob_l, wob_r]) / SAT_WOBBLE * 100.0)

    total = _clamp(WEIGHTS["valgus"] * valgus_c + WEIGHTS["trunk"] * trunk_c
                   + WEIGHTS["asymmetry"] * asym_c + WEIGHTS["wobble"] * wobble_c)

    # --- plain-English flags (only components scoring > 40) ---
    flags = []
    if valgus_c > 40:
        for name, d in (("Left", delta_l), ("Right", delta_r)):
            if d > 8:
                flags.append(f"{name} knee valgus collapsed {d:.0f} deg on landing")
    if trunk_c > 40:
        flags.append(f"Trunk leaned {trunk_max:.0f} deg from vertical")
    if asym_c > 40:
        flags.append(f"{lead} foot landed {asym_ms:.0f} ms before the other")
    if wobble_c > 40:
        worse = "Left" if wob_l >= wob_r else "Right"
        flags.append(f"High wobble / instability in {worse} knee")
    if not flags:
        flags.append("No major risk factors - clean, stable landing")

    components = [
        ("Knee valgus", valgus_c, WEIGHTS["valgus"]),
        ("Trunk lean", trunk_c, WEIGHTS["trunk"]),
        ("Asymmetry", asym_c, WEIGHTS["asymmetry"]),
        ("Wobble", wobble_c, WEIGHTS["wobble"]),
    ]
    return {
        "delta_FPPA_left": delta_l, "delta_FPPA_right": delta_r,
        "trunk_max": trunk_max, "asym_ms": asym_ms, "lead": lead,
        "wobble_left": wob_l, "wobble_right": wob_r,
        "valgus_c": valgus_c, "trunk_c": trunk_c,
        "asym_c": asym_c, "wobble_c": wobble_c,
        "total": total, "components": components, "flags": flags,
    }


# --------------------------------------------------------------------------- #
# Phase 4 — Results screen
# --------------------------------------------------------------------------- #
def draw_results_overlay(base_img, risk):
    """Compose the results overlay on the frozen IC frame."""
    img = dim(base_img, 0.5)
    h, w = img.shape[:2]
    color, label = risk_color_label(risk["total"])

    cv2.putText(img, "PHASE 4 - RESULTS", (12, 20), FONT, 0.5, YELLOW, 1)

    # ---- top-center risk badge ----
    bw, bh = 320, 84
    bx, by = (w - bw) // 2, 10
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), color, -1)
    cv2.rectangle(img, (bx, by), (bx + bw, by + bh), WHITE, 2)
    cv2.putText(img, f"{risk['total']:.0f}", (bx + 16, by + 64), FONT, 2.0, WHITE, 4)
    cv2.putText(img, "RISK SCORE", (bx + 130, by + 32), FONT, 0.55, WHITE, 1)
    cv2.putText(img, label, (bx + 130, by + 64), FONT, 0.9, WHITE, 2)

    # ---- per-factor bars ----
    top = by + bh + 28
    name_x, bar_x = 18, 150
    bar_w = w - bar_x - 185
    bar_h, gap = 20, 40
    cv2.putText(img, "Risk factors (normalized 0-100, weighted):",
                (name_x, top - 10), FONT, 0.5, WHITE, 1)
    for i, (nm, val, wt) in enumerate(risk["components"]):
        y = top + i * gap
        bcol, _ = risk_color_label(val)
        cv2.putText(img, nm, (name_x, y + bar_h - 4), FONT, 0.48, WHITE, 1)
        cv2.rectangle(img, (bar_x, y), (bar_x + bar_w, y + bar_h), (55, 55, 55), -1)
        cv2.rectangle(img, (bar_x, y), (bar_x + int(bar_w * val / 100.0), y + bar_h),
                      bcol, -1)
        cv2.rectangle(img, (bar_x, y), (bar_x + bar_w, y + bar_h), (120, 120, 120), 1)
        cv2.putText(img, f"{val:3.0f}  x{int(wt * 100)}% = {val * wt:4.1f}",
                    (bar_x + bar_w + 8, y + bar_h - 4), FONT, 0.45, WHITE, 1)

    # ---- plain-English flags ----
    fy = top + 4 * gap + 6
    cv2.putText(img, "Why:", (name_x, fy), FONT, 0.55, YELLOW, 2)
    for j, fl in enumerate(risk["flags"]):
        ok = "No major" in fl
        cv2.putText(img, f"- {fl}", (name_x + 14, fy + 22 + j * 23),
                    FONT, 0.48, GREEN if ok else (70, 150, 255), 1)

    # ---- bottom bar ----
    cv2.rectangle(img, (0, h - 32), (w, h), DARK, -1)
    msg = "Press R to redo  |  Press Q to save and quit"
    (tw, _), _ = cv2.getTextSize(msg, FONT, 0.6, 2)
    cv2.putText(img, msg, ((w - tw) // 2, h - 10), FONT, 0.6, WHITE, 2)
    return img


def phase4_results(landing, risk):
    """Freeze on the IC frame with results. Returns 'redo' or 'save'."""
    base = landing["ic_frame_img"]
    if base is None:
        base = np.zeros((480, 640, 3), dtype=np.uint8)
    overlay = draw_results_overlay(base, risk)
    while True:
        cv2.imshow(WIN, overlay)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord('r'), ord('R')):
            return "redo"
        if key in (ord('q'), ord('Q')):
            return "save"


# --------------------------------------------------------------------------- #
# Phase 5 — Save (CSV + matplotlib report + terminal summary)
# --------------------------------------------------------------------------- #
CSV_COLS = ["timestamp_ms", "left_FPPA", "right_FPPA", "trunk_lean", "hip_y",
            "left_knee_x", "right_knee_x", "left_ankle_y", "right_ankle_y",
            "delta_FPPA_left", "delta_FPPA_right"]


def save_csv(window, risk, path):
    dl, dr = risk["delta_FPPA_left"], risk["delta_FPPA_right"]
    with open(path, "w", newline="") as f:
        wtr = csv.writer(f)
        wtr.writerow(CSV_COLS)
        for fr in window:
            wtr.writerow([
                fr["timestamp_ms"],
                f"{fr['left_FPPA']:.3f}", f"{fr['right_FPPA']:.3f}",
                f"{fr['trunk_lean']:.3f}", f"{fr['hip_y']:.3f}",
                f"{fr['left_knee_x']:.3f}", f"{fr['right_knee_x']:.3f}",
                f"{fr['left_ankle_y']:.3f}", f"{fr['right_ankle_y']:.3f}",
                f"{dl:.3f}", f"{dr:.3f}",
            ])
    print(f"CSV saved:    {path}")


def save_report(window, peak, risk, path):
    t0 = window[0]["timestamp_ms"]
    t = [f["timestamp_ms"] - t0 for f in window]
    lf = [f["left_FPPA"] for f in window]
    rf = [f["right_FPPA"] for f in window]
    tl = [abs(f["trunk_lean"]) for f in window]
    pk_t = window[peak]["timestamp_ms"] - t0

    plt.style.use("dark_background")
    fig, ax = plt.subplots(3, 1, figsize=(10, 11))
    label = risk_color_label(risk["total"])[1]
    fig.suptitle(f"Landing Report  -  Risk {risk['total']:.0f}/100 ({label})",
                 fontsize=14, fontweight="bold")

    # (a) FPPA with IC marked
    ax[0].plot(t, lf, color="#4fc3f7", marker="o", ms=3, label="Left FPPA")
    ax[0].plot(t, rf, color="#f48fb1", marker="o", ms=3, label="Right FPPA")
    ax[0].axvline(0, color="white", ls="--", lw=1.5, label="Initial contact")
    ax[0].axvline(pk_t, color="#ffd54f", ls=":", lw=1.5, label="Peak flexion")
    ax[0].set_ylabel("FPPA (deg)")
    ax[0].set_title("Knee FPPA over landing window")
    ax[0].legend(loc="best", fontsize=8)
    ax[0].grid(alpha=0.25)

    # (b) trunk lean
    ax[1].plot(t, tl, color="#ffb74d", marker="o", ms=3)
    ax[1].axvline(0, color="white", ls="--", lw=1.5, label="Initial contact")
    ax[1].axhline(SAT_TRUNK, color="#ef5350", ls=":", lw=1,
                  label=f"saturation ({SAT_TRUNK:.0f} deg)")
    ax[1].set_ylabel("Trunk lean (deg)")
    ax[1].set_xlabel("Time since IC (ms)")
    ax[1].set_title("Trunk lateral lean")
    ax[1].legend(loc="best", fontsize=8)
    ax[1].grid(alpha=0.25)

    # (c) component bar chart, color-coded
    names = [c[0] for c in risk["components"]]
    vals = [c[1] for c in risk["components"]]
    cols = ["#46c84b" if v < 30 else ("#f4a020" if v <= 60 else "#ef4444")
            for v in vals]
    yp = np.arange(len(names))
    ax[2].barh(yp, vals, color=cols)
    ax[2].set_yticks(yp)
    ax[2].set_yticklabels(names)
    ax[2].set_xlim(0, 100)
    ax[2].invert_yaxis()
    ax[2].set_xlabel("Normalized component (0-100)")
    ax[2].set_title("Risk component breakdown")
    for yi, (nm, val, wt) in zip(yp, risk["components"]):
        ax[2].text(min(val + 2, 90), yi, f"{val:.0f}  (w{int(wt * 100)}%)",
                   va="center", fontsize=8)
    ax[2].grid(alpha=0.25, axis="x")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Report saved: {path}")


def print_summary(risk):
    dom = max(((nm, val * wt) for nm, val, wt in risk["components"]),
              key=lambda c: c[1])[0]
    print()
    print("=" * 54)
    print("  LANDING SUMMARY")
    print("=" * 54)
    print(f"  Total risk score:   {risk['total']:.0f}/100  "
          f"({risk_color_label(risk['total'])[1]})")
    print(f"  Dominant factor:    {dom}")
    print(f"  Peak valgus L/R:    {risk['delta_FPPA_left']:.1f} / "
          f"{risk['delta_FPPA_right']:.1f} deg excursion")
    print(f"  Trunk lean max:     {risk['trunk_max']:.1f} deg")
    print(f"  Landing asymmetry:  {risk['asym_ms']:.0f} ms "
          f"({risk['lead']} foot first)")
    print(f"  Wobble SD L/R:      {risk['wobble_left']:.3f} / "
          f"{risk['wobble_right']:.3f} (normalized)")
    print("=" * 54)


def save_session(landing, risk):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(SCRIPT_DIR, f"session_{stamp}.csv")
    png_path = os.path.join(SCRIPT_DIR, f"session_{stamp}_report.png")
    save_csv(landing["window"], risk, csv_path)
    save_report(landing["window"], landing["peak_idx"], risk, png_path)
    print_summary(risk)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: model not found at {MODEL_PATH}")
        return

    options = PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    print("Biomech screener started. Q quits at any time.")

    try:
        with PoseLandmarker.create_from_options(options) as landmarker:
            if phase0_instructions(cap, landmarker) != "start":
                return

            baselines = phase1_calibration(cap, landmarker)
            if baselines is None:
                return

            # Prepare -> detect -> results, with R to redo and Q to save.
            while True:
                if not phase2_prepare(cap, landmarker):
                    return                       # Q during prep: quit, no save

                landing = phase3_detection(cap, landmarker, baselines)
                if landing is None:
                    return                       # Q during detect: quit, no save

                risk = compute_risk(landing)
                action = phase4_results(landing, risk)
                if action == "redo":
                    print("Redo requested - returning to prepare phase.")
                    continue

                save_session(landing, risk)      # action == "save"
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
