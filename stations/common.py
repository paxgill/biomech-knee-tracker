"""Shared capture loop and signal helpers used by the movement stations.

Stations record a flat list of per-frame measurements during capture, then do
all analysis afterwards in score(). Keeping capture "dumb" makes the scoring
logic pure and unit-testable without a camera.
"""

import math
import time

import cv2
import numpy as np

from pose import (detect_pose, xy, fppa, trunk_lean,
                  L_SH, R_SH, L_WRIST, R_WRIST, L_HIP, R_HIP,
                  L_KNEE, R_KNEE, L_ANK, R_ANK)
from drawing import (WINDOW_NAME, FONT, GREEN, YELLOW,
                     draw_skeleton, draw_header, draw_live_metrics, center_lines)

LEG_VISIBILITY_JOINTS = [L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK]


def read_frame(cap):
    """Grab one mirrored BGR frame, or None if the grab failed."""
    ok, frame = cap.read()
    if not ok:
        return None
    return cv2.flip(frame, 1)


def _min_leg_visibility(landmarks):
    values = [getattr(landmarks[i], "visibility", 1.0) for i in LEG_VISIBILITY_JOINTS]
    return float(min(values)) if values else 1.0


def measure_landmarks(landmarks, w, h, elapsed):
    """One frame of measurements that every station can draw from."""
    left_hip, right_hip = xy(landmarks, L_HIP, w, h), xy(landmarks, R_HIP, w, h)
    hip_mid = (left_hip + right_hip) / 2.0
    shoulders_mid = (xy(landmarks, L_SH, w, h) + xy(landmarks, R_SH, w, h)) / 2.0
    return {
        "t": elapsed,
        "timestamp_ms": int(elapsed * 1000),
        "hip_x": float(hip_mid[0]), "hip_y": float(hip_mid[1]),
        "left_hip_y": float(left_hip[1]), "right_hip_y": float(right_hip[1]),
        "left_hip_x": float(left_hip[0]), "right_hip_x": float(right_hip[0]),
        "left_knee_x": float(xy(landmarks, L_KNEE, w, h)[0]),
        "right_knee_x": float(xy(landmarks, R_KNEE, w, h)[0]),
        "left_ankle_x": float(xy(landmarks, L_ANK, w, h)[0]),
        "right_ankle_x": float(xy(landmarks, R_ANK, w, h)[0]),
        "left_ankle_y": float(xy(landmarks, L_ANK, w, h)[1]),
        "right_ankle_y": float(xy(landmarks, R_ANK, w, h)[1]),
        "left_wrist_x": float(xy(landmarks, L_WRIST, w, h)[0]),
        "left_wrist_y": float(xy(landmarks, L_WRIST, w, h)[1]),
        "right_wrist_x": float(xy(landmarks, R_WRIST, w, h)[0]),
        "right_wrist_y": float(xy(landmarks, R_WRIST, w, h)[1]),
        "left_sh_x": float(xy(landmarks, L_SH, w, h)[0]),
        "left_sh_y": float(xy(landmarks, L_SH, w, h)[1]),
        "right_sh_x": float(xy(landmarks, R_SH, w, h)[0]),
        "right_sh_y": float(xy(landmarks, R_SH, w, h)[1]),
        "shoulder_mid_x": float(shoulders_mid[0]),
        "left_FPPA": fppa(landmarks, L_HIP, L_KNEE, L_ANK, w, h),
        "right_FPPA": fppa(landmarks, R_HIP, R_KNEE, R_ANK, w, h),
        "trunk_lean": trunk_lean(landmarks, w, h),
        "trunk_dir": float(np.sign(hip_mid[0] - shoulders_mid[0])),  # +1: hips right of torso
        "visibility": _min_leg_visibility(landmarks),
    }


def draw_seconds_left(frame, remaining):
    h, w = frame.shape[:2]
    text = str(int(math.ceil(max(0.0, remaining))))
    (text_w, _), _ = cv2.getTextSize(text, FONT, 3.0, 6)
    cv2.putText(frame, text, ((w - text_w) // 2, h // 2 + 40), FONT, 3.0, YELLOW, 6)


def run_capture(cap, landmarker, title, *, measure, should_stop,
                instruction=None, overlay=None, leg_color=GREEN, show_live=True):
    """Generic capture loop.

    measure(landmarks, w, h, elapsed) -> per-frame dict, appended to records.
    should_stop(elapsed, records) -> True to finish.
    instruction(elapsed, records) -> header text (optional).
    overlay(frame, elapsed, records) -> extra drawing (optional).
    Returns the records list, or None if the user pressed Q.
    """
    start = time.monotonic()
    records = []
    while True:
        frame = read_frame(cap)
        if frame is None:
            continue
        h, w = frame.shape[:2]
        landmarks = detect_pose(landmarker, frame)
        elapsed = time.monotonic() - start

        if landmarks is not None:
            draw_skeleton(frame, landmarks, w, h, leg_color)
        header = instruction(elapsed, records) if instruction else ""
        draw_header(frame, title, header)

        if landmarks is not None:
            record = measure(landmarks, w, h, elapsed)
            records.append(record)
            if show_live:
                draw_live_metrics(frame, record.get("left_FPPA", 0.0),
                                  record.get("right_FPPA", 0.0), record.get("trunk_lean", 0.0))
        elif not records:
            center_lines(frame, ["(step into frame)"], scale=0.7)

        if overlay is not None:
            overlay(frame, elapsed, records)

        cv2.imshow(WINDOW_NAME, frame)
        if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q')):
            return None
        if should_stop(elapsed, records):
            return records


# --------------------------------------------------------------------------- #
# Signal helpers (pure; operate on the recorded series)
# --------------------------------------------------------------------------- #
def smooth_series(values, n):
    """Trailing moving average of width n."""
    if n <= 1 or len(values) < 2:
        return list(values)
    out = []
    for i in range(len(values)):
        window = values[max(0, i - n + 1):i + 1]
        out.append(float(np.mean(window)))
    return out


def baseline_value(values, count=8):
    """Representative 'standing' value: median of the first `count` samples."""
    head = values[:count] if len(values) >= count else values
    return float(np.median(head)) if head else 0.0


def find_squat_reps(series, start_y, min_depth_px, return_band_px=None):
    """Down-then-up excursions in pixel hip-y (down = larger y).

    Returns a list of (start_index, bottom_index, end_index).
    """
    if return_band_px is None:
        return_band_px = min_depth_px * 0.4
    reps = []
    i, n = 0, len(series)
    while i < n:
        if series[i] > start_y + min_depth_px * 0.5:
            bottom, j = i, i
            while j < n and series[j] > start_y + return_band_px:
                if series[j] > series[bottom]:
                    bottom = j
                j += 1
            if series[bottom] - start_y >= min_depth_px:
                reps.append((i, bottom, min(j, n - 1)))
            i = j + 1
        else:
            i += 1
    return reps


def find_jump_cycles(series, start_y, min_rise_px, return_band_px=None):
    """Up-then-down excursions in pixel hip-y (up = smaller y).

    Returns a list of (start_index, apex_index, landing_index).
    """
    if return_band_px is None:
        return_band_px = min_rise_px * 0.4
    cycles = []
    i, n = 0, len(series)
    while i < n:
        if series[i] < start_y - min_rise_px * 0.5:
            apex, j = i, i
            while j < n and series[j] < start_y - return_band_px:
                if series[j] < series[apex]:
                    apex = j
                j += 1
            if start_y - series[apex] >= min_rise_px:
                cycles.append((i, apex, min(j, n - 1)))
            i = j + 1
        else:
            i += 1
    return cycles


def sway_path_length(points):
    """Total frame-to-frame travel of a sequence of (x, y) points, in pixels."""
    if len(points) < 2:
        return 0.0
    pts = np.asarray(points, dtype=np.float64)
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def sway_ellipse_area(points):
    """Area (px^2) of the 95% confidence ellipse of the point cloud."""
    if len(points) < 3:
        return 0.0
    pts = np.asarray(points, dtype=np.float64)
    cov = np.cov(pts[:, 0], pts[:, 1])
    det = np.linalg.det(cov)
    if det <= 0:
        return 0.0
    # chi-square value for 2 dof at 95% is 5.991
    return float(math.pi * 5.991 * math.sqrt(det))
