"""Jump-landing station: prepare countdown, automatic landing capture, scoring.

Behavior is ported unchanged from the original phases 2-4 of biomech.py.
"""

import math
import time

import cv2
import numpy as np

from stations.base import Station
from pose import detect_pose, frame_metrics
from drawing import (WINDOW_NAME, FONT, GREEN, RED, YELLOW,
                     draw_skeleton, draw_header, draw_live_metrics, center_lines)
from scoring import compute_risk, saturate, SAT_VALGUS

# Hip-y motion thresholds, in pixels, that gate landing detection.
SMOOTH_FRAMES = 3          # moving-average window on hip-y
RISE_THRESHOLD = 25        # hip must rise this far above start to count as a jump
DESCENT_THRESHOLD = 20     # hip must fall this far below apex to count as a descent

FRAMES_AFTER_CONTACT = 40
WINDOW_LEN = FRAMES_AFTER_CONTACT + 1   # initial contact .. IC + 40
PREP_SECONDS = 3.0


class LandingDetector:
    """Tracks hip-y to find initial contact, then collects the landing window."""

    def __init__(self):
        self.hip_y_history = []
        self.apex_y = None
        self.start_y = None
        self.took_off = False
        self.contact_found = False
        self.window = []
        self.contact_frame = None
        self._prev_smooth = None
        self._prev_metrics = None
        self._prev_frame = None

    @property
    def capturing(self):
        return self.contact_found and len(self.window) < WINDOW_LEN

    @property
    def done(self):
        return self.contact_found and len(self.window) >= WINDOW_LEN

    def update(self, metrics, frame):
        smooth = self._smooth_hip_y(metrics["hip_y"])
        self._track_apex_and_takeoff(smooth)

        if not self.contact_found:
            self._maybe_mark_contact(smooth, frame)
        if self.contact_found and len(self.window) < WINDOW_LEN:
            already_seeded = len(self.window) == 1 and metrics is self._prev_metrics
            if not already_seeded:
                self.window.append(metrics)

        self._prev_smooth = smooth
        self._prev_metrics = metrics
        self._prev_frame = frame.copy()

    def _smooth_hip_y(self, hip_y):
        self.hip_y_history.append(hip_y)
        return float(np.mean(self.hip_y_history[-SMOOTH_FRAMES:]))

    def _track_apex_and_takeoff(self, smooth):
        if self.apex_y is None:
            self.apex_y = smooth
            self.start_y = smooth
        self.apex_y = min(self.apex_y, smooth)
        if not self.took_off and self.apex_y <= self.start_y - RISE_THRESHOLD:
            self.took_off = True

    def _maybe_mark_contact(self, smooth, frame):
        if not self.took_off or self._prev_smooth is None or self._prev_metrics is None:
            return
        descended = smooth - self.apex_y >= DESCENT_THRESHOLD
        rising = smooth < self._prev_smooth - 1.0
        if descended and rising:
            self.contact_found = True
            self.window = [self._prev_metrics]      # previous frame was the bottom
            self.contact_frame = (self._prev_frame.copy()
                                  if self._prev_frame is not None else frame.copy())
            print(f"Initial contact detected at t={self._prev_metrics['timestamp_ms']} ms")


def run_prepare_countdown(cap, landmarker):
    """Phase 2: a short countdown before the jump. Returns False on quit."""
    start = time.monotonic()
    print("Get ready to jump...")
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        landmarks = detect_pose(landmarker, frame)
        if landmarks is not None:
            draw_skeleton(frame, landmarks, w, h, GREEN)

        remaining = PREP_SECONDS - (time.monotonic() - start)
        draw_header(frame, "PHASE 2 - GET READY",
                    "Jump forward off both feet, land, then jump straight up")
        center_lines(frame, ["GET READY", "Jump forward, land soft,",
                             "then immediately jump up!"],
                     y0=h // 2 - 80, scale=0.85, gap=46)
        countdown = str(int(math.ceil(max(0.0, remaining))))
        (text_w, _), _ = cv2.getTextSize(countdown, FONT, 3.5, 6)
        cv2.putText(frame, countdown, ((w - text_w) // 2, h // 2 + 110),
                    FONT, 3.5, YELLOW, 6)

        cv2.imshow(WINDOW_NAME, frame)
        if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q')):
            return False
        if remaining <= 0:
            return True


def landing_instruction(detector):
    if not detector.contact_found:
        return "Jump NOW - detecting your landing automatically"
    if detector.capturing:
        return f"LANDING! capturing window {len(detector.window)}/{WINDOW_LEN}"
    return "Landing captured"


def capture_landing(cap, landmarker, baselines):
    """Phase 3: detect initial contact and collect the landing window."""
    start_time = time.monotonic()
    detector = LandingDetector()
    print("Waiting for jump / landing...")

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        landmarks = detect_pose(landmarker, frame)

        leg_color = RED if detector.capturing else GREEN
        if landmarks is not None:
            draw_skeleton(frame, landmarks, w, h, leg_color)
        draw_header(frame, "PHASE 3 - JUMP & LAND", landing_instruction(detector))

        if landmarks is not None:
            metrics = frame_metrics(landmarks, w, h, start_time)
            draw_live_metrics(frame, metrics["left_FPPA"], metrics["right_FPPA"],
                              metrics["trunk_lean"])
            detector.update(metrics, frame)
        elif not detector.contact_found:
            center_lines(frame, ["(step into frame)"], scale=0.7, color=RED)

        cv2.imshow(WINDOW_NAME, frame)
        if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q')):
            return None
        if detector.done:
            break

    window = detector.window
    peak_idx = int(np.argmin([f["hip_ankle_dist"] for f in window]))
    print(f"Landing captured ({len(window)} frames). Peak-flexion frame = "
          f"{peak_idx} of {len(window)} (t={window[peak_idx]['timestamp_ms']} ms).")
    return {"window": window, "ic_frame_img": detector.contact_frame, "peak_idx": peak_idx}


class Landing(Station):
    """Drop/broad jump with an immediate rebound; scores frontal-plane risk."""

    name = "Jump Landing"
    kind = "landing"
    instructions = [
        "JUMP LANDING",
        "",
        "Jump forward off both feet, land softly,",
        "then immediately jump straight up.",
        "",
        "Your landing is detected and scored automatically.",
    ]

    def run(self, cap, landmarker, baselines):
        if not run_prepare_countdown(cap, landmarker):
            return None
        return capture_landing(cap, landmarker, baselines)

    def score(self, raw_data, baselines):
        landing = {"window": raw_data["window"],
                   "peak_idx": raw_data["peak_idx"],
                   "baselines": baselines}
        result = compute_risk(landing)
        result["name"] = self.name
        result["kind"] = self.kind
        result["side"] = None
        result["capture_quality"] = "good" if len(raw_data["window"]) >= WINDOW_LEN else "partial"
        # Feed the cross-station metrics: bilateral valgus, contact timing, trunk.
        left_valgus = saturate(max(0.0, result["delta_FPPA_left"]), SAT_VALGUS)
        right_valgus = saturate(max(0.0, result["delta_FPPA_right"]), SAT_VALGUS)
        result["domain"] = {
            "knee_valgus": result["valgus_c"],
            "timing_asymmetry": result["asym_c"],
            "trunk_control": result["trunk_c"],
        }
        result["extra"] = {"valgus_left": left_valgus, "valgus_right": right_valgus}
        return result
