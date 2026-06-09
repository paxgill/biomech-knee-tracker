"""Session runner: calibrate once, then walk through the station battery."""

import os
import math
import time
import datetime

import cv2
import numpy as np

from pose import (SCRIPT_DIR, build_landmarker_options, PoseLandmarker, detect_pose,
                  fppa, trunk_lean, dist, xy,
                  L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK)
from drawing import (WINDOW_NAME, FONT, GREEN, GRAY, RED, YELLOW, DARK,
                     draw_skeleton, draw_header, draw_live_metrics,
                     center_lines, dim, show_message)
from scoring import risk_color_label, compute_10_metrics
from report import (save_csv, save_report, save_records_csv,
                    save_combined_profile, save_master_csv, print_profile_summary)

CALIBRATION_SECONDS = 5.0
POSE_LOST_PAUSE = 2.0       # seconds without a pose before calibration pauses
RESULT_CARD_SECONDS = 5.0


def phase0_instructions(cap, landmarker, stations):
    """Overview screen listing the station battery. Returns 'start' or 'quit'."""
    station_lines = [f"  {i + 1}. {s.name}" for i, s in enumerate(stations)]
    lines = (["KNEE INJURY-RISK SCREENER", "",
              "Measures: knee valgus, trunk lean, landing asymmetry, wobble", "",
              "Camera: stand ~8 feet back, face the camera, full body in frame", "",
              "Stations in this session:"] + station_lines
             + ["", "Next: calibration, then each station in turn", "",
                "Press SPACE to begin    (Q to quit)"])
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        landmarks = detect_pose(landmarker, frame)
        if landmarks is not None:
            draw_skeleton(frame, landmarks, w, h, GREEN)
        frame = dim(frame, 0.4)
        draw_header(frame, "SETUP", "Read the overview, then press SPACE")
        center_lines(frame, lines, scale=0.6, gap=28, highlight_last=True)
        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 32:
            return "start"
        if key in (ord('q'), ord('Q')):
            return "quit"


def _leg_length(landmarks, w, h):
    """Mean hip-to-ankle length (via the knee) over both legs, in pixels."""
    left = dist(landmarks, L_HIP, L_KNEE, w, h) + dist(landmarks, L_KNEE, L_ANK, w, h)
    right = dist(landmarks, R_HIP, R_KNEE, w, h) + dist(landmarks, R_KNEE, R_ANK, w, h)
    return (left + right) / 2.0


def _record_calibration_sample(samples, landmarks, w, h, frame):
    """Append one frame of baseline measurements and draw the live readout."""
    left = fppa(landmarks, L_HIP, L_KNEE, L_ANK, w, h)
    right = fppa(landmarks, R_HIP, R_KNEE, R_ANK, w, h)
    samples["shoulder"].append(dist(landmarks, L_SH, R_SH, w, h))
    samples["hip"].append(dist(landmarks, L_HIP, R_HIP, w, h))
    samples["left_fppa"].append(left)
    samples["right_fppa"].append(right)
    samples["stance"].append(dist(landmarks, L_ANK, R_ANK, w, h))
    samples["hip_y"].append((xy(landmarks, L_HIP, w, h)[1] + xy(landmarks, R_HIP, w, h)[1]) / 2.0)
    samples["leg_length"].append(_leg_length(landmarks, w, h))
    draw_live_metrics(frame, left, right, trunk_lean(landmarks, w, h))


def _draw_calibration_hud(frame, remaining, sample_count, paused):
    h, w = frame.shape[:2]
    draw_header(frame, "PHASE 1 - CALIBRATION",
                "Stand still, feet shoulder-width apart, face the camera")
    countdown = str(int(math.ceil(remaining)))
    (text_w, _), _ = cv2.getTextSize(countdown, FONT, 4.0, 6)
    cv2.putText(frame, countdown, ((w - text_w) // 2, h // 2 + 40), FONT, 4.0, YELLOW, 6)
    cv2.putText(frame, f"samples: {sample_count}", (12, h - 80), FONT, 0.5, GRAY, 1)
    if paused:
        tinted = frame.copy()
        cv2.rectangle(tinted, (0, h // 2 + 70), (w, h // 2 + 120), DARK, -1)
        frame[:] = cv2.addWeighted(tinted, 0.6, frame, 0.4, 0)
        center_lines(frame, ["Step back - full body not visible"],
                     y0=h // 2 + 105, scale=0.8, color=RED)


def _finalize_calibration(cap, landmarker, samples):
    if not samples["left_fppa"]:
        print("Calibration failed - no pose was detected. Aborting.")
        return None
    baselines = {
        "shoulder_width_bl": float(np.mean(samples["shoulder"])),
        "hip_width_bl": float(np.mean(samples["hip"])),
        "left_FPPA_bl": float(np.mean(samples["left_fppa"])),
        "right_FPPA_bl": float(np.mean(samples["right_fppa"])),
        "stance_width_bl": float(np.mean(samples["stance"])),
        "hip_y_bl": float(np.mean(samples["hip_y"])),
        "leg_length_bl": float(np.mean(samples["leg_length"])),
    }
    print("Calibration complete. Baselines:")
    for key, value in baselines.items():
        print(f"    {key:18s} = {value:7.2f}")
    if show_message(cap, landmarker, 1.0, ["Calibration complete"], GREEN) == "quit":
        return None
    return baselines


def phase1_calibration(cap, landmarker):
    """Sample baselines for a few seconds; pause if the body leaves the frame."""
    samples = {key: [] for key in ("shoulder", "hip", "left_fppa",
                                    "right_fppa", "stance", "hip_y", "leg_length")}
    elapsed = 0.0
    last = time.monotonic()
    last_pose_time = time.monotonic()
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        now = time.monotonic()
        elapsed_step = now - last
        last = now

        landmarks = detect_pose(landmarker, frame)
        if landmarks is not None:
            last_pose_time = now
            draw_skeleton(frame, landmarks, w, h, GREEN)
            _record_calibration_sample(samples, landmarks, w, h, frame)

        paused = (now - last_pose_time) > POSE_LOST_PAUSE
        if not paused:
            elapsed += elapsed_step
        _draw_calibration_hud(frame, max(0.0, CALIBRATION_SECONDS - elapsed),
                              len(samples["left_fppa"]), paused)

        cv2.imshow(WINDOW_NAME, frame)
        if (cv2.waitKey(1) & 0xFF) in (ord('q'), ord('Q')):
            return None
        if elapsed >= CALIBRATION_SECONDS:
            break
    return _finalize_calibration(cap, landmarker, samples)


def print_station_score(name, score):
    """Terminal breakdown of one station's result."""
    print()
    print(f"--- {name} result ({score.get('capture_quality', 'good')} capture) ---")
    print(f"  Total risk: {score['total']:.0f}/100 ({risk_color_label(score['total'])[1]})")
    for comp_name, value, weight in score["components"]:
        print(f"    {comp_name:14s} {value:5.1f}   (weight {int(weight * 100)}%)")
    for flag in score["flags"]:
        print(f"    - {flag}")


class Session:
    """Calibrates once, then runs each station and saves the results."""

    def __init__(self, stations, model_path):
        self.stations = stations
        self.model_path = model_path
        self.baselines = None
        self.results = {}       # station name -> score dict
        self.captures = {}      # station name -> raw capture dict

    def run(self, cap):
        options = build_landmarker_options(self.model_path)
        print("Biomech screener started. Q quits at any time.")
        with PoseLandmarker.create_from_options(options) as landmarker:
            if phase0_instructions(cap, landmarker, self.stations) == "quit":
                return
            self.baselines = phase1_calibration(cap, landmarker)
            if self.baselines is None:
                return
            for station in self.stations:
                outcome = self._run_station(cap, landmarker, station)
                if outcome == "quit":
                    return
        self._save_all()

    def _run_station(self, cap, landmarker, station):
        """Instruction screen, capture, score, result card. Returns outcome."""
        choice = self._show_station_instructions(cap, landmarker, station)
        if choice in ("quit", "skip"):
            return choice
        raw = station.run(cap, landmarker, self.baselines)
        if raw is None:
            return "quit"
        score = station.score(raw, self.baselines)
        self.captures[station.name] = raw
        self.results[station.name] = score
        print_station_score(station.name, score)
        self._show_result_card(cap, station.name, score)
        return "done"

    def _show_station_instructions(self, cap, landmarker, station):
        lines = list(station.instructions) + ["", "SPACE start   |   S skip   |   Q quit"]
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            landmarks = detect_pose(landmarker, frame)
            if landmarks is not None:
                draw_skeleton(frame, landmarks, w, h, GREEN)
            frame = dim(frame, 0.4)
            draw_header(frame, f"STATION: {station.name}", "Get into position, then press SPACE")
            center_lines(frame, lines, scale=0.62, gap=30, highlight_last=True)
            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 32:
                return "start"
            if key in (ord('s'), ord('S')):
                print(f"Skipped station: {station.name}")
                return "skip"
            if key in (ord('q'), ord('Q')):
                return "quit"

    def _show_result_card(self, cap, name, score):
        """Brief on-screen card after a station. Any key / timeout continues."""
        color, band = risk_color_label(score["total"])
        lines = [f"Risk {score['total']:.0f} / 100", band] + score["flags"][:3]
        end = time.monotonic() + RESULT_CARD_SECONDS
        while time.monotonic() < end:
            ok, frame = cap.read()
            frame = cv2.flip(frame, 1) if ok else np.zeros((480, 640, 3), np.uint8)
            frame = dim(frame, 0.35)
            draw_header(frame, f"{name} - RESULT", "Press any key to continue")
            center_lines(frame, lines, scale=0.8, gap=40, color=color)
            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(30) & 0xFF != 255:
                break

    def _save_all(self):
        """Aggregate the 10 metrics, then save the profile + per-station files."""
        if not self.results:
            print("No stations completed; nothing to save.")
            return
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        profile = compute_10_metrics(self.results)

        save_combined_profile(profile, os.path.join(SCRIPT_DIR, f"session_{stamp}_profile.png"))
        save_master_csv(profile, os.path.join(SCRIPT_DIR, f"session_{stamp}_profile.csv"))
        for name, score in self.results.items():
            self._save_station_files(stamp, score, self.captures.get(name))
        print_profile_summary(profile, len(self.stations))

    def _save_station_files(self, stamp, score, raw):
        """Per-station CSV (and the landing detail figure), keyed by kind+side."""
        suffix = score.get("kind", "station")
        if score.get("side"):
            suffix += f"_{score['side'].lower()}"
        base = os.path.join(SCRIPT_DIR, f"session_{stamp}_{suffix}")
        if isinstance(raw, dict) and "window" in raw:            # landing
            save_csv(raw["window"], score, f"{base}.csv")
            save_report(raw["window"], raw["peak_idx"], score, f"{base}_detail.png")
        elif isinstance(raw, dict) and "balance" in raw:         # balance + hop
            save_records_csv(raw["balance"] + raw["hops"], f"{base}.csv")
        elif isinstance(raw, list):                              # record-based stations
            save_records_csv(raw, f"{base}.csv")
