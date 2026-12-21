"""Pose detection and 2D geometry.

Uses the mp.tasks API only, mediapipe.solutions doesn't exist in this install.
"""

import os
import time

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "pose_landmarker.task")

# Landmark numbers from the MediaPipe pose model
L_SH, R_SH = 11, 12
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANK, R_ANK = 27, 28


def build_landmarker_options(model_path=MODEL_PATH):
    """Settings for tracking one person, one frame at a time"""
    return PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.6,
        min_pose_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )


def detect_pose(landmarker, frame):
    """Returns the first pose found in the frame, or None"""
    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = landmarker.detect(image)
    return result.pose_landmarks[0] if result.pose_landmarks else None


def xy(landmarks, index, w, h):
    """Landmark position in pixels"""
    return np.array([landmarks[index].x * w, landmarks[index].y * h], dtype=np.float64)


def angle_at(vertex, a, c):
    """Angle in degrees at vertex between points a and c"""
    va, vc = a - vertex, c - vertex
    cosine = np.dot(va, vc) / (np.linalg.norm(va) * np.linalg.norm(vc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def fppa(landmarks, hip, knee, ankle, w, h):
    """Knee angle from the front (hip-knee-ankle)"""
    return angle_at(xy(landmarks, knee, w, h),
                    xy(landmarks, hip, w, h),
                    xy(landmarks, ankle, w, h))


def trunk_lean(landmarks, w, h):
    """Degrees the torso is off vertical"""
    shoulders = (xy(landmarks, L_SH, w, h) + xy(landmarks, R_SH, w, h)) / 2.0
    hips = (xy(landmarks, L_HIP, w, h) + xy(landmarks, R_HIP, w, h)) / 2.0
    midline = hips - shoulders
    length = np.linalg.norm(midline) + 1e-6
    return float(np.degrees(np.arccos(np.clip(midline[1] / length, -1.0, 1.0))))


def dist(landmarks, i, j, w, h):
    """Pixel distance between two landmarks"""
    return float(np.linalg.norm(xy(landmarks, i, w, h) - xy(landmarks, j, w, h)))


def frame_metrics(landmarks, w, h, start_time):
    """Everything measured for one frame of the landing"""
    hip_center = (xy(landmarks, L_HIP, w, h) + xy(landmarks, R_HIP, w, h)) / 2.0
    ankle_center = (xy(landmarks, L_ANK, w, h) + xy(landmarks, R_ANK, w, h)) / 2.0
    return {
        "timestamp_ms": int((time.monotonic() - start_time) * 1000),
        "left_FPPA": fppa(landmarks, L_HIP, L_KNEE, L_ANK, w, h),
        "right_FPPA": fppa(landmarks, R_HIP, R_KNEE, R_ANK, w, h),
        "trunk_lean": trunk_lean(landmarks, w, h),
        "hip_y": float(hip_center[1]),
        "left_knee_x": float(xy(landmarks, L_KNEE, w, h)[0]),
        "right_knee_x": float(xy(landmarks, R_KNEE, w, h)[0]),
        "left_ankle_y": float(xy(landmarks, L_ANK, w, h)[1]),
        "right_ankle_y": float(xy(landmarks, R_ANK, w, h)[1]),
        "hip_ankle_dist": float(np.linalg.norm(hip_center - ankle_center)),
    }
