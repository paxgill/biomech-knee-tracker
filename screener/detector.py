"""MediaPipe pose tracking.

Always give it the raw picture. In a mirrored one it calls your left leg "right".
Uses VIDEO mode, which tracks between frames and needs rising timestamps.
"""

import os
import sys
import types

import cv2
import numpy as np

from .geometry import N_LANDMARKS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "pose_landmarker.task")


class ModelError(Exception):
    """The model file is damaged or isn't a pose model"""


def _allow_no_sound():
    """MediaPipe loads its audio code even for video, and that crashes on a computer with no
    working sound device. Nothing here uses it, so an empty stand-in is enough."""
    try:
        import sounddevice  # noqa: F401
    except Exception:
        sys.modules["sounddevice"] = types.ModuleType("sounddevice")


class PoseDetector:
    """detect(frame, t) -> (points in pixels, visibility) or None"""

    def __init__(self, model_path=MODEL_PATH, confidence=0.6):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Pose model not found: {model_path}")
        self.model_path, self.confidence = model_path, confidence
        self._landmarker = None
        self._last_ms = -1

    def __enter__(self):
        self.restart()
        return self

    def __exit__(self, *exc):
        if self._landmarker:
            self._landmarker.close()
            self._landmarker = None

    def restart(self):
        """Fresh tracker with no memory. Call between separate clips."""
        # imported here so scoring, reports and the demo work without MediaPipe
        _allow_no_sound()
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
        self.__exit__()
        with open(self.model_path, "rb") as handle:     # avoids path problems on Windows
            model = handle.read()
        options = PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model),
            running_mode=RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=self.confidence,
            min_pose_presence_confidence=self.confidence,
            min_tracking_confidence=self.confidence)
        try:
            self._landmarker = PoseLandmarker.create_from_options(options)
        except (RuntimeError, ValueError) as error:
            raise ModelError(f"{self.model_path} isn't a working pose model. Try downloading it again.") from error
        self._last_ms = -1

    def detect(self, frame, t):
        import mediapipe as mp
        ms = max(int(round(t * 1000)), self._last_ms + 1)
        self._last_ms = ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        found = self._landmarker.detect_for_video(image, ms).pose_landmarks
        if not found:
            return None
        h, w = frame.shape[:2]
        xy = np.array([[p.x * w, p.y * h] for p in found[0]])
        vis = np.array([p.visibility if p.visibility is not None else 1.0 for p in found[0]])
        return xy[:N_LANDMARKS], vis[:N_LANDMARKS]
