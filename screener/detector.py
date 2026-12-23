"""MediaPipe pose tracking.

Always give it the raw picture. In a mirrored one it calls your left leg "right".
Uses VIDEO mode, which tracks between frames and needs rising timestamps.
"""

import os
import sys
import types

import cv2
import numpy as np

from .geometry import N_LANDMARKS, body_turn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The model smooths its own answers over time, enough to trail a fast landing. It judges speed
# from the timestamps, so a stretched clock makes it smooth less. The app does its own filtering.
CLOCK_STRETCH = 10
MODEL_PATH = os.path.join(ROOT, "pose_landmarker.task")          # lite, the one that comes with the app


# (offset, gain) that turn a model's 3D hips and shoulders into real degrees. The offsets come from
# giving it the same people mirrored, the gains from cameras in front of them and about 17 deg to
# the side (18 people). A model that isn't here doesn't get a turn check.
TURN = {"pose_landmarker.task": (-1.2, 2.0), "pose_landmarker_lite.task": (-1.2, 2.0),
        "pose_landmarker_full.task": (3.4, 1.7)}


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
    """detect(frame, t) -> (points in pixels, visibility, degrees turned) or None"""

    # Its knees trail its toes by about this much. Checked against motion capture on 12 people:
    # reading the knees at the touch itself left the landing's knee change about 4 degrees too low.
    knee_delay = 0.045

    def __init__(self, model_path=MODEL_PATH, confidence=0.6, faster_path=None):
        for path in (model_path, faster_path):
            if path and not os.path.exists(path):
                raise FileNotFoundError(f"Pose model not found: {path}")
        self.model_path, self.confidence = model_path, confidence
        self.faster_path = faster_path      # what to fall back on if this computer can't keep up
        self._landmarker = self._looker = None
        self._last_ms = -1

    def __enter__(self):
        self.restart()
        return self

    def __exit__(self, *exc):
        if self._landmarker:
            self._landmarker.close()
            self._landmarker = None
        if self._looker:
            self._looker.close()
            self._looker = None

    def restart(self):
        """Fresh tracker with no memory. Call between separate clips."""
        if self._landmarker:
            self._landmarker.close()
            self._landmarker = None
        self._landmarker = self._make("VIDEO")
        self._last_ms = -1

    def _make(self, mode):
        # imported here so scoring, reports and the demo work without MediaPipe
        _allow_no_sound()
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
        with open(self.model_path, "rb") as handle:     # avoids path problems on Windows
            model = handle.read()
        options = PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=model),
            running_mode=RunningMode[mode], num_poses=1,
            min_pose_detection_confidence=self.confidence,
            min_pose_presence_confidence=self.confidence,
            min_tracking_confidence=self.confidence)
        try:
            return PoseLandmarker.create_from_options(options)
        except (RuntimeError, ValueError) as error:
            raise ModelError(f"{self.model_path} isn't a working pose model. Try downloading it again.") from error

    def go_faster(self):
        """Changes to the lighter model. False if there isn't one."""
        if not self.faster_path:
            return False
        self.model_path, self.faster_path = self.faster_path, None
        self.restart()
        return True

    def somebody_else(self, frame):
        """Points of a person in a single picture, or None. Remembers nothing from the last one."""
        import mediapipe as mp
        if self._looker is None:
            self._looker = self._make("IMAGE")
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        found = self._looker.detect(image).pose_landmarks
        h, w = frame.shape[:2]
        return np.array([[p.x * w, p.y * h] for p in found[0]]) if found else None

    def detect(self, frame, t):
        import mediapipe as mp
        ms = max(int(round(t * 1000 * CLOCK_STRETCH)), self._last_ms + 1)
        self._last_ms = ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self._landmarker.detect_for_video(image, ms)
        found = result.pose_landmarks
        if not found:
            return None
        h, w = frame.shape[:2]
        xy = np.array([[p.x * w, p.y * h] for p in found[0]])
        vis = np.array([p.visibility if p.visibility is not None else 1.0 for p in found[0]])
        fix = TURN.get(os.path.basename(self.model_path))
        turn = float("nan")
        if fix and result.pose_world_landmarks:
            turn = body_turn(np.array([[p.x, p.y, p.z] for p in result.pose_world_landmarks[0]]), *fix)
        return xy[:N_LANDMARKS], vis[:N_LANDMARKS], turn
