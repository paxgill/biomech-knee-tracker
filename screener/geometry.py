"""Angles and positions from pose landmarks. No camera, no drawing.

Everything works on the raw, unmirrored picture: when you face the camera,
your left side is on the right of the image and has the larger x.
Pixel y grows downward.
"""

from dataclasses import dataclass, field, replace

import numpy as np

# Landmark numbers from the MediaPipe pose model
NOSE = 0
L_SH, R_SH = 11, 12
L_ELB, R_ELB = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANK, R_ANK = 27, 28
L_HEEL, R_HEEL = 29, 30
L_TOE, R_TOE = 31, 32
N_LANDMARKS = 33

LEGS = (L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK)
SHOULDERS = (L_SH, R_SH)
ARMS = (L_SH, R_SH, L_ELB, R_ELB, L_WRIST, R_WRIST)
BODY = (NOSE,) + SHOULDERS + LEGS

# When the thigh points at the camera it looks short and its angle means little.
MIN_THIGH_FRACTION = 0.35
# Hips this narrow (vs leg length) mean the person has turned side-on.
MIN_HIP_FRACTION = 0.08

# Turned further than this, side lean and squat knee angles can't be trusted fully, or at all.
# On films from about 17 deg off, a squat looked 16 deg of side lean worse, one knee read 32 deg
# too far in and the other 27 deg too far out. The turn itself is only known to about 4 deg.
TURN_UNSURE, TURN_TOO_FAR = 8.0, 12.0

# One camera can't measure real distance, so cm values assume this leg length.
DEFAULT_LEG_CM = 85.0


def signed_fppa(hip, knee, ankle, medial_x):
    """Frontal plane projection angle in degrees. Positive = knee inward.

    hip, knee, ankle are (..., 2) arrays. medial_x is +1 or -1, the image
    x direction that points toward the other leg. A straight leg is 0.
    """
    hip, knee, ankle = (np.asarray(p, dtype=float) for p in (hip, knee, ankle))
    thigh, shank = hip - knee, ankle - knee
    lengths = np.linalg.norm(thigh, axis=-1) * np.linalg.norm(shank, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = np.sum(thigh * shank, axis=-1) / lengths
        bend = 180.0 - np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
        # where the hip-ankle line sits at knee height
        drop = ankle[..., 1] - hip[..., 1]
        along = (knee[..., 1] - hip[..., 1]) / drop
        line_x = hip[..., 0] + along * (ankle[..., 0] - hip[..., 0])
    return np.sign((knee[..., 0] - line_x) * medial_x) * bend


def medial_directions(points):
    """Image x direction toward the other leg, for the (left, right) leg."""
    left = np.sign(points[..., R_HIP, 0] - points[..., L_HIP, 0])
    return left, -left


def tilt_deg(left, right):
    """Tilt of a left-right line in degrees. Positive = left side lower."""
    d = np.asarray(left, float) - np.asarray(right, float)
    with np.errstate(invalid="ignore"):
        return np.degrees(np.arctan2(d[..., 1], np.abs(d[..., 0])))


@dataclass
class Baseline:
    """What you look like standing still. Lengths in pixels, angles in degrees."""

    leg: float
    thigh: float
    hip_width: float
    shoulder_width: float
    stance_width: float
    arm: float
    torso: float
    hip_y: float
    fppa: dict                  # {"L": deg, "R": deg}
    trunk: float
    pelvis_px: float            # left hip y minus right hip y
    shoulder_px: float
    leg_cm: float = DEFAULT_LEG_CM

    def cm(self, pixels):
        """Pixels to cm. An estimate, it assumes leg_cm for your leg."""
        return None if pixels is None else pixels * self.leg_cm / self.leg

    def to_dict(self):
        return {k: (v if isinstance(v, dict) else float(v)) for k, v in self.__dict__.items()}


@dataclass
class Track:
    """A recorded clip: time in seconds, landmarks in pixels, visibility 0-1.

    Joints that weren't seen are NaN, never 0.
    """

    t: np.ndarray               # (n,)
    xy: np.ndarray              # (n, 33, 2)
    vis: np.ndarray             # (n, 33)
    width: int
    height: int
    phases: dict = field(default_factory=dict)      # name -> (start, end) seconds
    source_fps: float = 0.0     # real rate, kept when a track is resampled
    knee_delay: float = 0.0     # seconds the tracked knees trail the tracked toes, from the detector
    turn: np.ndarray = None     # (n,) degrees turned toward your own left, NaN or None if unknown
    interrupted: float = 0.0    # seconds left out because someone else was in view or tracking left you

    def __len__(self):
        return len(self.t)

    def between(self, start, end):
        keep = (self.t >= start) & (self.t < end)
        return replace(self, t=self.t[keep], xy=self.xy[keep], vis=self.vis[keep],
                       turn=None if self.turn is None else self.turn[keep])

    @property
    def turned(self):
        """Typical turn away from the camera in degrees, or None"""
        known = np.isfinite(self.turn) if self.turn is not None else np.zeros(1, bool)
        return float(np.median(self.turn[known])) if known.any() else None

    @property
    def duration(self):
        return float(self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0

    @property
    def fps(self):
        """Frames actually processed per second"""
        if self.source_fps:
            return self.source_fps
        return (len(self.t) - 1) / self.duration if self.duration > 0 else 0.0


def body_turn(world, offset, gain):
    """Degrees the body is turned toward its own left, from the model's 3D joints.

    The model's depth is shy and slightly lopsided. offset and gain undo that.
    """
    def yaw(a, b):
        x, _, z = world[a] - world[b]
        return np.degrees(np.arctan2(z, x))
    return float(gain * ((yaw(L_HIP, R_HIP) + yaw(L_SH, R_SH)) / 2 - offset))


def empty_landmarks():
    return np.full((N_LANDMARKS, 2), np.nan), np.zeros(N_LANDMARKS)


def kinematics(points, leg_px=None, thigh_px=None):
    """Every per-frame series the stations use, as a dict of arrays."""
    p = points
    hips = (p[:, L_HIP] + p[:, R_HIP]) / 2
    shoulders = (p[:, L_SH] + p[:, R_SH]) / 2
    ankles = (p[:, L_ANK] + p[:, R_ANK]) / 2
    left_in, right_in = medial_directions(p)
    with np.errstate(invalid="ignore"):
        up = hips - shoulders
        # positive = leaning toward your own left
        lean = np.degrees(np.arctan2((shoulders[:, 0] - hips[:, 0]) * right_in, up[:, 1]))
    out = {
        "hip_x": hips[:, 0], "hip_y": hips[:, 1],
        "shoulder_y": shoulders[:, 1],
        "hip_ankle": np.linalg.norm(hips - ankles, axis=1),
        "torso": np.linalg.norm(up, axis=1),
        "trunk_lean": lean,
        "pelvis_px": p[:, L_HIP, 1] - p[:, R_HIP, 1],
        "shoulder_px": p[:, L_SH, 1] - p[:, R_SH, 1],
        "left_dir": right_in,       # image x direction of the person's left
        "medial_L": left_in, "medial_R": right_in,
    }
    for side, hip, knee, ankle, medial in (("L", L_HIP, L_KNEE, L_ANK, left_in),
                                           ("R", R_HIP, R_KNEE, R_ANK, right_in)):
        angle = signed_fppa(p[:, hip], p[:, knee], p[:, ankle], medial)
        thigh = np.linalg.norm(p[:, hip] - p[:, knee], axis=1)
        hip_width = np.abs(p[:, L_HIP, 0] - p[:, R_HIP, 0])
        with np.errstate(invalid="ignore"):
            if thigh_px:
                angle = np.where(thigh < MIN_THIGH_FRACTION * thigh_px, np.nan, angle)
            if leg_px:
                angle = np.where(hip_width < MIN_HIP_FRACTION * leg_px, np.nan, angle)
        out[f"fppa_{side}"] = angle
        # knee inside the ankle, pixels
        out[f"knee_in_{side}"] = (p[:, knee, 0] - p[:, ankle, 0]) * medial
        out[f"ankle_y_{side}"] = p[:, ankle, 1]
        # people land toes first and the ankle keeps dropping after that, so timing uses the toes
        toe = p[:, L_TOE if side == "L" else R_TOE, 1]
        out[f"foot_y_{side}"] = toe if np.isfinite(toe).sum() > 0.9 * np.isfinite(p[:, ankle, 1]).sum() else p[:, ankle, 1]
        out[f"knee_y_{side}"] = p[:, knee, 1]
        out[f"hip_y_{side}"] = p[:, hip, 1]
    out["ankle_sep"] = np.abs(p[:, L_ANK, 0] - p[:, R_ANK, 0])
    out["knee_sep"] = np.abs(p[:, L_KNEE, 0] - p[:, R_KNEE, 0])
    return out


def leg_length(points):
    """Average hip-knee-ankle length of both legs per frame, pixels"""
    def seg(a, b):
        return np.linalg.norm(points[:, a] - points[:, b], axis=1)
    return (seg(L_HIP, L_KNEE) + seg(L_KNEE, L_ANK) + seg(R_HIP, R_KNEE) + seg(R_KNEE, R_ANK)) / 2


def make_baseline(track, leg_cm=DEFAULT_LEG_CM):
    """Median standing measurements, or None if the legs weren't visible enough"""
    p = track.xy
    whole = np.isfinite(p[:, list(LEGS + SHOULDERS)]).all(axis=(1, 2))
    if whole.sum() < 5:
        return None
    p = p[whole]
    k = kinematics(p)

    def seg(a, b):
        return np.linalg.norm(p[:, a] - p[:, b], axis=1)

    def med(values):
        return float(np.nanmedian(values)) if np.isfinite(values).any() else float("nan")

    leg = med(leg_length(p))
    if not np.isfinite(leg) or leg < 10:
        return None
    arm = np.concatenate([seg(L_SH, L_ELB) + seg(L_ELB, L_WRIST),
                          seg(R_SH, R_ELB) + seg(R_ELB, R_WRIST)])
    return Baseline(
        leg=leg,
        thigh=med((seg(L_HIP, L_KNEE) + seg(R_HIP, R_KNEE)) / 2),
        hip_width=med(seg(L_HIP, R_HIP)), shoulder_width=med(seg(L_SH, R_SH)),
        stance_width=med(k["ankle_sep"]), arm=med(arm), torso=med(k["torso"]),
        hip_y=med(k["hip_y"]), fppa={"L": med(k["fppa_L"]), "R": med(k["fppa_R"])},
        trunk=med(k["trunk_lean"]), pelvis_px=med(k["pelvis_px"]),
        shoulder_px=med(k["shoulder_px"]), leg_cm=leg_cm)
