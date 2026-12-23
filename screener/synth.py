"""A made-up person with known angles, for the demo and the tests.

Knee angles are placed exactly, so a test can ask for 12 degrees inward on the
left leg and check that 12 comes back. Nothing here is real movement data.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import (L_ANK, L_ELB, L_HEEL, L_HIP, L_KNEE, L_SH, L_TOE, L_WRIST, N_LANDMARKS, NOSE,
                       R_ANK, R_ELB, R_HEEL, R_HIP, R_KNEE, R_SH, R_TOE, R_WRIST, Track)


@dataclass
class Person:
    """How this made-up person moves. Angles in degrees, positive = knee inward."""

    knee_in_l: float = 0.0
    knee_in_r: float = 0.0
    hip_drop_cm: float = 0.0        # lifted side, during single-leg squats
    lean_deg: float = 0.0           # toward their left, while loaded
    squat_depth: float = 0.45       # hip drop as a share of leg length
    foot_gap_ms: float = 0.0        # right foot lands this much later
    hop_l_cm: float = 14.0
    hop_r_cm: float = 14.0
    sway_cm: float = 0.5
    reach_l: float = 1.0            # side reach, share of arm length past the shoulder
    reach_r: float = 1.0
    arm_up_l: float = 1.0
    arm_up_r: float = 1.0
    wrong_leg: bool = False
    tuck_slip: float = 0.0          # extra knee-in by the last tuck jump


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _hump(t, start, length):
    """0 up to 1 and back to 0"""
    u = (t - start) / length
    return 0.5 - 0.5 * np.cos(2 * np.pi * u) if 0 <= u <= 1 else 0.0


class Figure:
    """Builds landmark positions for a moment of a named activity"""

    def __init__(self, person=None, width=1280, height=720, leg_cm=85.0):
        self.person = person or Person()
        self.width, self.height = width, height
        self.leg = 0.36 * height            # hip to ankle, pixels. Leaves room for raised arms
        self.px = self.leg / leg_cm         # pixels per cm
        self.floor = 0.88 * height          # ankle height
        self.cx = width / 2

    def _pose(self, hip_dx=0.0, drop=0.0, rise_l=0.0, rise_r=0.0, knee_l=0.0, knee_r=0.0,
              pelvis_cm=0.0, lean=0.0, arms="down", arm_l=1.0, arm_r=1.0, stance_cm=32.0,
              foot_l=None, foot_r=None, thigh_short=None):
        """Landmarks for one posture. rise_* lifts a foot, drop lowers the hips (pixels)."""
        px = self.px
        p = np.zeros((N_LANDMARKS, 2))
        hip = np.array([self.cx + hip_dx, self.floor - self.leg + drop])
        half = 13 * px
        # the person's left is on the right of the picture
        p[L_HIP] = hip + [half, pelvis_cm * px / 2]
        p[R_HIP] = hip + [-half, -pelvis_cm * px / 2]
        p[L_ANK] = [self.cx + stance_cm * px / 2 if foot_l is None else foot_l, self.floor - rise_l]
        p[R_ANK] = [self.cx - stance_cm * px / 2 if foot_r is None else foot_r, self.floor - rise_r]
        for h, kn, a, angle, medial in ((L_HIP, L_KNEE, L_ANK, knee_l, -1),
                                        (R_HIP, R_KNEE, R_ANK, knee_r, 1)):
            line = p[a] - p[h]
            length = np.linalg.norm(line)
            normal = np.array([line[1], -line[0]]) / length
            normal *= medial * np.sign(normal[0])
            # an isosceles triangle, so half the angle sits at each end
            p[kn] = (p[a] + p[h]) / 2 + normal * length / 2 * np.tan(np.radians(angle / 2))
        torso = 50 * px
        tilt = np.radians(lean)
        neck = hip + [np.sin(tilt) * torso, -np.cos(tilt) * torso]
        across = np.array([np.cos(tilt), np.sin(tilt)]) * 18 * px
        p[L_SH], p[R_SH] = neck + across, neck - across
        p[NOSE] = neck + [np.sin(tilt) * 22 * px, -22 * px]
        for i in range(1, 11):
            p[i] = p[NOSE] + [(-1) ** i * 3 * px, -1.5 * px]
        up = 27 * px
        poses = {"down": ((0.12, 1), (0.12, 1)), "up": ((0.05, -1), (0.05, -1)),
                 "hips": ((0.65, 0.75), (0.65, 0.75)), "forward": ((0.1, 0.25), (0.1, 0.25)),
                 "side_l": ((1, 0), (0.12, 1)), "side_r": ((0.12, 1), (1, 0)),
                 "out": ((1, 0.15), (1, 0.15)), "wave_l": ((0.15, -1), (0.12, 1)),
                 "wave_r": ((0.12, 1), (0.15, -1))}[arms]
        for (sx, sy), sh, el, wr, out, gain in ((poses[0], L_SH, L_ELB, L_WRIST, 1, arm_l),
                                                (poses[1], R_SH, R_ELB, R_WRIST, -1, arm_r)):
            way = np.array([sx * out, sy]) * gain
            p[el] = p[sh] + way * up
            p[wr] = p[el] + (way if arms != "hips" else np.array([-0.75 * out, 0.4])) * up
            for finger in (wr + 2, wr + 4, wr + 6):
                p[finger] = p[wr] + (way * 6 * px)
        for ank, heel, toe, out in ((L_ANK, L_HEEL, L_TOE, 1), (R_ANK, R_HEEL, R_TOE, -1)):
            p[heel] = p[ank] + [-1 * out * px, 4 * px]
            p[toe] = p[ank] + [4 * out * px, 7 * px]
        return p

    def stand(self, t=0.0, arms="down"):
        return self._pose(hip_dx=0.3 * self.px * np.sin(1.1 * t), arms=arms)

    # Activities: seconds since the phase began -> landmarks

    def squats(self, t, first=1.0, every=3.8, length=3.0):
        n = int((t - first) // every) if t >= first else -1
        depth = _hump(t - first - n * every, 0, length) if 0 <= n < 5 else 0.0
        who = self.person
        return self._pose(drop=depth * who.squat_depth * self.leg, knee_l=depth * who.knee_in_l,
                          knee_r=depth * who.knee_in_r, lean=depth * who.lean_deg,
                          arms="forward" if depth > 0.05 else "down")

    def _one_leg(self, side, drop=0.0, rise=0.0, load=0.0, sway=0.0, arms="out"):
        """Standing on one leg, with the foot under the hips"""
        who = self.person
        if who.wrong_leg:
            side = "R" if side == "L" else "L"
        lift, px = 16 * self.px, self.px
        sag = load * who.hip_drop_cm
        foot = self.cx + (13 * px if side == "L" else -13 * px)
        kwargs = dict(hip_dx=sway, drop=drop - rise, arms=arms, lean=load * who.lean_deg)
        if side == "L":
            return self._pose(rise_l=rise, rise_r=lift + rise, knee_l=load * who.knee_in_l, knee_r=-10,
                              foot_l=foot, pelvis_cm=-sag, **kwargs)
        return self._pose(rise_r=rise, rise_l=lift + rise, knee_r=load * who.knee_in_r, knee_l=-10,
                          foot_r=foot, pelvis_cm=sag, **kwargs)

    def one_leg_squats(self, t, side):
        n = int((t - 1.0) // 3.2) if t >= 1.0 else -1
        depth = _hump(t - 1.0 - n * 3.2, 0, 2.4) if 0 <= n < 5 else 0.0
        return self._one_leg(side, drop=0.2 * depth * self.leg, load=depth)

    def balance(self, t, side):
        s = self.person.sway_cm * self.px
        sway = s * (np.sin(1.9 * t) + 0.6 * np.sin(4.3 * t + 1))
        p = self._one_leg(side, sway=sway, arms="hips")
        upper = [i for i in range(N_LANDMARKS) if i not in (L_ANK, R_ANK, L_HEEL, R_HEEL, L_TOE, R_TOE)]
        p[upper, 1] += 0.3 * s * np.sin(2.7 * t)
        return p

    def hops(self, t, side):
        cm = self.person.hop_l_cm if side == "L" else self.person.hop_r_cm
        n = int((t - 1.2) // 2.2) if t >= 1.2 else -1
        rise = dip = 0.0
        if 0 <= n < 3:
            u = t - 1.2 - n * 2.2
            air = np.sqrt(8 * cm / 981.0)
            dip = 0.08 * self.leg * (_hump(u, 0, 0.5) + _hump(u, 0.5 + air, 0.5))
            if 0.5 <= u <= 0.5 + air:
                v = (u - 0.5) / air
                rise = 4 * cm * v * (1 - v) * self.px
        return self._one_leg(side, drop=dip, rise=rise, arms="hips")

    def landing(self, t, first=1.5, every=3.8):
        """Jump, land with a crouch, jump straight up, land again. Three times."""
        t -= every * min(max(int((t - first + 0.8) // every), 0), 2)
        who, px = self.person, self.px
        air, down = 0.40, 0.45
        gap = who.foot_gap_ms / 1000.0
        rise_l = rise_r = drop = load = 0.0
        u = t - first
        up = 981 * air * air / 8 * px       # a real parabola for this time in the air

        def fly(v):
            return 4 * up * v * (1 - v) if 0 <= v <= 1 else 0.0

        if u < 0:
            drop = 0.12 * self.leg * _hump(u + 0.6, 0, 0.6)
        else:
            rise_l, rise_r = fly(u / air), fly(u / (air + gap))
            v = u - air
            if v > 0:
                load = _hump(v, 0, down)
                drop = 0.25 * self.leg * load
            w = v - down
            if w > 0:
                rise_l = rise_r = fly(w / air)
                drop = 0.12 * self.leg * _hump(w, air, 0.6)
        hips = min(rise_l, rise_r) if u > 0 else 0.0
        return self._pose(drop=drop - hips, rise_l=rise_l, rise_r=rise_r, knee_l=load * who.knee_in_l,
                          knee_r=load * who.knee_in_r, lean=load * who.lean_deg, stance_cm=34)

    def tuck_jumps(self, t, every=0.9):
        who = self.person
        n = int(t // every)
        u = t - n * every
        air = 0.52
        if u < air:
            v = u / air
            body = 981 * air * air / 8 * 4 * v * (1 - v) * self.px
            tuck = 0.72 * self.leg * np.sin(np.pi * v) ** 2
            return self._pose(drop=-body, rise_l=body + tuck, rise_r=body + tuck, stance_cm=36,
                              arms="forward")
        load = _hump(u, air, every - air)
        slip = who.tuck_slip * n * every / 10.0
        return self._pose(drop=0.18 * self.leg * load, knee_l=load * (who.knee_in_l + slip),
                          knee_r=load * (who.knee_in_r + slip), stance_cm=36, arms="forward")

    def reach(self, phase):
        who = self.person
        if phase == "overhead":
            return self._pose(arms="up", arm_l=who.arm_up_l, arm_r=who.arm_up_r, stance_cm=26)
        side = "l" if phase == "left" else "r"
        return self._pose(arms=f"side_{side}", arm_l=who.reach_l, arm_r=who.reach_r, stance_cm=26)

    def at(self, slug, phase, t):
        """Landmarks for a station slug and phase name"""
        side = slug[-1].upper()
        if slug == "side_check":
            return self.stand(t, "wave_l" if t > 1.0 else "down")
        if slug == "landing":
            return self.landing(t)
        if slug == "deep_squat":
            return self.squats(t)
        if slug.startswith("single_leg_squat"):
            return self.one_leg_squats(t, side)
        if slug == "tuck_jump":
            return self.stand(t) if phase == "settle" else self.tuck_jumps(t)
        if slug.startswith("balance_hop"):
            return self.balance(t, side) if phase == "balance" else self.hops(t, side)
        if slug == "overhead_reach":
            return self.reach(phase)
        return self.stand(t)


def record(figure, station=None, fps=30.0, noise_px=0.0, seconds=3.0, seed=0, lead_in=0.0):
    """A Track of one station (every phase in order), or of standing still"""
    rng = np.random.default_rng(seed)
    times, points, phases, start = [], [], {}, 0.0
    parts = ([("stand", lead_in, "stand")] if lead_in else [])
    if station is None:
        parts.append(("stand", seconds, "stand"))
    else:
        parts += [(p.name, 13.0 if p.event else p.seconds, station.slug) for p in station.phases]
    for name, length, slug in parts:
        for i in range(int(round(length * fps))):
            t = i / fps
            times.append(start + t)
            points.append(figure.at(slug, name, t))
        phases[name] = (start, start + length)
        start += length
    xy = np.array(points) + rng.normal(0, noise_px, (len(points), N_LANDMARKS, 2))
    return Track(np.array(times), xy, np.ones(xy.shape[:2]), figure.width, figure.height, phases)


def draw_figure(points, width, height, label="SIMULATED PERSON"):
    """A plain mannequin on an empty floor, clearly not a real camera picture"""
    img = np.full((height, width, 3), (92, 98, 90), np.uint8)
    floor = int(0.80 * height)
    img[floor:] = (74, 80, 72)
    p = points.astype(int)

    def limb(a, b, thick, color):
        cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), color, thick, cv2.LINE_AA)

    unit = max(4, height // 60)
    skin, shirt, shorts = (150, 160, 172), (118, 104, 84), (70, 62, 54)
    trunk = np.array([p[L_SH], p[R_SH], p[R_HIP], p[L_HIP]])
    for hip, knee, ank, toe in ((L_HIP, L_KNEE, L_ANK, L_TOE), (R_HIP, R_KNEE, R_ANK, R_TOE)):
        limb(p[hip], p[knee], 3 * unit, shorts)
        limb(p[knee], p[ank], 2 * unit, skin)
        limb(p[ank], p[toe], 2 * unit, (48, 44, 40))
    cv2.fillPoly(img, [trunk], shirt, cv2.LINE_AA)
    cv2.polylines(img, [trunk], True, shirt, 2 * unit, cv2.LINE_AA)
    for sh, el, wr in ((L_SH, L_ELB, L_WRIST), (R_SH, R_ELB, R_WRIST)):
        limb(p[sh], p[el], 2 * unit, shirt)
        limb(p[el], p[wr], int(1.6 * unit), skin)
    cv2.circle(img, tuple(p[NOSE]), int(2.6 * unit), skin, -1, cv2.LINE_AA)
    if label:
        # written backwards, because the screen shows the picture mirrored
        tag = img[height - 40:, :width // 3][:, ::-1].copy()
        cv2.putText(tag, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, height / 1100,
                    (190, 196, 188), 1, cv2.LINE_AA)
        img[height - 40:, :width // 3] = tag[:, ::-1]
    return img
