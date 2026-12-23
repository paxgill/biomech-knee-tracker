"""Jump landing: jump forward, land, jump straight up.

The knee score is the change from first contact to the deepest point, the
measurement Asaeda et al. (2024) tested with MediaPipe.
"""

import numpy as np

from .base import SIDE_WORD, Phase, Station, deg, rounded
from .common import airborne
from ..geometry import kinematics
from ..scoring import component, score, worst_known
from ..signals import high, jitter_left, median, touchdown, without_noise

MIN_RISE = 0.05             # feet off the floor, share of leg length
AFTER_CONTACT_S = 1.0
DEEPEST_WITHIN_S = 0.6
TIMING_FPS = 20.0           # below this, foot timing isn't measured


def find_landing(t, k, baseline):
    """First landing as a dict of times and indexes, or None"""
    jumps = airborne(t, k, baseline, MIN_RISE)
    if not jumps:
        return None
    _, top, end = jumps[0]
    rate = 1.0 / np.median(np.diff(t))
    stop = end + int(0.25 * rate)
    left = touchdown(t, k["foot_y_L"], top, stop)
    right = touchdown(t, k["foot_y_R"], top, stop)
    if left is None and right is None:
        return None
    contact = min(x for x in (left, right) if x is not None)
    finish = contact + AFTER_CONTACT_S
    if len(jumps) > 1 and t[jumps[1][0]] > contact + 0.1:
        finish = min(finish, t[jumps[1][0]])        # stop where the second jump leaves the floor
    crouch = np.flatnonzero((t >= contact) & (t <= min(finish, contact + DEEPEST_WITHIN_S))
                            & np.isfinite(k["hip_ankle"]))
    if len(crouch) < 3:
        return None
    deepest = int(crouch[np.argmin(k["hip_ankle"][crouch])])
    return {"left": left, "right": right, "contact": contact, "finish": float(finish),
            "deepest": deepest}


class Landing(Station):
    name = "Jump landing"
    kind = "landing"
    steps = ["Jump forward off both feet.",
             "Land softly, then jump straight up.",
             "One go. It stops by itself."]
    phases = [Phase("jump", 25.0, "Jump forward, land, jump up", event=True, countdown=False)]
    cutoff = 12.0
    floor_room = 0.2            # jumping forward moves your feet down the picture
    good_fps, min_fps = 25.0, 15.0

    def finished(self, track, baseline):
        if len(track) < 10:
            return False
        found = find_landing(track.t, kinematics(track.xy), baseline)
        return found is not None and track.t[-1] >= found["contact"] + AFTER_CONTACT_S + 0.4

    def analyse(self, track, k, baseline):
        t = track.t
        land = find_landing(t, k, baseline)
        if land is None:
            reason = "no landing found"
            parts = [component("Knee moving inward", "knee_in", None, 0.40, reason),
                     component("Trunk lean", "trunk", None, 0.30, reason),
                     component("Foot timing, past 1 frame", "timing", None, 0.15, reason),
                     component("Knee wobble", "wobble", None, 0.15, reason)]
            return {"components": parts, "reps": 0, "domain": {}, "sides": {}, "extra": {}, "chart": {},
                    "flags": ["No jump landing found, so nothing was scored."]}

        contact, deepest = land["contact"], land["deepest"]
        window = (t >= contact) & (t <= land["finish"])
        # a real pose model's knees reach the moment of contact a little after its toes do
        touched = contact + track.knee_delay
        at_contact = (t >= touched - 0.02) & (t <= touched + (0.02 if track.knee_delay else 0.04))
        if not at_contact.any():
            at_contact = np.abs(t - touched) == np.abs(t - touched).min()
        at_deepest = np.abs(t - t[deepest]) <= 0.05

        change, wobble = {}, {}
        for side in "LR":
            angle = k[f"fppa_{side}"]
            first, last = median(angle[at_contact]), median(angle[at_deepest])
            change[side] = None if first is None or last is None else last - first
            wobble[side] = self._wobble(t[window], k[f"knee_in_{side}"][window], baseline,
                                        jitter_left(k["jitter"][f"knee_in_{side}"], self.cutoff, track.fps))
        lean = high(np.abs(k["trunk_lean"][window] - baseline.trunk))

        gap = lead = None
        frame_ms = 1000.0 / track.fps
        if land["left"] is not None and land["right"] is not None and frame_ms <= 1000.0 / TIMING_FPS:
            gap = abs(land["left"] - land["right"]) * 1000.0
            lead = "left" if land["left"] < land["right"] else "right"
        beyond = None if gap is None else max(0.0, gap - frame_ms)

        parts = [
            component("Knee moving inward", "knee_in", worst_known(*change.values()), 0.40),
            component("Trunk lean", "trunk", lean, 0.30),
            component("Foot timing, past 1 frame", "timing", beyond, 0.15, "camera too slow, or one foot hidden",
                      "" if gap is None else f"{gap:.0f} ms apart, {frame_ms:.0f} ms per frame"),
            component("Knee wobble", "wobble", worst_known(*wobble.values()), 0.15),
        ]
        by_key = {c["key"]: c["score"] for c in parts}
        flags = []
        for side in "LR":
            if (score("knee_in", change[side]) or 0) >= 30:
                flags.append(f"{SIDE_WORD[side].capitalize()} knee moved inward {deg(change[side])} on landing.")
        if (by_key["trunk"] or 0) >= 30:
            flags.append(f"Your trunk leaned {lean:.0f} deg to one side.")
        if (by_key["timing"] or 0) >= 40:
            flags.append(f"Your {lead} foot landed {gap:.0f} ms first.")
        if (by_key["wobble"] or 0) >= 40:
            flags.append("Your knee shook side to side after landing.")

        shown = (t >= contact - 0.3) & (t <= land["finish"] + 0.1)
        return {
            "components": parts, "reps": 1, "flags": flags or ["Soft, even landing."],
            "domain": {"knee_valgus": by_key["knee_in"], "timing_asymmetry": by_key["timing"],
                       "trunk_control": by_key["trunk"]},
            "sides": {"Knee inward, landing": {"L": change["L"], "R": change["R"],
                                               "unit": "deg", "noise": 8.3}},
            "extra": {"knee_in_L": change["L"], "knee_in_R": change["R"], "trunk": lean,
                      "timing_ms": gap, "lead": lead, "frame_ms": frame_ms,
                      "contact_s": float(contact), "deepest_s": float(t[deepest])},
            "chart": {"type": "landing", "t": rounded((t[shown] - contact) * 1000, 0),
                      "L": rounded(k["fppa_L"][shown], 1), "R": rounded(k["fppa_R"][shown], 1),
                      "trunk": rounded(np.abs(k["trunk_lean"][shown] - baseline.trunk), 1),
                      "deepest": round((t[deepest] - contact) * 1000)},
        }

    @staticmethod
    def _wobble(t, knee_in, baseline, noise):
        """Knee shake left after taking out the smooth in-and-back movement and the tracking noise"""
        ok = np.isfinite(knee_in)
        if ok.sum() < 8:
            return None
        x = t[ok] - t[ok][0]
        rest = knee_in[ok] - np.polyval(np.polyfit(x, knee_in[ok], 3), x)
        # the cubic fit has already taken some of the noise with it
        free = max(0.0, 1 - 4 / max(2 * Landing.cutoff * x[-1], 4.0))
        return baseline.cm(without_noise(float(np.std(rest)), noise * np.sqrt(free)))

