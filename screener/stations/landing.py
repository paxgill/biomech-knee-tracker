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
REBOUND_S = 0.75            # a jump this soon after a landing is the straight-up one
TIMING_FPS = 20.0           # below this, foot timing isn't measured


def find_landings(t, k, baseline):
    """Landings from a forward jump, as dicts of times and indexes.

    The straight-up jump right after a landing ends in a landing too. That one isn't counted.
    """
    if len(t) < 10:
        return []
    jumps = airborne(t, k, baseline, MIN_RISE, travels=True)
    rate = 1.0 / np.median(np.diff(t))
    found, previous = [], None
    for i, (start, top, end) in enumerate(jumps):
        after = previous is not None and t[start] - previous < REBOUND_S
        stop = end + int(0.25 * rate)
        left = touchdown(t, k["foot_y_L"], top, stop)
        right = touchdown(t, k["foot_y_R"], top, stop)
        if left is None and right is None:
            continue
        contact = min(x for x in (left, right) if x is not None)
        if after:
            previous = None         # so jumping on and on counts every second landing
            continue
        previous = contact
        finish = contact + AFTER_CONTACT_S
        if i + 1 < len(jumps) and t[jumps[i + 1][0]] > contact + 0.1:
            finish = min(finish, t[jumps[i + 1][0]])        # stop where the next jump leaves the floor
        crouch = np.flatnonzero((t >= contact) & (t <= min(finish, contact + DEEPEST_WITHIN_S))
                                & np.isfinite(k["hip_ankle"]))
        if len(crouch) < 3:
            continue
        found.append({"left": left, "right": right, "contact": contact, "finish": float(finish),
                      "deepest": int(crouch[np.argmin(k["hip_ankle"][crouch])])})
    return found


def find_landing(t, k, baseline):
    """The first landing, or None"""
    return next(iter(find_landings(t, k, baseline)), None)


def known_mean(values):
    got = [v for v in values if v is not None]
    return float(np.mean(got)) if got else None


class Landing(Station):
    name = "Jump landing"
    kind = "landing"
    steps = ["Jump forward off both feet, land softly.",
             "Straight away, jump straight up.",
             "Step back to your spot. 3 times in all."]
    phases = [Phase("jump", 45.0, "Jump forward, land, jump up", event=True, countdown=False)]
    cutoff = 12.0
    floor_room = 0.2            # jumping forward moves your feet down the picture
    good_fps, min_fps = 25.0, 15.0
    counts, goal = "landings", 3
    good_reps, some_reps = 3, 1

    def live_count(self, track, baseline):
        return len(find_landings(track.t, kinematics(track.xy), baseline))

    def finished(self, track, baseline):
        found = find_landings(track.t, kinematics(track.xy), baseline)
        return len(found) >= self.goal and track.t[-1] >= found[self.goal - 1]["contact"] + AFTER_CONTACT_S + 0.4

    def analyse(self, track, k, baseline):
        found = find_landings(track.t, k, baseline)
        rows = [self._measure(track, k, baseline, land) for land in found]
        # without either knee there is nothing here this test is about
        good = [r for r in rows if r["L"] is not None or r["R"] is not None]
        none = "no landing found" if not rows else "" if good else "no landing was seen clearly"
        timed = good or rows

        def mean(key):
            return known_mean(r[key] for r in timed)

        change = {side: mean(side) for side in "LR"}
        gap, frame_ms = mean("gap"), 1000.0 / track.fps
        parts = [
            component("Knee moving inward", "knee_in", worst_known(*change.values()), 0.40, none),
            component("Trunk lean", "trunk", mean("lean"), 0.30, none),
            component("Foot timing, past 1 frame", "timing", mean("beyond"), 0.15,
                      none if not rows else "camera too slow, or one foot hidden",
                      "" if gap is None else f"{gap:.0f} ms apart, {frame_ms:.0f} ms per frame"),
            component("Knee wobble", "wobble", mean("wobble"), 0.15, none),
        ]
        if not rows:
            return {"components": parts, "reps": 0, "domain": {}, "sides": {}, "extra": {}, "chart": {},
                    "flags": ["No jump landing found, so nothing was scored."]}

        by_key = {c["key"]: c["score"] for c in parts}
        leads = {r["lead"] for r in timed if (score("timing", r["beyond"]) or 0) > 0}
        always = leads.pop() if len(leads) == 1 else None
        ahead = known_mean(None if r["gap"] is None else r["gap"] * (1 if r["lead"] == "left" else -1) for r in timed)
        lead = None if ahead is None else "left" if ahead > 0 else "right"
        best = max(timed, key=lambda r: np.isfinite(k["fppa_L"][r["shown"]]).sum())
        shown, start = best["shown"], best["contact"]
        t = track.t
        return {
            "components": parts, "reps": len(good), "flags": self._flags(rows, good, change, by_key, mean, always, gap),
            "domain": {"knee_valgus": by_key["knee_in"], "timing_asymmetry": by_key["timing"],
                       "trunk_control": by_key["trunk"]},
            "sides": {"Knee inward, landing": {"L": change["L"], "R": change["R"],
                                               "unit": "deg", "noise": 8.3}},
            "extra": {"knee_in_L": change["L"], "knee_in_R": change["R"], "trunk": mean("lean"),
                      "timing_ms": gap, "lead": lead, "frame_ms": frame_ms, "found": len(rows),
                      "contact_s": float(timed[0]["contact"]), "deepest_s": float(timed[0]["deepest"]),
                      "landings": [{"at": round(float(r["contact"] - t[0]), 2), "used": r in good,
                                    "knee_in_L": r["L"], "knee_in_R": r["R"], "trunk": r["lean"],
                                    "timing_ms": r["gap"], "lead": r["lead"]} for r in rows]},
            "chart": {"type": "landing", "number": rows.index(best) + 1, "of": len(rows),
                      "t": rounded((t[shown] - start) * 1000, 0),
                      "L": rounded(k["fppa_L"][shown], 1), "R": rounded(k["fppa_R"][shown], 1),
                      "trunk": rounded(np.abs(k["trunk_lean"][shown] - baseline.trunk), 1),
                      "deepest": round((best["deepest"] - start) * 1000)},
        }

    def _measure(self, track, k, baseline, land):
        """Everything about one landing"""
        t, contact, deepest = track.t, land["contact"], land["deepest"]
        window = (t >= contact) & (t <= land["finish"])
        # a real pose model's knees reach the moment of contact a little after its toes do
        touched = contact + track.knee_delay
        at_contact = (t >= touched - 0.02) & (t <= touched + (0.02 if track.knee_delay else 0.04))
        if not at_contact.any():
            at_contact = np.abs(t - touched) == np.abs(t - touched).min()
        at_deepest = np.abs(t - t[deepest]) <= 0.05

        # with a hole in it, the deepest point that's left isn't the deepest point
        dip = np.isfinite(k["hip_ankle"][(t >= contact) & (t <= min(land["finish"], contact + DEEPEST_WITHIN_S))])
        whole = dip.mean() > 0.9
        change, wobble = {}, {}
        for side in "LR":
            angle = k[f"fppa_{side}"]
            first, last = median(angle[at_contact]), median(angle[at_deepest])
            change[side] = None if first is None or last is None or not whole else last - first
            wobble[side] = self._wobble(t[window], k[f"knee_in_{side}"][window], baseline,
                                        jitter_left(k["jitter"][f"knee_in_{side}"], self.cutoff, track.fps))
        gap = lead = None
        frame_ms = 1000.0 / track.fps
        if land["left"] is not None and land["right"] is not None and frame_ms <= 1000.0 / TIMING_FPS:
            gap = abs(land["left"] - land["right"]) * 1000.0
            lead = "left" if land["left"] < land["right"] else "right"
        return {**change, "lean": high(np.abs(k["trunk_lean"][window] - baseline.trunk)),
                "wobble": worst_known(*wobble.values()), "gap": gap, "lead": lead,
                "beyond": None if gap is None else max(0.0, gap - frame_ms),
                "contact": contact, "deepest": t[deepest],
                "shown": (t >= contact - 0.3) & (t <= land["finish"] + 0.1)}

    @staticmethod
    def _flags(rows, good, change, by_key, mean, lead, gap):
        many = " on average" if len(good) > 1 else ""
        flags = []
        if len(good) < len(rows):
            flags.append(f"{len(rows) - len(good)} of {len(rows)} landings couldn't be measured and "
                         f"{'was' if len(rows) - len(good) == 1 else 'were'} left out.")
        for side in "LR":
            word = SIDE_WORD[side].capitalize()
            if (score("knee_in", change[side]) or 0) >= 30:
                when = "average when landing" if many else "landing"
                flags.append(f"{word} knee moved inward {deg(change[side])} on {when}.")
            elif good:
                # an average must not hide a single bad one
                worst = max(good, key=lambda r: -np.inf if r[side] is None else r[side])
                if (score("knee_in", worst[side]) or 0) >= 30:
                    flags.append(f"{word} knee moved inward {deg(worst[side])} in landing {rows.index(worst) + 1}, "
                                 "but not on average.")
        if (by_key["trunk"] or 0) >= 30:
            flags.append(f"Your trunk leaned {mean('lean'):.0f} deg to one side{many}.")
        if (by_key["timing"] or 0) >= 40:
            flags.append(f"Your {lead} foot landed {gap:.0f} ms first{many}." if lead
                         else f"Your feet landed {gap:.0f} ms apart{many}, not always the same one first.")
        if (by_key["wobble"] or 0) >= 40:
            flags.append("Your knee shook side to side after landing.")
        return flags or [f"Soft, even landing{'s' if len(good) > 1 else ''}."]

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

