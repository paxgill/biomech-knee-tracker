"""Station 5 - Balance + hop: single-leg balance hold then max hops, per leg.

Per-leg this yields a sway-based balance score and a best hop height. The
left/right hop heights are combined into a Limb Symmetry Index by the session
aggregator, not here.
"""

import numpy as np

from stations.base import Station
from stations.common import (run_capture, measure_landmarks, draw_seconds_left,
                             smooth_series, baseline_value, find_jump_cycles,
                             sway_path_length, sway_ellipse_area)
from scoring import (saturate, to_cm, ASSUMED_LEG_LENGTH_CM,
                     SAT_SWAY_PATH_CM, SAT_SWAY_AREA_CM2)

BALANCE_SECONDS = 15.0
HOP_SECONDS = 10.0
SMOOTH_N = 3


def _balance_score(records, baselines):
    points = [(r["hip_x"], r["hip_y"]) for r in records]
    path_cm = to_cm(sway_path_length(points), baselines)
    cm_per_px = ASSUMED_LEG_LENGTH_CM / (baselines.get("leg_length_bl") or 1.0)
    area_cm2 = sway_ellipse_area(points) * cm_per_px * cm_per_px
    path_score = saturate(path_cm, SAT_SWAY_PATH_CM)
    area_score = saturate(area_cm2, SAT_SWAY_AREA_CM2)
    return max(path_score, area_score)


def _best_hop_norm(records, baselines):
    """Best single-leg hop height as a fraction of leg length."""
    hip_y = smooth_series([r["hip_y"] for r in records], SMOOTH_N)
    start_y = baseline_value(hip_y)
    leg_px = baselines.get("leg_length_bl") or 1.0
    cycles = find_jump_cycles(hip_y, start_y, min_rise_px=0.04 * leg_px)
    rises = [(start_y - hip_y[apex]) / leg_px for _, apex, _ in cycles]
    return (max(rises) if rises else 0.0), len(cycles)


class BalanceHop(Station):
    kind = "balance_hop"

    def __init__(self, side):
        self.side = side
        leg = "LEFT" if side == "L" else "RIGHT"
        self.name = f"Balance + hop ({side})"
        self.instructions = [
            f"BALANCE + HOP - {leg} LEG",
            "",
            f"Part 1: stand on your {leg} leg, hands on hips, 15 s.",
            f"Part 2: 3 maximal vertical hops on the {leg} leg.",
            "",
            "Eyes open, look ahead, stay in frame.",
        ]

    def run(self, cap, landmarker, baselines):
        leg = "LEFT" if self.side == "L" else "RIGHT"
        balance = run_capture(
            cap, landmarker, f"STATION 5 - BALANCE ({self.side})",
            measure=measure_landmarks,
            should_stop=lambda elapsed, records: elapsed >= BALANCE_SECONDS,
            instruction=lambda elapsed, records: f"Balance on {leg} leg, hands on hips"
                                                 f"   ({max(0, int(BALANCE_SECONDS - elapsed))}s)",
        )
        if balance is None:
            return None
        hops = run_capture(
            cap, landmarker, f"STATION 5 - HOPS ({self.side})",
            measure=measure_landmarks,
            should_stop=lambda elapsed, records: elapsed >= HOP_SECONDS,
            instruction=lambda elapsed, records: f"3 max hops on {leg} leg"
                                                 f"   ({max(0, int(HOP_SECONDS - elapsed))}s)",
        )
        if hops is None:
            return None
        return {"balance": balance, "hops": hops}

    def score(self, raw_data, baselines):
        balance_records = raw_data["balance"]
        hop_records = raw_data["hops"]
        balance_score = _balance_score(balance_records, baselines) if balance_records else 100.0
        hop_norm, hop_count = _best_hop_norm(hop_records, baselines)

        drop = (float(np.mean([r["visibility"] < 0.5 for r in balance_records]))
                if balance_records else 1.0)
        if hop_count >= 3 and drop <= 0.1:
            quality = "good"
        elif hop_count >= 2:
            quality = "partial"
        else:
            quality = "poor"

        flags = []
        if balance_score > 50:
            flags.append("Poor single-leg balance (high sway)")
        if hop_norm < 0.08:
            flags.append("Low hop height")
        if not flags:
            flags.append("Good balance and hop power")

        return {
            "name": self.name, "kind": self.kind, "side": self.side,
            "total": balance_score,
            "components": [("Balance sway", balance_score, 0.6),
                          ("Hop height %", min(hop_norm * 100.0, 100.0), 0.4)],
            "flags": flags,
            "capture_quality": quality,
            "hops": hop_count,
            "domain": {"postural_control": balance_score},
            "extra": {"balance_score": balance_score, "hop_height_norm": hop_norm},
        }
