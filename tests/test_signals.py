import numpy as np
import pytest

from screener.geometry import L_KNEE, L_WRIST
from screener.signals import (OneEuro, bumps, clean, ellipse_area, gate, held, high, lowpass, median,
                              still_level, touchdown)
from screener.synth import Figure, record


@pytest.mark.parametrize("rate", [30, 60, 120])
def test_lowpass_keeps_slow_and_removes_fast_without_delay(rate):
    t = np.arange(0, 6, 1 / rate)
    slow = np.sin(2 * np.pi * 0.5 * t)
    out = lowpass(slow + 0.5 * np.sin(2 * np.pi * 13 * t), 4, rate)
    middle = slice(rate, -rate)
    assert np.abs(out - slow)[middle].max() < 0.03


def test_lowpass_cutoff_is_about_half_power():
    t = np.arange(0, 20, 1 / 100)
    out = lowpass(np.sin(2 * np.pi * 6 * t), 6, 100)[500:-500]
    assert np.std(out) * np.sqrt(2) == pytest.approx(0.707, abs=0.03)


def test_gate_hides_unseen_and_out_of_picture_joints():
    track = record(Figure(), seconds=1)
    track.vis[:, L_KNEE] = 0.2
    track.xy[:, L_WRIST, 0] = 5000
    seen = gate(track).xy
    assert np.isnan(seen[:, L_KNEE]).all() and np.isnan(seen[:, L_WRIST]).all()


def test_short_gaps_are_bridged_and_long_ones_stay_missing():
    track = record(Figure(), seconds=4)
    track.vis[30:33] = 0        # 0.1 s
    track.vis[60:90] = 0        # 1 s
    out = clean(track, 6)
    knee = np.isfinite(out.xy[:, L_KNEE, 0])
    assert knee[(out.t > 0.9) & (out.t < 1.2)].all()
    assert not knee[(out.t > 2.1) & (out.t < 2.9)].any()


def test_uneven_timing_is_resampled_and_real_rate_kept():
    track = record(Figure(), fps=20, seconds=4)
    track.t = np.sort(track.t + np.random.default_rng(0).uniform(0, 0.02, len(track.t)))
    out = clean(track, 6)
    assert np.allclose(np.diff(out.t), 1 / 30)
    assert out.fps == pytest.approx(20, abs=0.5)


def test_robust_statistics_ignore_one_wild_frame_and_missing_values():
    values = [1.0] * 50 + [900.0, np.nan]
    assert median(values) == 1 and high(values) == 1
    assert median([np.nan]) is None and high([]) is None


def test_held_needs_the_value_to_last():
    t = np.arange(0, 2, 0.05)
    x = np.zeros(len(t))
    x[5] = 10
    x[20:30] = 4
    assert held(t, x) == 4


def test_bumps_ignores_an_unfinished_rep():
    t = np.arange(0, 3, 0.1)
    x = np.array([0] * 5 + [2] * 5 + [0] * 5 + [2] * 15, float)
    assert len(bumps(t, x, 1, 0.5)) == 1


def test_touchdown_is_found_between_frames():
    for fps in (30, 60, 240):
        t = np.arange(0, 1, 1 / fps)
        landing = 0.517
        y = np.where(t < landing, 400 - 200 * (landing - t), 400.0)
        assert touchdown(t, y, 0, len(t) - 1) == pytest.approx(landing, abs=1 / fps)


def test_still_level_picks_the_calm_part():
    t = np.arange(0, 3, 1 / 30)
    y = np.where(t < 1, 100.0, 100 + 50 * np.sin(8 * t))
    assert still_level(t, y, tolerance=2) == 100


def test_ellipse_area_matches_a_known_spread():
    pts = np.random.default_rng(1).normal(0, [2, 3], (20000, 2))
    assert ellipse_area(pts) == pytest.approx(np.pi * 5.991 * 6, rel=0.03)


def test_one_euro_calms_jitter_but_follows_movement():
    rng, f = np.random.default_rng(2), OneEuro()
    still = [f(np.array([100 + rng.normal(0, 2)]), i / 30)[0] for i in range(90)]
    assert np.std(still[30:]) < 1.0
    moved = [f(np.array([100 + 600 * i / 30]), 3 + i / 30)[0] for i in range(30)]
    assert abs(moved[-1] - (100 + 600 * 29 / 30)) < 60
