import numpy as np
import pytest

from screener.geometry import (L_ANK, L_HIP, L_KNEE, L_SH, R_HIP, R_SH, kinematics, make_baseline,
                               medial_directions, signed_fppa)
from screener.synth import Figure, Person, record


@pytest.mark.parametrize("medial", [-1, 1])
def test_sign_in_out_and_straight(medial):
    hip, ankle = np.array([100.0, 0.0]), np.array([100.0, 200.0])
    assert signed_fppa(hip, np.array([100.0 + 10 * medial, 100.0]), ankle, medial) == pytest.approx(11.42, abs=0.01)
    assert signed_fppa(hip, np.array([100.0 - 10 * medial, 100.0]), ankle, medial) == pytest.approx(-11.42, abs=0.01)
    assert signed_fppa(hip, np.array([100.0, 100.0]), ankle, medial) == pytest.approx(0, abs=1e-6)


def test_straight_but_slanted_leg_is_zero():
    assert abs(signed_fppa(np.array([0.0, 0]), np.array([30.0, 100]), np.array([60.0, 200]), 1)) < 1e-6


@pytest.mark.parametrize("left,right", [(12, -7), (-15, 20), (0, 9)])
def test_each_leg_gets_its_own_angle(left, right):
    p = Figure()._pose(knee_l=left, knee_r=right)[None]
    k = kinematics(p)
    assert k["fppa_L"][0] == pytest.approx(left, abs=0.01)
    assert k["fppa_R"][0] == pytest.approx(right, abs=0.01)


def test_sign_survives_a_mirrored_picture_with_correct_labels():
    p = Figure()._pose(knee_l=12, knee_r=-7)[None]
    p[..., 0] = 1280 - p[..., 0]
    k = kinematics(p)
    assert k["fppa_L"][0] == pytest.approx(12, abs=0.01)
    assert k["fppa_R"][0] == pytest.approx(-7, abs=0.01)
    assert medial_directions(p)[0][0] == 1


def test_lean_is_positive_toward_your_own_left():
    assert kinematics(Figure()._pose(lean=8)[None])["trunk_lean"][0] == pytest.approx(8, abs=0.01)


def test_knee_angle_is_missing_when_thigh_points_at_camera_or_side_on():
    p = Figure()._pose()[None]
    full = np.linalg.norm(p[0, L_HIP] - p[0, L_KNEE])
    short = p.copy()
    short[0, L_KNEE] = short[0, L_HIP] + [0, 0.2 * full]
    assert np.isnan(kinematics(short, thigh_px=full)["fppa_L"][0])
    side = p.copy()
    side[0, L_HIP, 0] = side[0, R_HIP, 0] + 2
    assert np.isnan(kinematics(side, leg_px=2 * full)["fppa_L"][0])


def test_baseline_needs_a_visible_body():
    track = record(Figure())
    assert make_baseline(track).leg == pytest.approx(0.36 * 720, rel=0.02)
    track.xy[:, L_ANK] = np.nan
    assert make_baseline(track) is None


def test_person_faces_the_camera_in_a_raw_picture():
    p = Figure(Person()).stand()
    assert p[L_SH, 0] > p[R_SH, 0]
