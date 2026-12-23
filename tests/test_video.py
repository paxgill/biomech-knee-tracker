"""Video files, plus the real pose model on a real photo"""

import shutil
import cv2
import numpy as np
import pytest

import main
from screener.detector import PoseDetector
from screener.geometry import L_SH, R_SH
from screener.offline import match_batch, score_clip, standing_baseline, track_video
from screener.sources import video_frames
from screener.stations import by_slug
from screener.synth import Figure, Person, draw_figure, record


def write(path, frames, fps=30):
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not out.isOpened():
        pytest.skip("this OpenCV build can't write mp4")
    for f in frames:
        out.write(f)
    out.release()
    return str(path)


class Replay:
    """Pretend detector that knows where the simulated joints are in each frame"""

    def __init__(self, track):
        self.track, self.i, self.times = track, 0, []

    def restart(self):
        self.i = 0

    def detect(self, frame, t):
        self.times.append(t)
        self.i += 1
        return self.track.xy[self.i - 1], self.track.vis[self.i - 1]


def clip(tmp_path, slug, person, lead_in=2.0, fps=30):
    figure = Figure(person, 320, 240)
    track = record(figure, by_slug()[slug], lead_in=lead_in, fps=fps, noise_px=0.2)
    return write(tmp_path / f"{slug}.mp4", [draw_figure(p, 320, 240) for p in track.xy], fps), Replay(track)


@pytest.mark.parametrize("slug", list(by_slug()))
def test_every_test_can_be_scored_from_a_file(tmp_path, slug):
    path, detector = clip(tmp_path, slug, Person(knee_in_l=16, knee_in_r=16))
    result, track, baseline = score_clip(path, by_slug()[slug], detector)
    assert result["total"] is not None and result["quality"] == "good", (result["quality_notes"], result["flags"])
    if slug.startswith("balance"):
        assert len(result["extra"]["hop_rises_norm"]) == 3
    assert np.all(np.diff(detector.times) > 0)
    assert track.fps == pytest.approx(30, abs=0.5)


def test_no_standing_moment_is_noted(tmp_path):
    # squatting from the first frame to the last, with no pause between reps
    figure, station = Figure(Person(knee_in_l=16), 320, 240), by_slug()["deep_squat"]
    track = record(figure, station)
    track.xy = np.array([figure.squats(1.2 + (i / 30) % 2.6) for i in range(len(track))])
    path = write(tmp_path / "a.mp4", [np.zeros((240, 320, 3), np.uint8)] * len(track))
    result, _, _ = score_clip(path, station, Replay(track))
    assert result["quality"] == "partial"
    assert "Stand still for 2 seconds" in result["quality_notes"][-1]
    assert result["extra"]["knee_in_L"] == pytest.approx(16, abs=4)


def test_slow_motion_rate_can_be_given(tmp_path):
    path = write(tmp_path / "a.mp4", [np.zeros((48, 64, 3), np.uint8)] * 24, 30)
    times = [t for _, t in video_frames(path, fps=240)]
    assert times[-1] == pytest.approx(23 / 240, abs=1e-3)


def test_unreadable_video_is_a_clear_error(tmp_path, capsys):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    assert main.main(["--video", str(bad), "--station", "deep_squat", "--no-open", "--out", str(tmp_path / "o")]) == 1
    assert "Couldn't open video" in capsys.readouterr().out
    assert main.main(["--video", "nope.mp4", "--station", "deep_squat"]) == 1


def test_batch_names(tmp_path):
    for name in ("landing.mp4", "Single_Leg_Squat_L_monday.MOV", "calibration.mp4", "cat.mp4", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    found, calibration, unknown = match_batch(str(tmp_path), list(by_slug()))
    assert set(found) == {"landing", "single_leg_squat_l"}
    assert calibration.endswith("calibration.mp4") and unknown == ["cat.mp4"]


def test_baseline_from_a_clip_ignores_the_movement():
    figure = Figure(Person(knee_in_l=16))
    baseline, note = standing_baseline(record(figure, by_slug()["deep_squat"], lead_in=1.5))
    assert note is None and abs(baseline.fppa["L"]) < 1


# The real model

@pytest.fixture(scope="module")
def portrait():
    data = pytest.importorskip("skimage.data", reason="needs scikit-image for its NASA portrait")
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)


@pytest.fixture(scope="module")
def detector():
    with PoseDetector() as d:
        yield d


def test_model_gets_left_right_from_raw_pictures_only(portrait, detector):
    """She faces the camera, so her left shoulder is on the right of the raw picture.

    Mirroring moves it to the left of the picture, but the model still calls
    whatever is on the right "left". That's why detection uses the raw frame.
    """
    detector.restart()
    raw = detector.detect(portrait, 0.0)[0]
    detector.restart()
    mirrored = detector.detect(cv2.flip(portrait, 1), 0.0)[0]
    assert raw[L_SH, 0] > raw[R_SH, 0]
    assert mirrored[L_SH, 0] > mirrored[R_SH, 0]
    back = portrait.shape[1] - mirrored[L_SH, 0]
    assert abs(back - raw[R_SH, 0]) < abs(back - raw[L_SH, 0])      # her "left" is now her right


def test_portrait_without_legs_is_not_measured(portrait, tmp_path):
    path = write(tmp_path / "deep_squat.mp4", [portrait] * 45)
    out = tmp_path / "out"
    assert main.main(["--video", path, "--station", "deep_squat", "--no-open", "--out", str(out)]) == 0
    page = (next(out.iterdir()) / "report.html").read_text(encoding="utf-8")
    assert "Nothing could be measured" in page


def test_empty_picture_finds_nobody(detector):
    detector.restart()
    assert detector.detect(np.zeros((240, 320, 3), np.uint8), 0.0) is None


def test_real_model_over_a_file_keeps_time(portrait, detector, tmp_path):
    track = track_video(write(tmp_path / "v.mp4", [portrait] * 20), detector)
    assert len(track) == 20 and track.vis[:, L_SH].min() > 0.5


def test_changing_to_the_lighter_model_keeps_tracking(portrait, tmp_path):
    from screener.detector import MODEL_PATH
    first = shutil.copy(MODEL_PATH, tmp_path / "another.task")
    with PoseDetector(first, faster_path=MODEL_PATH) as d:
        before = d.detect(portrait, 0.0)
        assert d.go_faster() and not d.go_faster() and d.model_path == MODEL_PATH
        after = d.detect(portrait, 0.1)
    assert np.abs(before[0][L_SH] - after[0][L_SH]).max() < 40
