"""A second person in the picture must never be measured instead of you"""

import time

import numpy as np
import pytest

from helpers import part, run
from screener import ui
from screener.geometry import make_baseline
from screener.person import MOVED, OTHER, OnePerson
from screener.session import ALERTS, Recorder, Session, alert_of
from screener.sources import DemoSource
from screener.stations import by_slug
from screener.synth import Figure, record


class Room:
    """Pretends to be the pose model. `you` and `them` are x offsets, None = not in the picture.
    Like the real one it stays with the body it has, and takes any other one when that's gone."""
    knee_delay = 0.0

    def __init__(self):
        self.body, self.you, self.them, self.following, self.restarts = Figure().stand(), 0.0, None, "you", 0

    def restart(self):
        self.restarts, self.following = self.restarts + 1, None

    def _visible(self, frame):
        inside = {"you": self.you, "them": self.them}
        return {who: x for who, x in inside.items() if x is not None and frame[0, int(np.clip(640 + x, 0, 1279)), 0] != 128}

    def detect(self, frame, t):
        seen = self._visible(frame)
        if self.following not in seen:
            self.following = next(iter(seen), None) if self.following else max(seen, default=None)
        if not seen:
            return None
        return self.body + [seen[self.following], 0], np.ones(33), 0.0

    def somebody_else(self, frame):
        seen = self._visible(frame)
        return self.body + [next(iter(seen.values())), 0] if seen else None


PICTURE = np.zeros((720, 1280, 3), np.uint8)


def watch(change, seconds=8.0, lock=True):
    """[(t, found)] while change(room, t) moves people about"""
    room = Room()
    one = OnePerson(room, background=False)
    out = []
    for t in np.arange(0, seconds, 1 / 30):
        change(room, t)
        out.append((t, one.detect(PICTURE, t)))
        if lock and len(out) == 1:
            one.lock()
    return out, room


def test_alone_nothing_changes():
    out, room = watch(lambda r, t: None)
    assert all(alert_of(f) is None and np.isfinite(f[0]).all() for _, f in out) and not room.restarts


def test_someone_taking_your_place_is_not_followed():
    def swap(room, t):
        room.you, room.them = (0.0, None) if t < 3 or t > 5 else (None, 400.0)
    out, _ = watch(swap)
    assert all(alert_of(f) == MOVED and np.isnan(f[0]).all() for t, f in out if 3.1 < t < 4.9)
    assert np.isfinite(out[-1][1][0]).all() and alert_of(out[-1][1]) is None     # you came back


def test_a_second_person_stops_the_measuring_until_they_leave():
    def visit(room, t):
        room.them = 300.0 if 2.5 < t < 5 else None
    out, _ = watch(visit)
    recorder = Recorder()
    for t, found in out:
        recorder.add(t, found)
    track = recorder.track((1280, 720))
    missing = np.isnan(track.xy[:, 0, 0])
    assert missing[(track.t > 2.5) & (track.t < 5)].all()       # from before it was noticed, too
    assert not missing[track.t < 1.9].any() and not missing[track.t > 6].any()
    assert 2.4 < track.interrupted < 4.2


def test_someone_far_behind_you_is_no_trouble():
    class Far(Room):
        def somebody_else(self, frame):
            return self.body * 0.3
    one = OnePerson(Far(), background=False)
    assert all(alert_of(one.detect(PICTURE, t)) is None for t in np.arange(0, 3, 0.1))


def test_the_look_around_does_not_hold_up_the_picture():
    class Slow(Room):
        def somebody_else(self, frame):
            time.sleep(0.3)
    one = OnePerson(Slow())
    began = time.monotonic()
    for t in np.arange(0, 1, 1 / 30):
        one.detect(PICTURE, t)
    assert time.monotonic() - began < 0.25
    one.close()


@pytest.mark.parametrize("slug", ["landing", "deep_squat", "balance_hop_l"])
def test_the_result_says_so(slug):
    def visited(share):
        def change(track):
            bad = track.t > (1 - share) * track.t[-1]
            track.xy[bad], track.vis[bad] = np.nan, 0
            track.interrupted = float(bad.sum() / 30)
        return run(slug, change=change)
    some, most = visited(0.2), visited(0.7)
    assert some["quality"] != "good" and "Someone else" in some["quality_notes"][0]
    assert most["total"] is None and "Someone else" in most["flags"][0]


def test_the_session_waits_and_tells_you():
    class Visited(DemoSource):
        def detect(self, frame, t):
            found = super().detect(frame, t)
            if self.scene[0] == "deep_squat" and 5 < self.t - self.began < 9:
                return np.full((33, 2), np.nan), np.zeros(33), float("nan"), OTHER, self.began + 5
            return found
    source, hints = Visited(draw=False), []

    class Screen(ui.NoWindow):
        def show(self, screen, *args, **options):
            hints.append(options.get("hint"))
    s = Session([by_slug()["deep_squat"]], source, source, Screen(), hands_free=True, ready_s=0.5, log=lambda *a: None)
    assert s.run() and ALERTS[OTHER] in hints
    result = s.results["deep_squat"]
    assert result["seconds"] == pytest.approx(26, abs=0.5) and "Someone else" in " ".join(result["quality_notes"])


def test_three_landings_are_averaged_and_a_lost_one_is_left_out():
    figure, station = Figure(), by_slug()["landing"]
    base = make_baseline(record(figure))
    whole = run("landing")
    assert whole["reps"] == 3 and whole["quality"] == "good" and len(whole["extra"]["landings"]) == 3
    # each landing its own knee angle, and the score takes the average
    tracks = [record(Figure(type(figure.person)(knee_in_l=a)), station) for a in (6, 12, 24)]
    track = tracks[0]
    for i, other in enumerate(tracks[1:], 1):
        later = track.t > 1.5 + 3.8 * i - 0.8
        track.xy[later] = other.xy[later]
    result = station.score(track, base)
    each = [r["knee_in_L"] for r in result["extra"]["landings"]]
    assert each == pytest.approx([6, 12, 24], abs=2) and part(result, "knee_in")["value"] == pytest.approx(np.mean(each))
    # nobody seen during the second one
    gone = (track.t > 5.9) & (track.t < 6.3)
    track.xy[gone], track.vis[gone] = np.nan, 0
    result = station.score(track, base)
    assert result["total"] is not None and result["quality"] == "partial" and result["reps"] == 2
    one = station.score(track.between(0, 4.5), base)
    assert one["reps"] == 1 and "1 landing counted, 3" in " ".join(one["quality_notes"])


def test_a_single_bad_landing_is_not_hidden_by_the_average():
    station, base = by_slug()["landing"], make_baseline(record(Figure()))
    from screener.synth import Person
    track, bad = record(Figure(), station), record(Figure(Person(knee_in_l=22)), station)
    later = track.t > 1.5 + 7.6 - 0.8
    track.xy[later] = bad.xy[later]
    result = station.score(track, base)
    assert part(result, "knee_in")["score"] < 30 and "in landing 3, but not on average" in " ".join(result["flags"])


def test_a_long_gap_does_not_change_how_the_other_landings_are_read():
    station, base, track = by_slug()["landing"], make_baseline(record(Figure())), record(Figure(), by_slug()["landing"], fps=60)
    whole = station.score(track, base)["extra"]["landings"]
    gone = (track.t > 5) & (track.t < 7.5)
    track.xy[gone], track.vis[gone] = np.nan, 0
    left = station.score(track, base)["extra"]["landings"]
    assert [r["at"] for r in left] == [whole[0]["at"], whole[2]["at"]]
