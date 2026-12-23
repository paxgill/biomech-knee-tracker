import csv
import json
import re
from datetime import datetime, timedelta

import pytest

from helpers import SLUGS, run
from screener import SCORING_VERSION
from screener.geometry import make_baseline
from screener.history import compare, judge, load_sessions, print_history
from screener.output import save_session
from screener.stations import by_slug
from screener.synth import Figure, Person, record

NOW = datetime(2026, 5, 1, 9, 30)


def save(root, person=None, when=NOW, slugs=SLUGS, source="camera", **options):
    figure = Figure(person or Person())
    baseline = make_baseline(record(figure))
    tracks = {s: record(figure, by_slug()[s], noise_px=0.5) for s in slugs}
    results = {s: by_slug()[s].score(t, baseline) for s, t in tracks.items()}
    meta = {"when": when, "source": source, "side_check": "confirmed", "leg_cm": 85.0}
    return save_session(str(root), results, tracks, meta, baseline, log=lambda *a: None, **options)


def test_report_is_self_contained_and_careful(tmp_path):
    with open(save(tmp_path, Person(knee_in_l=22)) + "/report.html", encoding="utf-8") as handle:
        page = handle.read()
    assert not re.search(r"""(src|href)=["']?https?:|url\(["']?http|@import""", page)
    assert "nan" not in re.sub(r"base64,[^)]*", "", page).lower().replace("finance", "").split()
    text = re.sub(r"<style>.*?</style>|<script>.*?</script>|<[^>]+>", " ", page, flags=re.S)
    assert "high risk" not in text.lower() and "doesn't predict injury" in text.replace("&#x27;", "'")
    assert "Your left knee moved inward" in text


def test_skipped_tests_show_as_not_measured(tmp_path):
    folder = save(tmp_path, slugs=["overhead_reach"])
    with open(folder + "/profile.csv", encoding="utf-8") as handle:
        rows = {r["metric_name"]: r for r in csv.DictReader(handle)}
    assert rows["Knee moving inward"]["normalized_score"] == ""
    assert rows["Knee moving inward"]["band"] == "Not measured"
    assert "No overall score" in open(folder + "/report.html", encoding="utf-8").read()


def test_report_survives_a_session_where_nothing_worked(tmp_path):
    figure = Figure()
    tracks = {s: record(figure, by_slug()[s]) for s in SLUGS}
    for t in tracks.values():
        t.vis[:] = 0
    results = {s: by_slug()[s].score(t, None) for s, t in tracks.items()}
    folder = save_session(str(tmp_path), results, tracks,
                          {"when": NOW, "source": "video", "side_check": "not checked", "leg_cm": 85.0},
                          log=lambda *a: None)
    assert "Nothing could be measured" in open(folder + "/report.html", encoding="utf-8").read()


def test_same_second_never_overwrites(tmp_path):
    assert save(tmp_path, slugs=["overhead_reach"]) != save(tmp_path, slugs=["overhead_reach"])


def test_history_separates_real_change_from_noise(tmp_path):
    slugs = ["single_leg_squat_l"]
    for days, knee in ((30, 22), (20, 20), (10, 21)):
        save(tmp_path, Person(knee_in_l=knee), NOW - timedelta(days=days), slugs)
    save(tmp_path, Person(knee_in_l=5), NOW, slugs)
    sessions = load_sessions(str(tmp_path))
    assert [s["when"] for s in sessions] == sorted(s["when"] for s in sessions) and len(sessions) == 4
    row = compare(sessions[-1], sessions[:-1])[0]
    assert row["real"] and row["verdict"] == "less inward" and not row["worse"]
    row = compare(sessions[-2], sessions[:-2])[0]
    assert not row["real"] and row["verdict"] == "Within normal noise"


def test_judge_uses_your_own_scatter_when_it_is_bigger():
    assert judge(20, [10, 11, 10, 11], 8)["real"]
    assert not judge(20, [0, 20, 5, 18], 8)["real"]
    assert judge(20, [], 8)["verdict"] == "First time"
    assert judge(None, [1], 8) is None


def test_old_sessions_are_listed_but_not_compared(tmp_path, capsys):
    old = tmp_path / "old"
    old.mkdir()
    (old / "session_20260101_101500_profile.csv").write_text(
        "metric_name,raw_value,normalized_score,band,source_stations,capture_quality\n"
        "Knee valgus,40.0,40.0,Caution,Jump Landing,good\nPower LSI,,,Not tested,,n/a\n"
        "COMPOSITE,33.0,33.0,Caution,all tested metrics,\n")
    (old / "session_broken_profile.csv").write_text("nonsense")
    root = tmp_path / "sessions"
    folder = save(root, old_folder=str(old))
    sessions = load_sessions(str(root), str(old))
    assert [s["version"] for s in sessions] == [1, SCORING_VERSION]
    assert sessions[0]["metrics"] == {"knee_valgus": 40.0, "power_lsi": None}
    assert "different rules" in open(folder + "/report.html", encoding="utf-8").read()
    print_history(sessions)
    assert "older scoring rules" in capsys.readouterr().out


def test_damaged_session_is_skipped_and_demo_stays_out(tmp_path):
    save(tmp_path, slugs=["overhead_reach"], source="demo")
    bad = tmp_path / "20260101_000000"
    bad.mkdir()
    (bad / "session.json").write_text("{broken")
    assert load_sessions(str(tmp_path)) == []
    assert len(load_sessions(str(tmp_path), demo=True)) == 1


def test_csv_leaves_unseen_joints_empty(tmp_path):
    figure = Figure()
    track = record(figure, by_slug()["overhead_reach"])
    track.vis[5] = 0
    results = {"overhead_reach": by_slug()["overhead_reach"].score(track, make_baseline(record(figure)))}
    folder = save_session(str(tmp_path), results, {"overhead_reach": track},
                          {"when": NOW, "source": "camera", "side_check": "confirmed", "leg_cm": 85.0},
                          log=lambda *a: None)
    with open(folder + "/overhead_reach.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[5]["left_FPPA"] == "" and float(rows[6]["left_FPPA"]) == pytest.approx(0, abs=1)
    assert rows[0]["phase"] == "overhead" and rows[-1]["phase"] == "right"
    assert json.load(open(folder + "/session.json"))["version"] == SCORING_VERSION
