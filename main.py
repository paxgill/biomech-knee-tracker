"""Run with: python main.py   (python main.py --help for everything else)"""

import argparse
import os
import sys
import tempfile
import webbrowser
from datetime import datetime, timedelta

from screener.geometry import DEFAULT_LEG_CM
from screener.stations import build_stations, by_slug

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_{0}/float16/latest/pose_landmarker_{0}.task")


def parse_args(argv=None):
    slugs = list(by_slug())
    p = argparse.ArgumentParser(description="Movement screener. With no options it runs the guided webcam session.",
                                epilog="Tests: " + ", ".join(slugs))
    p.add_argument("--only", nargs="+", metavar="TEST", choices=slugs, help="run just these tests")
    p.add_argument("--camera", type=int, default=0, metavar="N", help="which camera (0 is the default one)")
    p.add_argument("--model", metavar="NAME",
                   help="lite (included, the default), full or heavy (separate downloads, slower), or a path to a "
                        ".task file. If full is too slow on this computer, the session changes to lite")
    p.add_argument("--mirrored", action="store_true", help="the camera or video is already mirrored (selfie style)")
    p.add_argument("--hands-free", action="store_true", help="tests start by themselves once you're in view")
    p.add_argument("--ready-seconds", type=float, default=5.0, metavar="S", help="time to get in place after SPACE")
    p.add_argument("--leg-cm", type=float, default=DEFAULT_LEG_CM, metavar="CM",
                   help="hip to ankle length, for the centimetre estimates (default 85)")
    p.add_argument("--mute", action="store_true", help="no beeps")
    p.add_argument("--video", action="append", metavar="FILE", help="score a video. Repeat with --station for several")
    p.add_argument("--station", action="append", metavar="TEST", choices=slugs, help="which test each --video shows")
    p.add_argument("--batch", metavar="FOLDER", help="score a folder of videos named after their test")
    p.add_argument("--calibration", metavar="FILE", help="a video of you standing still, filmed from the same spot")
    p.add_argument("--fps", type=float, metavar="N", help="real filming rate, for slow-motion clips")
    p.add_argument("--demo", action="store_true", help="watch a simulated person do every test")
    p.add_argument("--demo-speed", type=float, default=2.0, metavar="X", help="demo speed (default 2)")
    p.add_argument("--headless", action="store_true", help="demo without a window, just the report")
    p.add_argument("--history", action="store_true", help="list past sessions and what changed")
    p.add_argument("--out", default=os.path.join(HERE, "sessions"), metavar="FOLDER", help="where sessions are saved")
    p.add_argument("--no-open", action="store_true", help="don't open the report when done")
    args = p.parse_args(argv)
    if len(args.video or []) != len(args.station or []):
        p.error("give one --station for each --video")
    if len(set(args.station or [])) != len(args.station or []):
        p.error("each test can only be given once")
    if args.video and args.batch:
        p.error("use --video or --batch, not both")
    if not 40 <= args.leg_cm <= 130:
        p.error("--leg-cm should be between 40 and 130")
    if args.fps is not None and args.fps <= 0:
        p.error("--fps should be more than 0")
    if args.demo_speed <= 0 or args.ready_seconds < 0:
        p.error("speeds and times can't be negative")
    return args


def find_model(name):
    """Path of a model, or None after explaining how to get it"""
    from screener.detector import MODEL_PATH
    if name in (None, "lite"):
        path = MODEL_PATH
    elif name in ("full", "heavy"):
        path = os.path.join(HERE, f"pose_landmarker_{name}.task")
    else:
        path = name
    if os.path.exists(path):
        return path
    if name in ("full", "heavy"):
        print(f"Error: the {name} pose model doesn't come with the app. The included one (lite) works without it.\n"
              f"To use {name}, download it from {MODEL_URL.format(name)}\nand save it as {path}")
    else:
        print(f"Error: pose model not found at {path}")
    return None


def finish(args, results, tracks, meta, baseline=None, past=None):
    from screener.output import save_session
    def save(root):
        return save_session(root, results, tracks, meta, baseline, old_folder=HERE, past=past)

    try:
        folder = save(args.out)
    except OSError as error:
        # don't throw a finished session away over a full disk or a locked folder
        spare = tempfile.mkdtemp(prefix="movement_screener_")
        print(f"Couldn't save to {args.out} ({error.strerror}). Saving to {spare} instead.")
        folder = save(spare)
    report = os.path.join(folder, "report.html")
    print(f"Report: {report}")
    if not args.no_open and not args.headless:
        webbrowser.open("file://" + os.path.abspath(report))
    return 0


def can_save(folder):
    """Checks the output folder before you spend ten minutes jumping"""
    try:
        os.makedirs(folder, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            return True
    except OSError as error:
        print(f"Error: can't save to {folder} ({error.strerror}). Pick another folder with --out.")
        return False


def pick_stations(args):
    return [s for s in build_stations() if not args.only or s.slug in args.only]


def run_camera(args):
    from screener.detector import PoseDetector
    from screener.live import LivePipeline
    from screener.person import OnePerson
    from screener.session import Session
    from screener.sound import Beeper
    from screener.sources import CameraSource
    from screener.ui import Window
    model = find_model(args.model)
    if not model:
        return 1
    source = CameraSource.open(args.camera, args.mirrored)
    if source is None:
        print(f"Error: couldn't open camera {args.camera}. Is it plugged in, or used by another app?\n"
              "Try --camera 1, or see it without a camera: python main.py --demo")
        return 1
    screen = None
    try:
        screen = Window()
        with PoseDetector(model, faster_path=find_model("lite") if args.model == "full" else None) as detector:
            live = LivePipeline(source, OnePerson(detector))
            try:
                session = Session(pick_stations(args), live, live, screen, beeper=Beeper(not args.mute),
                                  hands_free=args.hands_free, ready_s=args.ready_seconds, leg_cm=args.leg_cm)
                keep = session.run()
            finally:
                live.close()        # before the model closes, its thread may still be using it
    finally:
        source.close()
        if screen:
            screen.close()
    if not keep:
        print("Nothing saved.")
        return 1 if session.stopped and session.stopped != "quit" else 0
    note = "" if session.stopped is None else ("Stopped early." if session.stopped == "quit" else session.stopped)
    return finish(args, session.results, session.tracks,
                  {"when": session.started, "source": "camera", "side_check": session.side_check,
                   "leg_cm": args.leg_cm, "note": note}, session.baseline)


def run_videos(args):
    from screener.detector import PoseDetector
    from screener.offline import match_batch, score_clip, standing_baseline, track_video
    calibration = args.calibration
    if args.batch:
        if not os.path.isdir(args.batch):
            print(f"Error: no folder at {args.batch}")
            return 1
        clips, found, unknown = match_batch(args.batch, list(by_slug()))
        calibration = calibration or found
        for name in unknown:
            print(f"Not used: {name} (the name doesn't start with a test, or that test already has a video)")
        missing = [s for s in by_slug() if s not in clips]
        if missing:
            print("No video for: " + ", ".join(missing) + ". Those stay not measured.")
        if not clips:
            print("Nothing to score. Name the files after the tests, like deep_squat.mp4 or single_leg_squat_l.mov.")
            return 1
    else:
        clips = dict(zip(args.station, args.video))
    for path in list(clips.values()) + ([calibration] if calibration else []):
        if not os.path.isfile(path):
            print(f"Error: no video at {path}")
            return 1
    model = find_model(args.model)
    if not model:
        return 1

    options = {"mirrored": args.mirrored, "fps": args.fps,
               "progress": lambda n: print(f"  {n} frames", end="\r", flush=True)}
    results, tracks, baseline = {}, {}, None
    with PoseDetector(model) as detector:
        if calibration:
            print(f"Calibrating from {calibration}")
            try:
                baseline, note = standing_baseline(track_video(calibration, detector, **options), args.leg_cm)
            except ValueError as error:
                print(f"Error: {error}")
                return 1
            if note:
                print("Calibration video: " + note)
        for slug, station in by_slug().items():
            if slug not in clips:
                continue
            print(f"Scoring {station.name}: {clips[slug]}")
            try:
                results[slug], tracks[slug], _ = score_clip(clips[slug], station, detector, baseline,
                                                            args.leg_cm, **options)
            except ValueError as error:
                # one broken file shouldn't cost you the others
                print(f"Error: {error}. {station.name} stays not measured.")
                continue
            for flag in results[slug]["flags"]:
                print(f"  - {flag}")
    if not results:
        return 1
    return finish(args, results, tracks, {"when": datetime.now(), "source": "video", "side_check": "not checked",
                                          "leg_cm": args.leg_cm}, baseline)


def demo_past(now):
    """Two earlier made-up sessions, so the demo report can show changes"""
    from screener import SCORING_VERSION
    from screener.geometry import make_baseline
    from screener.scoring import build_profile
    from screener.synth import Figure, Person, record
    past = []
    for days, person in ((21, Person(knee_in_l=27, knee_in_r=8, hip_drop_cm=4.5, lean_deg=9, hop_l_cm=13,
                                     hop_r_cm=9, sway_cm=1.3)),
                         (9, Person(knee_in_l=24, knee_in_r=6, hip_drop_cm=4.2, lean_deg=8, hop_l_cm=14,
                                    hop_r_cm=9.5, sway_cm=1.1))):
        figure = Figure(person)
        baseline = make_baseline(record(figure, noise_px=1, seed=days))
        results = [s.score(record(figure, s, noise_px=1, seed=days), baseline) for s in build_stations()]
        profile = build_profile(results)
        past.append({"when": now - timedelta(days=days), "version": SCORING_VERSION, "source": "demo", "path": "",
                     "overall": profile["composite"], "sides": profile["sides"],
                     "metrics": {m["key"]: m["score"] for m in profile["metrics"]}})
    return past


def run_demo(args):
    from screener.session import Session
    from screener.sources import DemoSource
    from screener.synth import Person
    from screener.ui import NoWindow, Window
    person = Person(knee_in_l=14, knee_in_r=6, hip_drop_cm=3.6, lean_deg=8, foot_gap_ms=80, hop_l_cm=14,
                    hop_r_cm=10, sway_cm=1.0, arm_up_r=0.94, tuck_slip=8)
    screen = NoWindow()
    if not args.headless:
        try:
            screen = Window()
        except Exception:
            print("No display here, so the demo runs without a window.")
            args.headless = True
    source = DemoSource(person, speed=None if args.headless else args.demo_speed, draw=not args.headless)
    print("Demo: a simulated person does every test. Nothing here is real data.")
    session = Session(pick_stations(args), source, source, screen, hands_free=True, ready_s=3.0, leg_cm=args.leg_cm)
    try:
        keep = session.run()
    finally:
        screen.close()
    if not keep:
        print("Nothing saved.")
        return 0
    return finish(args, session.results, session.tracks,
                  {"when": session.started, "source": "demo", "side_check": session.side_check,
                   "leg_cm": args.leg_cm}, session.baseline, past=demo_past(session.started))


def main(argv=None):
    args = parse_args(argv)
    if args.history:
        from screener.history import load_sessions, print_history
        print_history(load_sessions(args.out, HERE))
        return 0
    if not can_save(args.out):
        return 1
    from screener.detector import ModelError
    try:
        if args.video or args.batch:
            return run_videos(args)
        return run_demo(args) if args.demo else run_camera(args)
    except ModelError as error:
        print(f"Error: {error}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
