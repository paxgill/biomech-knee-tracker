# Movement screener

Uses a webcam and MediaPipe pose tracking to walk you through a set of movement tests, then shows what your knees, hips and trunk did. It looks at things like your knees moving inward when you land, and how your left side compares with your right.

It's a training aid, not a medical tool. It doesn't predict injury or diagnose anything.

## Run it

You need Python 3.10 or newer, a webcam and about 10 feet of clear space.

```bash
pip install -r requirements.txt
python main.py
```

Stand 8 to 10 feet back, facing the camera, with your whole body in the picture and room to raise your arms. For the jump, leave some floor in front of your feet in the picture too. Be the only person in view, since it follows one body and can jump to someone else. Light should be in front of you, not behind.

No camera? This plays a simulated person through every test and writes a report:

```bash
python main.py --demo
```

SPACE starts a test, S skips it, R on a result card does it again. Q quits without saving, but asks first if you've finished any tests. `--hands-free` starts each test once you're standing in view, so you don't have to walk back and forth.

## Tests

| Test | Looks at |
|---|---|
| Jump landing | Knees moving inward, trunk lean, left/right timing, knee wobble |
| Deep squat | Depth, level hips, knees, trunk lean |
| Single-leg squat (each leg) | Knee control, hip drop, steadiness |
| Tuck jumps, 10 s | Landings, level thighs, and whether form slips as you tire |
| Balance and hop (each leg) | Sway, then hop height left against right |
| Overhead reach | Wrist and shoulder level, reach height, side reach |

Results become 10 metrics from 0 to 100, where lower is steadier: under 30 "looks steady", 30 to 60 "worth watching", over 60 "work on this". Anything the camera couldn't see says "not measured" and is left out. It never counts as 0.

Averages can hide things, so the label isn't just the average. It's the worst of the average and every main measure (knees, hip drop, trunk lean). One bad knee makes the whole test "work on this" even when the rest was fine, and the report says which measure set the label. Anything else over 60 also stops a test from being "looks steady". The overall label works the same way, and each metric shows your worst side in your worst test.

## Score a video

Film from the front at hip height, and stand still for 2 seconds at the start.

```bash
python main.py --video squat.mp4 --station deep_squat
python main.py --batch my_clips/
```

For `--batch`, name each file after its test: `landing`, `deep_squat`, `single_leg_squat_l`, `single_leg_squat_r`, `tuck_jump`, `balance_hop_l`, `balance_hop_r`, `overhead_reach`. Add a `calibration.mp4` of you standing still if every clip was filmed from the same spot. Use `--mirrored` for selfie-style clips that are flipped, and `--fps 240` for slow motion saved at a normal rate.

## What you get

Each session gets a folder in `sessions/`, which Git ignores:

- `report.html`: findings in plain words, charts, left against right, changes since earlier sessions, and how good the recording was. It's one file and works offline.
- `profile.png`, `landing_detail.png`, `profile.csv`, and a CSV of joint positions for each test.

`python main.py --history` lists past sessions. A change is only called a change if it's bigger than normal day-to-day noise. Old `session_*_profile.csv` files from the first version are listed too, but not compared, because the scoring was different.

`python main.py --help` has the rest: other cameras, the bigger pose models, running only some tests, your leg length, and muting the beeps.

## How far to trust it

- **Knee angle** is what one front camera sees. Positive means inward. It isn't the true joint angle.
- **The landing score** uses the change from first contact to the deepest point. Asaeda et al. (2024) compared MediaPipe with a lab system and found that change usable in single-leg landings, while the raw angle wasn't. This app uses a two-leg landing, and its squat and tuck jump angles are compared with standing. That study tested neither.
- **Shaky tracking** is measured and taken back out of the sway and wobble numbers, and the report says when it was shaky. Slow drift in the tracking looks just like real sway, so it can't be removed.
- **Fast landings read low on slow cameras.** In my simulations a 15 fps clip lost up to about a quarter of the knee angle, and a 30 fps one up to about a tenth.
- **Noise is large.** Munro et al. (2012) found knee angles in the same person vary by about 8 to 9 degrees between days.
- **The scoring cut-offs are mostly my own choices.** I couldn't find a proven injury cut-off. The report lists every one and where it came from.
- **Centimetres are estimates** that assume an 85 cm leg. Set yours with `--leg-cm`.
- **At 30 pictures a second**, foot timing can't be read finer than about 33 ms.
- Forward lean and heel lift need a side view, so they aren't scored.
- **Left and right** only come out right if the picture isn't mirrored. The session starts with a "raise your left hand" check that catches cameras that flip it.

## Code

`main.py` handles the options. Everything else is in `screener/`:

- `geometry.py`, `signals.py`, `scoring.py` and `stations/` are the math. They never touch a camera, so they can be tested.
- `detector.py` and `sources.py` handle MediaPipe, webcams and video files. `session.py` runs the guided session and `ui.py` draws it.
- `findings.py`, `history.py`, `report_html.py`, `report_image.py` and `output.py` make the report.
- `synth.py` is the simulated person used by the demo and the tests.

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use two different simulated people with known angles, plus one real photo (NASA's public domain portrait of Eileen Collins, from scikit-image) to check left and right. I haven't tested it against a lab system.

`pose_landmarker.task` is Google's MediaPipe pose model, the lite version, unchanged. Its [model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20BlazePose%20GHUM%203D.pdf) says Apache 2.0, and the license text is in `pose_landmarker.LICENSE.txt`. The Barlow fonts are under the SIL Open Font License, in `screener/assets/Barlow-OFL.txt`.

## References

- Asaeda M, et al. Reliability and validity of knee valgus angle calculation at single-leg drop landing by posture estimation using machine learning. *Heliyon* 2024;10(17):e36338.
- Munro A, et al. Reliability of 2-dimensional video assessment of frontal-plane dynamic knee valgus during common athletic screening tasks. *J Sport Rehabil* 2012. [PDF](https://salford-repository.worktribe.com/OutputFile/1498604)
