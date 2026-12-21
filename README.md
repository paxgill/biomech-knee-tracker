# Knee injury risk screener

Uses a webcam and MediaPipe pose tracking to run you through a set of movement tests and flag things linked to knee injury, like your knees caving in when you land.

It's a training aid, not a medical tool.

## Run it

You need a webcam and about 8 feet of clear space.

```bash
pip install -r requirements.txt
python main.py
```

Stand about 8 feet back, facing the camera, with your whole body in frame. Backlighting throws off the tracking.

The app calibrates for 5 seconds while you stand still, then goes through the tests. SPACE starts a test and S skips it. Q quits without saving.

## Tests

| Test | Looks at |
|---|---|
| Jump landing | Knee valgus, trunk lean, left/right timing, wobble |
| Deep squat | Depth, symmetry, knee tracking, trunk lean |
| Single-leg squat (each leg) | Knee control, pelvic drop, steadiness |
| Tuck jumps, 10 s | Landing form, and whether it gets worse as you tire |
| Balance and hop (each leg) | Sway, then hop height left vs right |
| Overhead reach | Shoulder symmetry and side reach |

Results are combined into 10 metrics from 0 to 100, where higher is worse. Under 30 is low risk and over 60 is high. Tests you skip are left out of the total.

When you finish, it saves a report image and CSVs next to the script as `session_<date>_<time>_*`. Git ignores them.

## Limits

- One front-facing camera can't see forward lean or heel lift, so those aren't scored.
- Distances in cm are estimates. They assume an 85 cm leg length.
- Single-leg squats are the hardest for MediaPipe to track. Check the capture quality shown with the result.
- Scores use the change in knee angle during a movement instead of the raw angle, following Asaeda et al. (2024), because raw 2D angles are less accurate.

## Code

`main.py` sets up the tests and `session.py` runs them. Each test is a file in `stations/`. `pose.py` handles tracking, `scoring.py` the math, and `report.py` the output.
