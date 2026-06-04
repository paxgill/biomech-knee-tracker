# Knee Injury Risk Screener

A real-time biomechanics tool that uses your webcam and MediaPipe pose estimation to screen for ACL/knee injury risk during jump landings. It detects your initial ground contact automatically, captures a 41-frame landing window, and scores you across four risk factors.

## What it measures

| Factor | What it catches | Weight |
|---|---|---|
| **Knee valgus** | Inward knee collapse on landing (FPPA excursion) | 40% |
| **Trunk lean** | Lateral torso tilt away from vertical | 30% |
| **Asymmetry** | Left vs right foot contact timing offset | 15% |
| **Wobble** | Knee instability in the 30 frames post-landing | 15% |

Scores are normalized 0–100. Under 30 is clean, 30–60 is caution, above 60 is high risk.

## Setup

**Requirements:** Python 3.9+, a webcam, ~8 feet of clearance in front of the camera.

```bash
pip install mediapipe opencv-python numpy matplotlib
```

Download the MediaPipe pose landmarker model and place it next to `biomech.py`:

```
https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
```

Rename it to `pose_landmarker.task`.

## Running it

```bash
python biomech.py
```

**Camera position:** Stand ~8 feet back, face the camera directly. Your full body — feet to shoulders — needs to be visible. Avoid backlighting.

## Session flow

```
Phase 0 — Instructions    press SPACE to start
Phase 1 — Calibration     stand still for 5 s (samples your baseline angles)
Phase 2 — Get ready       3 s countdown
Phase 3 — Jump & land     jump forward, land, jump straight up — auto-detected
Phase 4 — Results         risk score + breakdown on screen
           R to redo  |  Q to save and quit
```

On save, two files are written next to the script (excluded from git):
- `session_YYYYMMDD_HHMMSS.csv` — per-frame metrics for the landing window
- `session_YYYYMMDD_HHMMSS_report.png` — FPPA curves, trunk lean, and component bar chart

## Output columns (CSV)

| Column | Description |
|---|---|
| `timestamp_ms` | Time since session start |
| `left_FPPA` / `right_FPPA` | Frontal-plane projection angle at each knee |
| `trunk_lean` | Degrees off vertical |
| `hip_y` | Hip midpoint pixel-y (used for landing detection) |
| `left_knee_x` / `right_knee_x` | Knee horizontal position (wobble tracking) |
| `left_ankle_y` / `right_ankle_y` | Ankle vertical position (asymmetry timing) |
| `delta_FPPA_left` / `delta_FPPA_right` | FPPA excursion from IC to peak flexion |

## Files

```
biomech.py              — main screener (all phases + scoring + output)
test_mp.py              — quick sanity check that mediapipe loaded correctly
pose_landmarker.task    — model file (download separately, not in repo)
```

Session CSVs and report PNGs are saved locally but excluded from version control via `.gitignore`.

## Notes

- Uses MediaPipe Tasks API only (`mp.tasks`, `PoseLandmarker`, `RunningMode.IMAGE`). Do **not** import `mediapipe.solutions` — it doesn't exist in this install.
- Risk scoring follows the excursion-delta approach from Asaeda et al. (2024), not raw absolute angles.
- The screener is a training aid, not a medical diagnostic tool.
