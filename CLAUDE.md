# CLAUDE.md — Instructions for working on this project

## What this project is

A real-time knee injury-risk screener using MediaPipe pose estimation and OpenCV.
The main file is `biomech.py`. It runs through 5 phases (instructions → calibration →
countdown → landing detection → results/save) and produces a CSV + report PNG per session.

---

## Code style — make it look human-written

When editing or extending any file in this project, follow these rules:

**Naming**
- Functions and variables: plain descriptive names, no Hungarian notation, no redundant prefixes.
  - Good: `get_knee_angle()`, `hip_center`, `draw_risk_bars()`
  - Bad: `compute_fppa_angle_value()`, `s_hipy`, `bcol`
- Files: lowercase with underscores, short and obvious.
  - Good: `screener.py`, `risk.py`, `drawing.py`, `landing.py`
  - Bad: `biomech_prompt2_v3_FINAL.py`, `session_20260602_230527.csv` (these are output files, fine to keep timestamped)

**Functions**
- Each function does one thing. If it's doing two things, split it.
- No functions longer than ~40 lines. If it's longer, break it up.
- No deeply nested logic — early returns over else-chains.
- Avoid single-letter variables except loop indices (`i`, `j`) and math (`x`, `y`, `n`).

**Comments**
- Write comments that explain *why*, not *what*.
- No section dividers like `# ---- PHASE 3 ----` spanning the whole file — use clear function names instead.
- Docstrings: one-line for simple helpers, multi-line only when the function has non-obvious parameters or return values.

**Constants**
- All magic numbers get a named constant at the top of the relevant file, not inline.
- Group related constants together with a single comment explaining the group.

**Structure**
- If `biomech.py` grows beyond ~300 lines, split it into modules:
  - `screener.py` — main loop and phase orchestration
  - `landing.py` — detection logic and window capture
  - `risk.py` — scoring and component math
  - `drawing.py` — all OpenCV rendering helpers
  - `report.py` — CSV + matplotlib output

---

## MediaPipe constraints (do not change these)

- Only use `mediapipe.tasks` API: `mp.Image`, `mp.ImageFormat`, `PoseLandmarker`, `RunningMode.IMAGE`
- **Never** import `mediapipe.solutions`, `mediapipe.framework`, or `mp.solutions` — they don't exist in this install and will crash on import.
- Model file is `pose_landmarker.task` in the same directory as the script.

---

## Output files

Session files (`session_*.csv`, `session_*_report.png`) are saved to the script directory
and are excluded from git via `.gitignore`. Do not change their naming convention —
the timestamp format is intentional for easy sorting.

---

## What's already working (don't break these)

- Landing detection via hip-y smoothing + apex tracking + velocity reversal
- FPPA excursion scoring (not raw absolute angles — excursion delta from IC to peak flexion)
- Risk components: knee valgus (40%), trunk lean (30%), asymmetry (15%), wobble (15%)
- Phase 4 results overlay on the frozen IC frame
- CSV and matplotlib report saved on Q

---

## Typical prompt patterns that work well here

**Refactor a phase into its own function/module:**
> "Pull the landing detection logic out of `phase3_detection` into a separate `landing.py`
> module. Keep the same behavior, just cleaner structure and names."

**Add a feature:**
> "Add a per-session history screen (Phase 5) that reads all `session_*.csv` files in the
> directory and shows a simple bar chart of total risk scores over time."

**Fix a bug:**
> "The wobble score saturates at 100 even on clean landings — look at the normalization
> in `compute_risk` and figure out why."
