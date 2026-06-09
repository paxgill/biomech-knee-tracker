"""Biomech knee injury-risk screener — modular, station-based package.

Entry point is `main.py`. The package is organized as:
    pose.py      - MediaPipe Tasks detection + 2D geometry
    drawing.py   - OpenCV rendering (manual skeleton, headers, text)
    scoring.py   - frontal-plane risk components and weighted total
    report.py    - CSV log, matplotlib report, terminal summary
    session.py   - calibration + station orchestration
    stations/    - one module per movement test (landing is station #1)
"""
