"""Entry point: build a session with the enabled stations and run it.

Run with:  python main.py
"""

import os

import cv2

from pose import MODEL_PATH
from drawing import WINDOW_NAME
from session import Session
from stations.landing import Landing
from stations.deep_squat import DeepSquat
from stations.single_leg_squat import SingleLegSquat
from stations.tuck_jump import TuckJump
from stations.balance_hop import BalanceHop
from stations.overhead_reach import OverheadReach


def build_stations():
    """The active station battery, in run order.

    Single-leg squat and balance+hop run once per leg. To debug a single
    station, comment the others out — skip (S) at runtime also works.
    """
    return [
        Landing(),
        DeepSquat(),
        SingleLegSquat("L"),
        SingleLegSquat("R"),
        TuckJump(),
        BalanceHop("L"),
        BalanceHop("R"),
        OverheadReach(),
    ]


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: model not found at {MODEL_PATH}")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not open webcam.")
        return

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        Session(build_stations(), MODEL_PATH).run(cap)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
