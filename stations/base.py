"""Abstract base class shared by every movement station."""

from abc import ABC, abstractmethod


class Station(ABC):
    """One movement test: capture raw data, then score it.

    Subclasses set `name` and `instructions`, and implement `run` + `score`.
    """

    name = "Unnamed station"
    instructions = []

    @abstractmethod
    def run(self, cap, landmarker, baselines):
        """Run the capture loop.

        Returns a dict of raw capture data (shape is station-specific), or None
        if the user pressed Q to quit mid-capture.
        """

    @abstractmethod
    def score(self, raw_data, baselines):
        """Turn raw capture data into normalized component scores.

        Returns a dict with at least:
            "components": list of (name, score 0-100, weight)
            "flags":      list of plain-English strings
            "total":      weighted score 0-100
            "capture_quality": "good" | "partial"
        """
