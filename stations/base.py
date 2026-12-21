"""Base class for the stations"""

from abc import ABC, abstractmethod


class Station(ABC):
    """One movement test. Subclasses set name and instructions and write run and score."""

    name = "Unnamed station"
    instructions = []

    @abstractmethod
    def run(self, cap, landmarker, baselines):
        """Records the test. Returns the raw data, or None if Q was pressed."""

    @abstractmethod
    def score(self, raw_data, baselines):
        """Scores the raw data. Returns a dict with:
            "components": list of (name, score 0-100, weight)
            "flags":      list of strings
            "total":      weighted score 0-100
            "capture_quality": "good", "partial" or "poor"
        """
