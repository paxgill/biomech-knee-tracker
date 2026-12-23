"""Optional beeps, so you don't have to stare at the screen.

Uses sounddevice, which MediaPipe already installs. Silent if that fails.
"""

import numpy as np

RATE = 22050


class Beeper:
    def __init__(self, enabled=True):
        self._device = None
        if enabled:
            try:
                import sounddevice
                sounddevice.query_devices(kind="output")
                self._device = sounddevice
            except Exception:       # no sound card, no PortAudio: carry on without sound
                pass

    @property
    def works(self):
        return self._device is not None

    def play(self, pitch=880, seconds=0.12):
        if not self._device:
            return
        t = np.arange(int(RATE * seconds)) / RATE
        fade = np.minimum(1, np.minimum(t, seconds - t) / 0.01)
        try:
            self._device.play((0.25 * np.sin(2 * np.pi * pitch * t) * fade).astype(np.float32), RATE)
        except Exception:
            self._device = None

    def tick(self):
        self.play(660, 0.08)

    def go(self):
        self.play(990, 0.35)

    def stop(self):
        self.play(440, 0.35)
