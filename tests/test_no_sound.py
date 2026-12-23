import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_model_loads_without_a_working_sound_device(tmp_path):
    """A fresh Python, because MediaPipe is only imported once per process"""
    (tmp_path / "sounddevice.py").write_text(
        "class PortAudioError(Exception): pass\nraise PortAudioError('no sound server')\n")
    code = "from screener.detector import PoseDetector\nwith PoseDetector(): print('loaded')"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), ROOT])}
    done = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert "loaded" in done.stdout, done.stderr[-1500:]
