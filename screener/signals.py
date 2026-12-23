"""Cleaning and event finding for recorded series. numpy only.

Every window here is in seconds, never in frames, so 15, 30 and 240 fps clips
of the same movement give the same answer.
"""

from dataclasses import replace

import numpy as np

from .geometry import L_HIP, R_HIP

MIN_VISIBILITY = 0.5        # below this a joint counts as not seen
MAX_GAP_S = 0.2             # shorter dropouts are bridged, longer ones stay missing
MIN_RATE = 30.0             # clips are resampled to at least this
MAX_RATE = 120.0


# Cleaning

def gate(track, min_visibility=MIN_VISIBILITY):
    """Turns unseen and out-of-picture joints into NaN"""
    xy = track.xy.astype(float).copy()
    x, y = xy[..., 0], xy[..., 1]
    with np.errstate(invalid="ignore"):
        bad = ((track.vis < min_visibility) | ~np.isfinite(x) | ~np.isfinite(y)
               | (x < -0.02 * track.width) | (x > 1.02 * track.width)
               | (y < -0.02 * track.height) | (y > 1.02 * track.height))
    xy[bad] = np.nan
    return replace(track, xy=xy)


def seen_fraction(track, joints):
    """Share of frames where every one of these joints was seen"""
    if not len(track):
        return 0.0
    return float(np.isfinite(track.xy[:, list(joints)]).all(axis=(1, 2)).mean())


def butterworth(cutoff, rate):
    """Second-order low-pass coefficients (b, a)"""
    w = np.tan(np.pi * cutoff / rate)
    norm = 1 + np.sqrt(2) * w + w * w
    b0 = w * w / norm
    return (np.array([b0, 2 * b0, b0]),
            np.array([1.0, 2 * (w * w - 1) / norm, (1 - np.sqrt(2) * w + w * w) / norm]))


def _run_filter(b, a, x):
    y = np.empty_like(x)
    # start as if the first value had been there forever
    x1 = x2 = y1 = y2 = x[0]
    for i in range(len(x)):
        y[i] = b[0] * x[i] + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2
        x2, x1, y2, y1 = x1, x[i], y1, y[i]
    return y


def lowpass(x, cutoff, rate):
    """Zero-lag 4th-order Butterworth (2nd order, forward then backward)"""
    x = np.asarray(x, dtype=float)
    if len(x) < 4:
        return x.copy()
    # two passes would lower the cutoff, this puts it back
    cutoff = min(cutoff / 0.802, 0.45 * rate)
    b, a = butterworth(cutoff, rate)
    pad = min(len(x) - 1, int(rate / cutoff) + 3)
    ext = np.concatenate([2 * x[0] - x[pad:0:-1], x, 2 * x[-1] - x[-2:-pad - 2:-1]])
    out = _run_filter(b, a, _run_filter(b, a, ext)[::-1])[::-1]
    return out[pad:pad + len(x)]


def _good_runs(ok):
    """(start, stop) of each stretch of True"""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2]))


def clean(track, cutoff):
    """Gated, evenly sampled, filtered copy of a track.

    Gaps longer than MAX_GAP_S stay NaN and are filtered around, not through.
    """
    track = gate(track)
    if len(track) < 4 or track.duration <= 0:
        return track
    fps = track.fps
    rate = float(np.clip(fps, MIN_RATE, MAX_RATE))
    n = int(np.floor(track.duration * rate)) + 1
    t = track.t[0] + np.arange(n) / rate
    xy = np.full((n,) + track.xy.shape[1:], np.nan)
    usable = min(cutoff, 0.4 * fps)
    max_gap = max(MAX_GAP_S, 1.5 / fps)

    # joints that drop out together share the same runs, so group them
    seen = np.isfinite(track.xy[..., 0])
    patterns = {}
    for j in range(seen.shape[1]):
        patterns.setdefault(seen[:, j].tobytes(), []).append(j)
    for joints in patterns.values():
        idx = np.flatnonzero(seen[:, joints[0]])
        if len(idx) < 4:
            continue
        for part in np.split(idx, np.flatnonzero(np.diff(track.t[idx]) > max_gap) + 1):
            if len(part) < 4:
                continue
            inside = (t >= track.t[part[0]] - 1e-9) & (t <= track.t[part[-1]] + 1e-9)
            if inside.sum() < 4:
                continue
            flat = track.xy[part][:, joints].reshape(len(part), -1)
            even = np.stack([np.interp(t[inside], track.t[part], c) for c in flat.T], axis=1)
            xy[np.ix_(inside, joints)] = lowpass(even, usable, rate).reshape(-1, len(joints), 2)
    vis = np.isfinite(xy[..., 0]).astype(float)
    return replace(track, t=t, xy=xy, vis=vis, source_fps=fps, turn=None)


class OneEuro:
    """Live smoothing: steady when you are still, quick when you move.

    Casiez et al. 2012. Only used for what you see on screen.
    """

    def __init__(self, min_cutoff=1.5, beta=0.02, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.t = self.x = self.dx = None

    @staticmethod
    def _alpha(cutoff, dt):
        r = 2 * np.pi * cutoff * dt
        return r / (r + 1)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=float)
        if self.x is None or t <= self.t or t - self.t > 0.5:
            self.t, self.x, self.dx = t, x.copy(), np.zeros_like(x)
            return x
        dt = t - self.t
        prev = np.where(np.isfinite(self.x), self.x, x)
        speed = np.where(np.isfinite(x), (x - prev) / dt, 0.0)
        self.dx = self.dx + self._alpha(self.d_cutoff, dt) * (speed - self.dx)
        alpha = self._alpha(self.min_cutoff + self.beta * np.abs(self.dx), dt)
        self.x = np.where(np.isfinite(x), prev + alpha * (x - prev), np.nan)
        self.t = t
        return self.x


# Statistics that ignore missing values and single bad frames

def median(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else None


def minus(value, reference):
    """value - reference, staying None when the value is missing"""
    return None if value is None else value - reference


def size(value):
    """abs() that keeps None"""
    return None if value is None else abs(value)


def high(values, q=95):
    """A robust 'biggest': the 95th percentile, not the single largest frame"""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, q)) if len(v) else None


def spread(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.std(v, ddof=1)) if len(v) > 1 else None


def held(t, x, hold=0.3):
    """The largest value kept up for at least `hold` seconds"""
    if len(t) < 2:
        return None
    n = max(1, int(round(hold / np.median(np.diff(t)))))
    if len(x) < n:
        return None
    best = np.lib.stride_tricks.sliding_window_view(np.asarray(x, float), n).min(axis=1)
    best = best[np.isfinite(best)]
    return float(best.max()) if len(best) else None


# Events

def bumps(t, x, enter, leave, min_s=0.0, max_s=np.inf, settle=0.0):
    """Finds rises above `enter` that return below `leave`, or below `settle` times their own peak.

    settle is for jumps that land a little further back, where the feet never quite
    return to the old floor. Returns (start, peak, end) indexes. A rise still going when the clip ends
    is not a finished rep, so it isn't returned. Dropouts inside are allowed.
    """
    found, start, top = [], None, 0.0
    n = len(x)
    i = 0
    while i < n:
        if start is None and x[i] > enter:
            start, top = i, x[i]
            while start > 0 and x[start - 1] > leave:
                start -= 1
        elif start is not None and x[i] < max(leave, settle * top):
            peak = start + int(np.nanargmax(x[start:i + 1]))
            # a peak on the very first frame means the real one came before the recording
            if min_s <= t[i] - t[start] <= max_s and peak > 0:
                found.append((start, peak, i))
            start = None
        elif start is not None and x[i] > top:
            top = x[i]
        i += 1
    return found


def still_level(t, y, window=0.4, search_s=None, tolerance=None, tallest=False):
    """Level of the first calm stretch, used as the standing height.

    tallest picks the highest calm stretch instead (smallest y). A crouch before a
    jump is calm too, and measuring from there makes the jump look far too high.
    """
    if len(t) < 3:
        return None
    n = max(3, int(round(window / np.median(np.diff(t)))))
    y = np.asarray(y, float)
    if search_s is not None:
        y = y[t <= t[0] + search_s]
    if len(y) < n:
        return median(y)
    view = np.lib.stride_tricks.sliding_window_view(y, n)
    ranges = view.max(axis=1) - view.min(axis=1)
    if not np.isfinite(ranges).any():
        return median(y)
    # shaky tracking can push every window past the tolerance, so also accept
    # the first one about as calm as the calmest
    limit = max(tolerance or 0.0, 2.0 * float(np.nanmin(ranges)))
    calm = np.flatnonzero(ranges <= limit)
    levels = np.median(view[calm], axis=1)
    if tallest:
        return float(np.median(levels[levels <= levels.min() + limit]))
    return float(levels[0])


def latest_still_level(t, y, window=0.4, tolerance=0.0):
    """still_level() for someone who keeps changing spots: each frame's most recent calm level"""
    y = np.asarray(y, float)
    n = max(3, int(round(window / np.median(np.diff(t)))))
    if len(y) < n:
        return np.full(len(y), np.nan if median(y) is None else median(y))
    view = np.lib.stride_tricks.sliding_window_view(y, n)
    ranges = view.max(axis=1) - view.min(axis=1)
    if not np.isfinite(ranges).any():
        return np.full(len(y), np.nan if median(y) is None else median(y))
    calm = np.flatnonzero(ranges <= max(tolerance, 2.0 * float(np.nanmin(ranges))))
    levels = np.median(view[calm], axis=1)
    # frame i knows the windows that have ended by then. Before the first one, use that one
    last = np.searchsorted(calm + n - 1, np.arange(len(y)), side="right") - 1
    return levels[np.maximum(last, 0)]


def touchdown(t, foot_y, start, stop, share=0.5):
    """Time a falling foot stops, between two indexes, or None.

    Finds the fastest fall, then where the speed drops under `share` of it. Half
    matched force plates best on the 12 people I tuned it on.
    Interpolates between frames, and doesn't care if the floor level changed
    because you jumped toward the camera.
    """
    stop = min(stop, len(t) - 1)
    if stop - start < 2:
        return None
    speed = np.gradient(foot_y, t)[start:stop + 1]
    if not np.isfinite(speed).any():
        return None
    fastest = int(np.nanargmax(speed))
    peak = speed[fastest]
    if peak <= 0:
        return None
    limit = share * peak
    for i in range(fastest + 1, len(speed)):
        if not np.isfinite(speed[i]):
            return None
        if speed[i] <= limit:
            back = (limit - speed[i]) / max(speed[i - 1] - speed[i], 1e-9)
            return float(t[start + i] - back * (t[start + i] - t[start + i - 1]))
    return None


# Tracking jitter

def jitter(x):
    """Size of the frame-to-frame tracking noise in a raw series.

    Fourth differences cancel real movement, which is smooth, and keep the
    noise. The median means a jump in the middle doesn't count.
    """
    d = np.diff(np.asarray(x, dtype=float), n=4)
    d = d[np.isfinite(d)]
    # 70 is how much a fourth difference multiplies the variance of noise
    return float(1.4826 * np.median(np.abs(d)) / np.sqrt(70)) if len(d) >= 10 else 0.0


def jitter_left(sigma, cutoff, fps, speed=False):
    """What is left of that noise after lowpass(): its spread, or the spread of its speed"""
    f = np.linspace(0, fps / 2, 400)
    power = 1.0 / (1.0 + (f / (cutoff / 0.802)) ** 4) ** 2
    if speed:
        power = power * (2 * np.pi * f) ** 2
    return float(sigma * np.sqrt(power.mean()))


def leaps(track, leg):
    """How often the hips moved further between two frames than a person can"""
    hips = track.xy[:, [L_HIP, R_HIP]].mean(axis=1)
    seen = np.isfinite(track.xy[:, [L_HIP, R_HIP]]).all(axis=(1, 2))
    step, dt = np.linalg.norm(np.diff(hips[seen], axis=0), axis=1), np.diff(track.t[seen])
    return int(np.sum((dt < 0.15) & (step > leg * (0.3 + 4 * dt))))


def without_noise(measured, noise):
    """Takes noise back out of a spread or speed. Independent parts add as squares."""
    return None if measured is None else float(np.sqrt(max(measured ** 2 - noise ** 2, 0.0)))


# Sway

def path_length(points):
    """Total distance through the points"""
    pts = np.asarray(points, dtype=float)
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return float(np.nansum(step))


def ellipse_area(points, noise=0.0):
    """Area of the ellipse holding about 95% of the points, less the tracking noise"""
    pts = np.asarray(points, dtype=float)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 3:
        return None
    spreads = np.maximum(np.linalg.eigvalsh(np.cov(pts[:, 0], pts[:, 1])) - noise ** 2, 0.0)
    # 5.991 is chi-square for 95% with 2 dof
    return float(np.pi * 5.991 * np.sqrt(spreads[0] * spreads[1]))
