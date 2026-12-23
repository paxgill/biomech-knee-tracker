"""Everything drawn on screen.

Built to be read from about 8 feet: one instruction at a time, in big letters,
in a panel beside the picture so it never covers you. The picture is mirrored
here, for display only.
"""

import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry import (L_ANK, L_ELB, L_HEEL, L_HIP, L_KNEE, L_SH, L_TOE, L_WRIST, R_ANK, R_ELB,
                       R_HEEL, R_HIP, R_KNEE, R_SH, R_TOE, R_WRIST)
from .scoring import STEADY, WATCH, WORK

WINDOW_NAME = "Movement screener"
WIDTH, HEIGHT = 1280, 720
STRIP = 116                     # cue strip along the bottom

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
FACES = {"head": "barlow-condensed-700.ttf", "semi": "barlow-condensed-600.ttf", "body": "barlow-600.ttf"}

# RGB. Left leg is always blue and right leg always pink, here and in the report.
INK = (17, 31, 26)
PANEL = (24, 43, 36)
CHALK = (240, 245, 240)
MUTED = (152, 176, 165)
LINE = (58, 86, 75)
COURT = (244, 201, 93)          # the painted court line: cues and countdowns
LEFT, RIGHT = (90, 158, 230), (217, 105, 159)
GOOD, CARE, HARD = (94, 196, 134), (240, 180, 60), (240, 106, 74)
BAND_COLOR = {STEADY: GOOD, WATCH: CARE, WORK: HARD}

BODY_LINES = [(L_SH, R_SH), (L_HIP, R_HIP), (L_SH, L_HIP), (R_SH, R_HIP), (L_SH, L_ELB),
              (L_ELB, L_WRIST), (R_SH, R_ELB), (R_ELB, R_WRIST), (L_ANK, L_HEEL), (L_HEEL, L_TOE),
              (R_ANK, R_HEEL), (R_HEEL, R_TOE)]


def _bgr(color):
    return color[::-1]


@lru_cache(maxsize=64)
def _font(face, size):
    return ImageFont.truetype(os.path.join(ASSETS, FACES[face]), size)


@lru_cache(maxsize=512)
def _glyphs(text, face, size):
    """Text as an alpha mask. Cached, since most text is the same every frame."""
    font = _font(face, size)
    box = font.getbbox(text)
    ascent, descent = font.getmetrics()
    image = Image.new("L", (max(1, box[2] + 2), ascent + descent))
    ImageDraw.Draw(image).text((0, 0), text, font=font, fill=255)
    return np.asarray(image, dtype=np.float32) / 255.0


def text_width(text, face, size):
    return int(_font(face, size).getlength(text))


def put(canvas, text, x, y, size, color=CHALK, face="head", align="left"):
    """Draws text with its top at y. Returns the bottom."""
    mask = _glyphs(text, face, size)
    h, w = mask.shape
    x = int(x - {"left": 0, "center": w / 2, "right": w}[align])
    y = int(y)
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, canvas.shape[1]), min(y + h, canvas.shape[0])
    if x1 > x0 and y1 > y0:
        alpha = mask[y0 - y:y1 - y, x0 - x:x1 - x, None]
        area = canvas[y0:y1, x0:x1]
        area[:] = (area * (1 - alpha) + np.array(_bgr(color), np.float32) * alpha).astype(np.uint8)
    return y + h


def wrap(text, face, size, width):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and text_width(trial, face, size) > width:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line] if line else lines


def put_wrapped(canvas, text, x, y, size, width, color=CHALK, face="semi", gap=1.08):
    for line in wrap(text, face, size, width):
        put(canvas, line, x, y, size, color, face)
        y += int(size * gap)
    return y


def fit(text, face, size, width):
    """Largest size up to `size` that fits on one line"""
    while size > 20 and text_width(text, face, size) > width:
        size -= 2
    return size


def draw_skeleton(picture, points, live=None):
    """Skeleton on an already mirrored picture. live = {"L": deg, "R": deg} marks inward knees."""
    def at(i):
        return tuple(np.round(points[i]).astype(int)) if np.isfinite(points[i]).all() else None

    unit = max(2, picture.shape[0] // 240)

    def line(a, b, color, thick):
        a, b = at(a), at(b)
        if a and b:
            cv2.line(picture, a, b, _bgr(INK), thick + 2 * unit, cv2.LINE_AA)
            cv2.line(picture, a, b, _bgr(color), thick, cv2.LINE_AA)

    for a, b in BODY_LINES:
        line(a, b, MUTED, unit)
    for hip, knee, ankle, color, side in ((L_HIP, L_KNEE, L_ANK, LEFT, "L"),
                                          (R_HIP, R_KNEE, R_ANK, RIGHT, "R")):
        line(hip, knee, color, 2 * unit)
        line(knee, ankle, color, 2 * unit)
        if at(knee):
            inward = bool(live) and live.get(side) is not None and live[side] >= 10
            cv2.circle(picture, at(knee), (7 if inward else 4) * unit, _bgr(HARD if inward else CHALK),
                       2 * unit if inward else -1, cv2.LINE_AA)


def _place_picture(canvas, frame, points, x, y, w, h, shade, live):
    """Mirrored picture scaled to fit a box, with the skeleton on top"""
    fh, fw = frame.shape[:2]
    scale = min(w / fw, h / fh)
    size = (max(1, int(fw * scale)), max(1, int(fh * scale)))
    small = cv2.flip(cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR), 1)
    if shade:
        small = (small * (1 - shade)).astype(np.uint8)
    if points is not None:
        shown = points * scale
        shown[:, 0] = size[0] - shown[:, 0]
        draw_skeleton(small, shown, live)
    ox, oy = x + (w - size[0]) // 2, y + (h - size[1]) // 2
    canvas[oy:oy + size[1], ox:ox + size[0]] = small


def _keys(canvas, keys, x, y, width):
    """Row of key hints. These are read up close, so they can be small."""
    for key, label in keys:
        kw = text_width(key, "head", 24) + 20
        total = kw + 10 + text_width(label, "body", 21) + 26
        if x + total > width:
            break
        cv2.rectangle(canvas, (x, y), (x + kw, y + 34), _bgr(COURT), -1)
        put(canvas, key, x + 10, y + 2, 24, INK)
        put(canvas, label, x + kw + 10, y + 4, 21, MUTED, "body")
        x += total


@lru_cache(maxsize=16)
def _blank(panel, bottom):
    canvas = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    canvas[:] = _bgr(INK)
    canvas[:bottom, :panel] = _bgr(PANEL)
    return canvas


def base(frame, points, panel, shade=0.0, live=None, strip=True):
    bottom = HEIGHT - (STRIP if strip else 0)
    canvas = _blank(panel, bottom).copy()
    if frame is not None:
        _place_picture(canvas, frame, points, panel, 0, WIDTH - panel, bottom, shade, live)
    return canvas


def _strip(canvas, text, color=COURT, dark=True):
    """The one line that matters, across the whole bottom"""
    top = HEIGHT - STRIP
    cv2.rectangle(canvas, (0, top), (WIDTH, HEIGHT), _bgr(color), -1)
    size = fit(text, "head", 92, WIDTH - 80)
    put(canvas, text, WIDTH / 2, top + (STRIP - size * 1.2) / 2, size, INK if dark else CHALK, align="center")


def setup_screen(frame, points, checks, names, keys):
    """First screen: what's coming, and whether the camera can see you"""
    canvas = base(frame, points, 560, shade=0.15, strip=False)
    y = put(canvas, "MOVEMENT SCREENER", 40, 26, 62, COURT)
    y = put_wrapped(canvas, "Stand 8 to 10 feet back, facing the camera, whole body in the picture.",
                    40, y + 2, 31, 480)
    y += 14
    for ok, label in checks:
        color = GOOD if ok else CARE
        cv2.circle(canvas, (54, y + 21), 13, _bgr(color), -1 if ok else 3, cv2.LINE_AA)
        if ok:
            cv2.polylines(canvas, [np.array([[48, y + 21], [53, y + 26], [61, y + 15]])], False,
                          _bgr(INK), 3, cv2.LINE_AA)
        put(canvas, label, 82, y, fit(label, "semi", 35, 460), CHALK if ok else CARE, "semi")
        y += 45
    y += 12
    cv2.line(canvas, (40, y), (520, y), _bgr(LINE), 2)
    y += 10
    rows = (len(names) + 1) // 2
    for i, name in enumerate(names):
        put(canvas, f"{i + 1}  {name}", 40 + 246 * (i // rows), y + 29 * (i % rows), 25, MUTED, "semi")
    put_wrapped(canvas, "Training aid, not medical advice. Stop if anything hurts.",
                40, 588, 22, 480, MUTED, "body")
    _keys(canvas, keys, 40, 660, 560)
    return canvas


def message_screen(frame, points, title, lines, cue=None, number=None, color=COURT, progress=None, keys=()):
    """Side panel with a heading, a few lines and maybe one big number"""
    canvas = base(frame, points, 420, strip=cue is not None)
    y = 28
    for line in wrap(title.upper(), "head", 54, 356):
        put(canvas, line, 32, y, 54, color)
        y += 54
    y += 14
    for text in lines:
        y = put_wrapped(canvas, text, 32, y, 36, 356) + 8
    if number is not None:
        put(canvas, str(number), 210, 330, 230, COURT, align="center")
    if progress is not None:
        _bar(canvas, 32, HEIGHT - STRIP - 28, 356, progress)
    if keys:
        _keys(canvas, keys, 32, (HEIGHT - STRIP - 76) if cue else 660, 420)
    if cue:
        _strip(canvas, cue, color)
    return canvas


def _bar(canvas, x, y, width, share, color=COURT):
    cv2.rectangle(canvas, (x, y), (x + width, y + 10), _bgr(LINE), -1)
    cv2.rectangle(canvas, (x, y), (x + int(width * np.clip(share, 0, 1)), y + 10), _bgr(color), -1)


def instruction_screen(frame, points, position, name, steps, ready, hint, keys, auto_in=None, plain=False):
    canvas = base(frame, points, 640, shade=0.15, strip=False)
    y = put(canvas, position, 40, 26, 30, MUTED, "semi")
    size = fit(name.upper(), "head", 76, 560)
    y = put(canvas, name.upper(), 40, y - 6, size, COURT) + 10
    for i, step in enumerate(steps, 1):
        if not plain:
            put(canvas, str(i), 40, y, 46, COURT)
        y = put_wrapped(canvas, step, 40 if plain else 82, y, 44, 520) + 16
    if plain:
        _keys(canvas, keys, 40, 662, 640)
        return canvas
    color = GOOD if ready else CARE
    text = (f"Starting in {auto_in}" if auto_in is not None else "You're in the picture") if ready else hint
    cv2.rectangle(canvas, (40, 580), (600, 640), _bgr(color), 3)
    put(canvas, text, 320, 585, fit(text, "semi", 40, 530), color, "semi", "center")
    _keys(canvas, keys, 40, 662, 640)
    return canvas


def capture_screen(frame, points, name, cue, number=None, progress=None, count=None, live=None,
                   hint=None, recording=True):
    """While you move: picture, time left, count, and one cue"""
    canvas = base(frame, points, 340, live=live)
    size = fit(name.upper(), "head", 40, 284)
    put(canvas, name.upper(), 28, 20, size, MUTED)
    if recording:
        cv2.circle(canvas, (40, 88), 9, _bgr(HARD), -1, cv2.LINE_AA)
        put(canvas, "RECORDING", 58, 70, 28, HARD, "semi")
    else:
        put(canvas, "GET READY", 28, 66, 36, CARE)
    if number is not None:
        put(canvas, str(number), 170, 80, 220 if number < 100 else 150, COURT, align="center")
        put(canvas, "seconds", 170, 318, 34, MUTED, "semi", "center")
    if progress is not None:
        _bar(canvas, 28, 372, 284, progress)
    if count is not None:
        value, label = count
        put(canvas, str(value), 170, 378, 150, CHALK, align="center")
        put(canvas, label, 170, 542, 36, MUTED, "semi", "center")
    if live:
        inward = [side for side in "LR" if live.get(side) is not None and live[side] >= 10]
        if inward and not hint:
            word = "KNEES IN" if len(inward) == 2 else ("LEFT KNEE IN" if inward == ["L"] else "RIGHT KNEE IN")
            width = text_width(word, "head", 60)
            cv2.rectangle(canvas, (WIDTH - width - 48, 0), (WIDTH, 84), _bgr(INK), -1)
            put(canvas, word, WIDTH - 24, 6, 60, HARD, align="right")
    if hint:
        _strip(canvas, hint, CARE)
    else:
        _strip(canvas, cue)
    return canvas


def result_screen(frame, points, result, keys, share):
    """Score card. The words carry the meaning, the color only repeats it."""
    canvas = base(frame, None, 760, shade=0.55, strip=False)
    color = BAND_COLOR.get(result["band"], MUTED)
    put(canvas, result["name"].upper(), 40, 26, 44, MUTED)
    size = fit(result["band"].upper(), "head", 104, 680)
    y = put(canvas, result["band"].upper(), 40, 66, size, color) + 4
    if result["total"] is not None:
        cv2.rectangle(canvas, (40, y + 4), (720, y + 24), _bgr(LINE), -1)
        cv2.rectangle(canvas, (40, y + 4), (40 + int(6.8 * result["total"]), y + 24), _bgr(color), -1)
        y = put(canvas, f"{result['total']:.0f} of 100 on average. Lower is steadier.", 40, y + 32, 34, MUTED, "semi")
    if result.get("band_from"):
        y = put(canvas, f"Label set by: {result['band_from'].lower()}", 40, y, 34, color, "semi")
    y += 14
    for flag in result["flags"][:3]:
        if y > 500:
            break
        cv2.rectangle(canvas, (40, y + 8), (46, y + 40), _bgr(COURT), -1)
        y = put_wrapped(canvas, flag, 62, y, 42, 650) + 10
    note = {"good": "Clean recording", "partial": "Usable recording, not perfect",
            "poor": "Weak recording, don't lean on this one"}[result["quality"]]
    if result["total"] is None:
        note = "Press R to try it again"
    put(canvas, note, 40, 606, 30, MUTED, "semi")
    _bar(canvas, 40, 648, 680, share, MUTED)
    _keys(canvas, keys, 40, 670, 760)
    return canvas


class Window:
    """The real window. show() returns a key name, 'closed', or None."""

    def __init__(self):
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)     # no toolbar
        cv2.resizeWindow(WINDOW_NAME, WIDTH, HEIGHT)
        self._shown = False

    def show(self, canvas):
        cv2.imshow(WINDOW_NAME, canvas)
        code = cv2.waitKey(1)
        if self._shown:
            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    return "closed"
            except cv2.error:
                return "closed"
        self._shown = True
        if code < 0:
            return None
        code &= 0xFF
        return "space" if code == 32 else "q" if code == 27 else chr(code).lower()

    def close(self):
        cv2.destroyAllWindows()


class NoWindow:
    """Runs without a display. keys(canvas) may return a key name."""

    def __init__(self, keys=None):
        self.keys = keys or (lambda canvas: None)

    def show(self, canvas):
        return self.keys(canvas)

    def close(self):
        pass
