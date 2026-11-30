"""
Three stylized filters, used the same way as the filters in hand_region.py: take a BGR image patch
and return a BGR image of the same size.

  f_hacker     Hacker: green monochrome + bright green edges + falling character rain + scanlines
  f_cyberpunk  Cyberpunk: cyan/magenta split toning + neon edge glow + chromatic aberration
               + scanlines + random glitch bands
  f_comic      Comic halftone: color quantization + thick black outlines + halftone dots (Ben-Day dots)

Methods used:
  Canny edge detection, dilation, Gaussian blur (glow), color space conversion, lookup-table toning,
  channel shifting (chromatic aberration), color quantization, per-cell averaging (halftone dots)
Animated effects (character rain, glitch bands) are computed from the current time, so no state is kept.
"""
import time

import cv2
import numpy as np


def _hash(*xs):
    """Turn a few integers into a stable pseudo-random integer, used to give each rain column its speed and start"""
    h = 2166136261
    for x in xs:
        h = ((h ^ (int(x) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    return h


def _scanlines(img, strength=0.25, period=3):
    """Darken one row every few rows to imitate monitor scanlines"""
    out = img.astype(np.float32)
    out[::period] *= (1 - strength)
    return out


# ---------------------------------------------------------------------------
# 1. Hacker
# ---------------------------------------------------------------------------
CHARS = "0123456789ABCDEF<>/\\{}[]#$%&*+=?"


def f_hacker(img, cell=12):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)                                  # stretch the contrast

    # Base image: a darkened green monochrome picture
    base = np.zeros_like(img, dtype=np.float32)
    base[:, :, 1] = gray * 0.55
    base[:, :, 0] = gray * 0.08
    base[:, :, 2] = gray * 0.08

    # Bright green edges
    edges = cv2.Canny(gray, 60, 140)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    base[edges > 0] = (60, 255, 90)

    out = np.clip(_scanlines(base, 0.35, 3), 0, 255).astype(np.uint8)   # putText can only draw on uint8

    # Character rain: each column has its own speed and start; the head is brightest and the tail fades
    t = time.time()
    rows, cols = h // cell + 1, w // cell + 1
    tail = max(6, rows // 2)
    for c in range(cols):
        hc = _hash(c)
        speed = 4 + hc % 9                                         # rows fallen per second
        head = int(t * speed + (hc >> 8) % 97) % (rows + tail)
        for k in range(tail):
            r = head - k
            if 0 <= r < rows:
                ch = CHARS[_hash(c, r, int(t * 8) if k == 0 else int(t * 2)) % len(CHARS)]
                fade = 1.0 - k / tail
                color = (180, 255, 180) if k == 0 else (0, int(230 * fade), int(40 * fade))
                cv2.putText(out, ch, (c * cell, r * cell + cell - 2),
                            cv2.FONT_HERSHEY_PLAIN, cell / 14, color, 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# 2. Cyberpunk
# ---------------------------------------------------------------------------
def _cyber_lut():
    """Toning lookup table: shadows lean deep blue-purple, midtones magenta, highlights cyan"""
    x = np.arange(256, dtype=np.float32) / 255
    b = 255 * np.clip(0.35 + 0.65 * x, 0, 1)
    g = 255 * np.clip(1.4 * (x - 0.45), 0, 1)
    r = 255 * np.clip(np.sin(np.pi * x) * 0.9 + 0.15 * x, 0, 1)
    return np.stack([b, g, r], axis=1).astype(np.uint8)


CYBER_LUT = _cyber_lut()


def f_cyberpunk(img):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    graded = CYBER_LUT[gray].astype(np.float32)                     # color by looking up brightness
    graded = 0.75 * graded + 0.25 * img.astype(np.float32)          # keep a little of the original color

    # Neon edge glow: color the edges, Gaussian blur them, then add them back
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 130)
    neon = np.zeros((h, w, 3), np.float32)
    neon[edges > 0] = (255, 80, 255)                                # magenta
    neon[:, :w // 2][edges[:, :w // 2] > 0] = (255, 255, 60)        # cyan on the left half
    glow = cv2.GaussianBlur(neon, (0, 0), 4) * 2.0 + neon
    out = graded + glow

    # Chromatic aberration: shift the red channel right and the blue channel left
    s = max(2, w // 120)
    out[:, :, 2] = np.roll(out[:, :, 2], s, axis=1)
    out[:, :, 0] = np.roll(out[:, :, 0], -s, axis=1)

    out = _scanlines(out, 0.2, 2)

    # Glitch bands: every short interval, a few random horizontal bands shift left or right
    tick = int(time.time() * 6)
    if _hash(tick) % 3 == 0:
        for k in range(3):
            hk = _hash(tick, k)
            y0 = hk % max(1, h - 8)
            bh = 3 + (hk >> 8) % 10
            shift = ((hk >> 16) % 31) - 15
            out[y0:y0 + bh] = np.roll(out[y0:y0 + bh], shift, axis=1)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 3. Comic halftone
# ---------------------------------------------------------------------------
def f_comic(img, cell=7):
    h, w = img.shape[:2]
    smooth = cv2.bilateralFilter(img, 7, 60, 60)

    # Color quantization + boosted saturation to get flat color areas
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.6, 0, 255)
    hsv[:, :, 2] = np.clip((hsv[:, :, 2] // 64) * 64 + 48, 0, 255)
    flat = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Halftone dots: draw one dot per cell; darker areas get larger dots
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    gh, gw = (h + cell - 1) // cell, (w + cell - 1) // cell
    cell_dark = cv2.resize(1 - gray, (gw, gh), interpolation=cv2.INTER_AREA)
    radius = cv2.resize(cell_dark, (w, h), interpolation=cv2.INTER_NEAREST) * cell * 0.75
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx % cell - cell / 2, yy % cell - cell / 2)
    dots = d < radius

    out = flat.copy()
    out[dots] = (flat[dots] * 0.45).astype(np.uint8)                # dots are a darker shade of the same color

    # Thick black outlines
    edges = cv2.adaptiveThreshold(cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5), 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 6)
    out[edges == 0] = (20, 20, 20)
    return out


FANCY_FILTERS = {7: ("Hacker", f_hacker), 8: ("Cyberpunk", f_cyberpunk), 9: ("Comic", f_comic)}
