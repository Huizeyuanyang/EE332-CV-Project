"""
Everything about filtering lives in this file: the filters themselves and region compositing
(mask -> feathering -> blend inside the frame, plus the frame outline).

Filters. Each one takes a BGR image patch (the bounding rectangle of the frame)
plus offset = (x0, y0), the patch's top-left corner in the full frame, and returns a BGR image
of the same size. The offset is used to anchor patterns (character grid, halftone dots) to the
screen, so they do not "swim" along with the frame when the hands move.

  f_invert     Invert: 255 - pixel
  f_hacker     Hacker: green monochrome + glowing green edges + falling character rain + scanlines
  f_cyberpunk  Cyberpunk: cyan/magenta split toning + neon edge glow + chromatic aberration
               + scanlines + random glitch bands
  f_comic      Comic: flat color (bilateral filter + soft posterization on a downscaled image)
               + shadow tint + 45-degree halftone dots in midtones/shadows + DoG ink lines
               + misregistered print (R/B channel shift)

Methods used:
  Canny edge detection, Difference of Gaussians (DoG), Gaussian blur (glow), bilateral filter,
  color space conversion, lookup-table toning, channel shifting (chromatic aberration),
  color quantization, rotated halftone screen
Animated effects (character rain, glitch bands) are computed from the current time, so no state is kept.

Region compositing:
  apply_region_filter  anti-aliased sub-pixel mask (fillPoly) -> Gaussian feathering -> filter the
                       bounding rectangle -> alpha blend (filter inside, original outside)
  draw_outline         offset two-color outline of the frame
FILTERS maps keys 1~4 to (name, filter function) for the main program.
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


def _scanlines(img, strength=0.25, period=3, y0=0):
    """Darken one row every few rows to imitate monitor scanlines (rows counted in screen coordinates)"""
    out = img.astype(np.float32)
    out[(period - y0 % period) % period::period] *= (1 - strength)
    return out


def _shift_x(ch, s):
    """Shift a channel horizontally by s pixels, repeating the edge column (no wrap-around like np.roll)"""
    if s == 0:
        return ch
    out = np.empty_like(ch)
    if s > 0:
        out[:, s:] = ch[:, :-s]
        out[:, :s] = ch[:, :1]
    else:
        out[:, :s] = ch[:, -s:]
        out[:, s:] = ch[:, -1:]
    return out


# ---------------------------------------------------------------------------
# 0. Invert (the simplest filter)
# ---------------------------------------------------------------------------
def f_invert(img, offset=(0, 0)):
    return 255 - img


# ---------------------------------------------------------------------------
# 1. Hacker
# ---------------------------------------------------------------------------
CHARS = "0123456789ABCDEF<>/\\{}[]#$%&*+=?"
RAIN_SPAN = 90      # rows in one fall cycle of a rain column (screen rows, independent of the frame size)
RAIN_TAIL = 16      # length of each rain trail (rows)


def f_hacker(img, offset=(0, 0), cell=12):
    h, w = img.shape[:2]
    x0, y0 = offset
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # CLAHE (local histogram equalization) instead of global equalizeHist:
    # contrast no longer depends on whatever else happens to be in the bounding rectangle
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)

    # Base image: a darkened green monochrome picture
    base = np.zeros_like(img, dtype=np.float32)
    base[:, :, 1] = gray * 0.55
    base[:, :, 0] = gray * 0.08
    base[:, :, 2] = gray * 0.08

    # Glowing green edges: Canny edges, plus a blurred copy of them as a soft glow
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 60, 140).astype(np.float32) / 255
    glow = cv2.GaussianBlur(edges, (0, 0), 2.5) * 1.5
    base += (np.clip(edges + glow, 0, 1)[..., None] * np.array((60, 255, 90), np.float32))

    out = np.clip(_scanlines(base, 0.35, 3, y0), 0, 255).astype(np.uint8)   # putText can only draw on uint8

    # Character rain on a screen-anchored grid: each screen column has its own speed and start;
    # the head is brightest and the tail fades
    t = time.time()
    for gc in range(x0 // cell, (x0 + w) // cell + 1):
        hc = _hash(gc)
        speed = 4 + hc % 9                                         # rows fallen per second
        head = int(t * speed + (hc >> 8) % 97) % (RAIN_SPAN + RAIN_TAIL)
        for k in range(RAIN_TAIL):
            gr = head - k                                          # screen row of this character
            y = gr * cell + cell - 2 - y0
            if gr < 0 or y < 0 or y > h + cell:
                continue
            ch = CHARS[_hash(gc, gr, int(t * 8) if k == 0 else int(t * 2)) % len(CHARS)]
            fade = 1.0 - k / RAIN_TAIL
            color = (180, 255, 180) if k == 0 else (0, int(230 * fade), int(40 * fade))
            cv2.putText(out, ch, (gc * cell - x0, y), cv2.FONT_HERSHEY_PLAIN, cell / 14, color, 1, cv2.LINE_AA)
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


def f_cyberpunk(img, offset=(0, 0)):
    h, w = img.shape[:2]
    x0, y0 = offset
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    graded = CYBER_LUT[gray].astype(np.float32)                     # color by looking up brightness
    graded = 0.75 * graded + 0.25 * img.astype(np.float32)          # keep a little of the original color

    # Neon edge glow: color the edges, Gaussian blur them, then add them back.
    # Edge color blends smoothly from cyan (left) to magenta (right) across the patch
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 130).astype(np.float32) / 255
    ramp = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    color = (1 - ramp) * np.array((255, 255, 60), np.float32) + ramp * np.array((255, 80, 255), np.float32)
    neon = edges[..., None] * color
    glow = cv2.GaussianBlur(neon, (0, 0), 4) * 2.0 + neon
    out = graded + glow

    # Chromatic aberration: shift the red channel right and the blue channel left
    s = max(2, w // 120)
    out[:, :, 2] = _shift_x(out[:, :, 2], s)
    out[:, :, 0] = _shift_x(out[:, :, 0], -s)

    out = _scanlines(out, 0.2, 2, y0)

    # Glitch bands: every short interval, a few random horizontal bands shift left or right
    tick = int(time.time() * 6)
    if _hash(tick) % 3 == 0:
        for k in range(3):
            hk = _hash(tick, k)
            by = hk % max(1, h - 8)
            bh = 3 + (hk >> 8) % 10
            shift = ((hk >> 16) % 31) - 15
            for ch in range(3):
                out[by:by + bh, :, ch] = _shift_x(out[by:by + bh, :, ch], shift)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 3. Comic
# ---------------------------------------------------------------------------
COMIC = dict(
    work_max_side=480,      # flat color / ink lines are computed on a copy downscaled to this size (faster, flatter)
    bilateral_d=7, bilateral_sigma=60,
    saturation=1.45, contrast=1.15,
    levels=5,               # brightness levels for posterization (fewer = flatter)
    shadow_tint=(120, 20, 90), shadow_tint_strength=0.30,   # BGR purple-blue tint in dark areas
    halftone_cell=7, halftone_angle=45, halftone_strength=0.45,
    halftone_start=0.25,    # only areas darker than (1 - this) get dots; highlights stay clean
    ink_sigma=1.5, ink_threshold=0.008, ink_strength=0.9,
    chroma_shift=3,         # misregistered print: R/B channels offset by this many pixels
)

_halftone_dist = None       # screen-sized map of "distance to the nearest dot center", built once


def _comic_grade(img, c):
    """Saturation and contrast boost, posterize brightness only (hue unchanged), tint the shadows"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * c["saturation"], 0, 255)
    v = np.clip((hsv[..., 2] / 255.0 - 0.5) * c["contrast"] + 0.5, 0.0, 1.0)
    # Posterize V into levels, with a short smooth ramp between levels so band borders don't flicker in video
    n = max(c["levels"] - 1, 1)
    x = v * n
    f = np.floor(x)
    r = np.clip((x - f - 0.5) / 0.25 + 0.5, 0.0, 1.0)
    hsv[..., 2] = np.clip((f + r) / n, 0.0, 1.0) * 255.0
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    wgt = ((1.0 - hsv[..., 2] / 255.0) ** 2 * c["shadow_tint_strength"])[..., None]
    out = out * (1 - wgt) + np.array(c["shadow_tint"], np.float32) * wgt
    return np.clip(out, 0, 255).astype(np.uint8)


def _comic_ink(gray, c):
    """DoG ink lines: details darker than their surroundings become black lines (soft threshold, 0..1)"""
    g = gray.astype(np.float32) / 255.0
    dog = cv2.GaussianBlur(g, (0, 0), c["ink_sigma"]) - cv2.GaussianBlur(g, (0, 0), c["ink_sigma"] * 1.6)
    t = c["ink_threshold"]
    return np.clip((-dog - t) / t, 0.0, 1.0)


def _halftone_dist_map(need_h, need_w, c):
    """Distance from each screen pixel to the nearest dot center of a rotated square grid"""
    global _halftone_dist
    if _halftone_dist is None or _halftone_dist.shape[0] < need_h or _halftone_dist.shape[1] < need_w:
        H = (max(need_h, 0 if _halftone_dist is None else _halftone_dist.shape[0]) + 63) // 64 * 64
        W = (max(need_w, 0 if _halftone_dist is None else _halftone_dist.shape[1]) + 63) // 64 * 64
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        th = np.deg2rad(c["halftone_angle"])
        cell = float(c["halftone_cell"])
        u = xx * np.cos(th) + yy * np.sin(th)
        v = -xx * np.sin(th) + yy * np.cos(th)
        du = np.mod(u, cell) - cell / 2
        dv = np.mod(v, cell) - cell / 2
        _halftone_dist = np.sqrt(du * du + dv * dv).astype(np.float32)
    return _halftone_dist


def _comic_halftone(color, offset, c):
    """Anti-aliased halftone dots (0..1); dot area is proportional to darkness"""
    h, w = color.shape[:2]
    x0, y0 = offset
    dist = _halftone_dist_map(y0 + h, x0 + w, c)[y0:y0 + h, x0:x0 + w]
    lum = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    lum = cv2.GaussianBlur(lum, (0, 0), max(c["halftone_cell"] / 3.0, 0.5))
    coverage = np.clip((1.0 - lum - c["halftone_start"]) / (1.0 - c["halftone_start"]), 0.0, 1.0)
    radius = (c["halftone_cell"] / 2.0) * 1.128 * np.sqrt(coverage)
    return np.clip(radius - dist + 0.5, 0.0, 1.0)


def f_comic(img, offset=(0, 0)):
    c = COMIC
    h, w = img.shape[:2]
    scale = min(1.0, c["work_max_side"] / max(h, w))
    small = img if scale >= 1.0 else cv2.resize(
        img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)

    # 1) Flat color: bilateral filter (edge-preserving smoothing) + grading, on the small copy
    smooth = cv2.bilateralFilter(small, c["bilateral_d"], c["bilateral_sigma"], c["bilateral_sigma"])
    flat = _comic_grade(smooth, c)
    # 2) Ink lines from the smoothed brightness
    ink = _comic_ink(cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY), c)
    if scale < 1.0:
        flat = cv2.resize(flat, (w, h), interpolation=cv2.INTER_LINEAR)
        ink = cv2.resize(ink, (w, h), interpolation=cv2.INTER_LINEAR)

    # 3) Halftone dots (full resolution, anchored to the screen) and ink, both multiplied in
    out = flat.astype(np.float32)
    out *= (1.0 - c["halftone_strength"] * _comic_halftone(flat, offset, c))[..., None]
    out *= (1.0 - c["ink_strength"] * ink)[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)

    # 4) Misregistered print: shift blue left and red right
    s = int(c["chroma_shift"])
    if s:
        b, g, r = cv2.split(out)
        out = cv2.merge([_shift_x(b, -s), g, _shift_x(r, s)])
    return out


# ---------------------------------------------------------------------------
# 4. Region compositing: apply a filter only inside the (possibly self-intersecting) quad
# ---------------------------------------------------------------------------
SUBPIXEL_SHIFT = 4      # fillPoly / polylines sub-pixel precision: coordinates are multiplied by 2^4


def apply_region_filter(frame, quad, filt, feather, min_area=0, visibility=1.0):
    """Apply the filter only inside the quad, leaving the outside unchanged.

    quad may be self-intersecting (a bowtie); fillPoly fills both triangles.
    Returns (result image, whether the filter was applied). No filter is applied
    when fewer than min_area pixels are filled.
    """
    H, W = frame.shape[:2]
    # Bounding rectangle of the quad, padded so the softened edge fits inside it
    pad = max(feather, 1) + 4
    x0 = int(max(np.floor(quad[:, 0].min()) - pad, 0))
    y0 = int(max(np.floor(quad[:, 1].min()) - pad, 0))
    x1 = int(min(np.ceil(quad[:, 0].max()) + pad, W))
    y1 = int(min(np.ceil(quad[:, 1].max()) + pad, H))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return frame, False

    # Mask drawn in ROI coordinates, anti-aliased with sub-pixel vertex positions, so the edge
    # moves smoothly instead of jumping by whole pixels from frame to frame
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    pts = np.round((quad - (x0, y0)) * (1 << SUBPIXEL_SHIFT)).astype(np.int32)
    cv2.fillPoly(mask, [pts], 255, lineType=cv2.LINE_AA, shift=SUBPIXEL_SHIFT)
    # Area is the actual number of filled pixels: for a bowtie, contourArea's two triangles
    # cancel out (positive and negative) to nearly 0, so it cannot be used
    if np.count_nonzero(mask > 127) < min_area:
        return frame, False
    if feather > 1:
        k = feather | 1                              # kernel size must be odd
        mask = cv2.GaussianBlur(mask, (k, k), 0)

    roi = frame[y0:y1, x0:x1]
    styled = filt(roi, (x0, y0))                     # only filter the bounding rectangle to save time;
                                                     # the offset lets filters anchor patterns to the screen
    a = mask[..., None].astype(np.float32) / 255.0 * visibility
    out = frame.copy()
    out[y0:y1, x0:x1] = (a * styled + (1 - a) * roi).astype(np.uint8)
    return out, True


def draw_outline(img, quad, color_a, color_b, thickness=3, offset=3):
    """Offset two-color outline (like misregistered comic printing) plus a dark center line."""
    pts = quad.reshape(-1, 1, 2)
    s = 1 << SUBPIXEL_SHIFT
    for color, d in ((color_a, -offset), (color_b, offset)):
        cv2.polylines(img, [np.round((pts + d) * s).astype(np.int32)], True, color, thickness,
                      cv2.LINE_AA, shift=SUBPIXEL_SHIFT)
    cv2.polylines(img, [np.round(pts * s).astype(np.int32)], True, (20, 20, 20), max(1, thickness - 1),
                  cv2.LINE_AA, shift=SUBPIXEL_SHIFT)



# Filter registry used by the main program; keys 1~4 switch filters
FILTERS = {
    1: ("Invert", f_invert),
    2: ("Hacker", f_hacker),
    3: ("Cyberpunk", f_cyberpunk),
    4: ("Comic", f_comic),
}
