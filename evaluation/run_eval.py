"""
Step 2: compute all metrics and figures.

Run:  python evaluation/run_eval.py              (uses cached detections when available)
      python evaluation/run_eval.py --redetect   (re-run MediaPipe on every video)

What it measures (on the recorded test videos, at the main program's FRAME_WIDTH):
  Detection rate   share of frames where MediaPipe finds both hands, and share of frames where
                   the frame is shown (after hold-and-fade), per scenario
  Jitter           RMS of the fingertip positions around their local average while the hands
                   are held still (scenario "still")
  Lag              how many milliseconds the smoothed corners trail the raw detections while
                   the hands move smoothly (scenario "slow_move")
  Speed            milliseconds per frame for detection, tracking and each filter
Smoothing methods compared: Raw (no smoothing), EMA (the earlier fixed-weight moving average,
weight 0.5) and the One Euro filter with the main program's settings.

Outputs in evaluation/results/: summary.md, metrics.json and fig_detection.png.
"""
import json
import os
import sys
import time

import cv2
import numpy as np

from common import CACHE_DIR, RES_DIR, available_videos, hr, load_times, video_path

EMA_DEFAULT = 0.5                                   # weight of the old fixed moving average
JITTER_WINDOW = 15                                  # frames in the local average used for jitter
STILL_SPEED = 5.0                                   # px/frame: slower than this counts as "held still"
MAX_LAG = 15                                        # frames searched when estimating lag


# ---------------------------------------------------------------------------
# 1. Detection (cached)
# ---------------------------------------------------------------------------
def detect_video(name, redetect=False):
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"{name}.npz")
    vpath = video_path(name)
    if not redetect and os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(vpath):
        d = np.load(cache)
        return {k: d[k] for k in d.files}

    cap = cv2.VideoCapture(vpath)
    det = hr.HandDetector()
    tips, valid, nh, det_ms = [], [], [], []
    frame = None
    while True:
        ok, frame_i = cap.read()
        if not ok:
            break
        frame = frame_i
        t0 = time.perf_counter()
        hands = det.detect(frame)
        det_ms.append((time.perf_counter() - t0) * 1000)
        tp = hr.get_tips(hands)
        valid.append(tp is not None)
        tips.append(tp if tp is not None else np.full((4, 2), np.nan))
        nh.append(len(hands))
    det.close()
    cap.release()
    n = len(tips)
    H, W = frame.shape[:2]
    out = dict(tips=np.array(tips, float).reshape(n, 4, 2), valid=np.array(valid), n_hands=np.array(nh),
               det_ms=np.array(det_ms), t=load_times(name, n), size=np.array([W, H]))
    np.savez(cache, **out)
    print(f"  detected {name}: {n} frames, both hands in {np.mean(out['valid']):.0%}")
    return out


# ---------------------------------------------------------------------------
# 2. Tracking with different smoothing settings (uses the program's own TipTracker)
# ---------------------------------------------------------------------------
def ema_params(alpha, fps):
    """One Euro with beta=0 is a fixed-weight moving average; choose the cutoff that gives weight alpha."""
    if alpha >= 1:
        return dict(min_cutoff=1e9, beta=0.0)
    return dict(min_cutoff=1.0 / (2 * np.pi * (1.0 / fps) * (1.0 / alpha - 1.0)), beta=0.0)


def methods_for(fps):
    return {
        "Raw": dict(min_cutoff=1e9, beta=0.0),
        "EMA": ema_params(EMA_DEFAULT, fps),
        "One Euro": dict(min_cutoff=hr.EURO_MIN_CUTOFF, beta=hr.EURO_BETA, d_cutoff=hr.EURO_D_CUTOFF),
    }


def run_tracker(d, params):
    tracker = hr.TipTracker(hr.HOLD_FRAMES, **params)
    diag = float(np.hypot(*d["size"]))
    n = len(d["tips"])
    pts = np.full((n, 4, 2), np.nan)
    vis = np.zeros(n)
    for i in range(n):
        p, v = tracker.update(d["tips"][i] if d["valid"][i] else None, diag, float(d["t"][i]))
        if p is not None:
            pts[i], vis[i] = p, v
    return pts, vis


# ---------------------------------------------------------------------------
# 3. Metrics
# ---------------------------------------------------------------------------
def segments(mask, min_len):
    """(start, end) index ranges where mask is True for at least min_len frames in a row"""
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out


def still_mask(raw_tips, valid):
    """Frames where the hands are really held still: the 0.5 s moving average of the raw
    detections moves less than STILL_SPEED px per frame. Frames where the hands drift or are
    lowered at the end of a clip are left out, so they do not count as jitter."""
    k = JITTER_WINDOW
    n = len(raw_tips)
    mask = np.zeros(n, bool)
    for s, e in segments(valid, k + 2):
        seg = raw_tips[s:e]
        kernel = np.ones(k) / k
        avg = np.stack([np.stack([np.convolve(seg[:, j, c], kernel, mode="same") for c in range(2)], -1)
                        for j in range(4)], 1)                  # (n, 4, 2)
        speed = np.zeros(len(seg))
        speed[1:] = np.linalg.norm(np.diff(avg, axis=0), axis=2).max(axis=1)
        ok = speed < STILL_SPEED
        ok[: k // 2] = ok[len(ok) - k // 2:] = False            # edges of the moving average are unreliable
        mask[s:e] = ok
    return mask


def jitter_rms(pts, vis, keep=None):
    """RMS distance (px) of the corners from their centered moving average, while detected
    (and, if given, only on the frames in keep)."""
    k = JITTER_WINDOW
    res = []
    use = vis >= 1.0 if keep is None else (vis >= 1.0) & keep
    for s, e in segments(use, k + 2):
        seg = pts[s:e]                                            # (n, 4, 2)
        kernel = np.ones(k) / k
        m = len(seg) - k + 1
        avg = np.empty((m, 4, 2))                                 # centered moving average of each coordinate
        for j in range(4):
            for c in range(2):
                avg[:, j, c] = np.convolve(seg[:, j, c], kernel, mode="valid")
        centre = seg[k // 2: k // 2 + m]
        res.append(np.linalg.norm(centre - avg, axis=2).ravel())
    return float(np.sqrt(np.mean(np.concatenate(res) ** 2))) if res else np.nan


def lag_ms(raw, smooth, vis, t):
    """Shift (ms) that best aligns the smoothed track with the raw one while the hands move."""
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1 / 30
    costs = np.zeros(MAX_LAG + 1)
    counts = np.zeros(MAX_LAG + 1)
    ok = (vis >= 1.0) & ~np.isnan(raw).any(axis=(1, 2))
    for s, e in segments(ok, 2 * MAX_LAG + 5):
        r, m = raw[s:e], smooth[s:e]
        for k in range(MAX_LAG + 1):
            diff = m[k:] - r[:len(r) - k]
            costs[k] += np.sum(diff ** 2)
            counts[k] += diff.size
    if not counts.any():
        return np.nan
    c = costs / np.maximum(counts, 1)
    k = int(np.argmin(c))
    if 0 < k < MAX_LAG:                                           # parabolic refinement
        a, b, cc = c[k - 1], c[k], c[k + 1]
        den = a - 2 * b + cc
        k = k + (0.5 * (a - cc) / den if den > 0 else 0)
    return float(k * dt * 1000)


# ---------------------------------------------------------------------------
# 4. Speed
# ---------------------------------------------------------------------------
def speed(names, dets, tracks):
    det_ms = np.concatenate([dets[n]["det_ms"] for n in names])
    # tracking time
    d0 = dets[names[0]]
    tracker = hr.TipTracker(hr.HOLD_FRAMES, **methods_for(30)["One Euro"])
    diag = float(np.hypot(*d0["size"]))
    t0 = time.perf_counter()
    for i in range(len(d0["tips"])):
        tracker.update(d0["tips"][i] if d0["valid"][i] else None, diag, float(d0["t"][i]))
    track_ms = (time.perf_counter() - t0) * 1000 / max(len(d0["tips"]), 1)

    # filter time: real frames and real frame polygons
    samples = []
    for n in names:
        pts, _ = tracks[n]["One Euro"]
        idx = [i for i in range(len(pts)) if not np.isnan(pts[i]).any()]
        if idx:
            cap = cv2.VideoCapture(video_path(n))
            for i in idx[:: max(1, len(idx) // 8)][:8]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, f = cap.read()
                if ok:
                    samples.append((f, hr.order_quad(pts[i])))
            cap.release()
        if len(samples) >= 30:
            break
    filt_ms = {}
    for key, (fname, filt) in hr.FILTERS.items():
        times = []
        for f, q in samples:
            t0 = time.perf_counter()
            hr.apply_region_filter(f, q, filt, hr.FEATHER)
            times.append((time.perf_counter() - t0) * 1000)
        filt_ms[fname] = float(np.mean(times)) if times else np.nan
    return dict(detect_ms=float(np.mean(det_ms)), track_ms=float(track_ms), filter_ms=filt_ms)


# ---------------------------------------------------------------------------
# 5. Figure (matplotlib)
# ---------------------------------------------------------------------------
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def fig_detection(labels, values, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(labels) + 1.3), dpi=200)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.55, color="#257de0", zorder=3)
    for yi, v in zip(y, values):
        ax.text(v, yi, f"  {v:.0f}%", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, labels)
    ax.set_title("Both hands detected (% of frames)", loc="left", fontsize=13, color=TEXT, pad=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 115)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
def nanfmt(x, fmt="{:.1f}"):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else fmt.format(x)


def main():
    redetect = "--redetect" in sys.argv
    names = available_videos()
    if "still" not in names or "slow_move" not in names:
        print("The test videos still and slow_move are needed. Record them first: python evaluation/record.py")
        return
    os.makedirs(RES_DIR, exist_ok=True)

    print("1/4 Detecting hands ...")
    dets = {n: detect_video(n, redetect) for n in names}
    fps = {n: 1.0 / float(np.median(np.diff(dets[n]["t"]))) for n in names}

    print("2/4 Tracking ...")
    tracks = {n: {m: run_tracker(dets[n], p) for m, p in methods_for(fps[n]).items()} for n in names}
    per = {}
    for n in names:
        pts, _ = tracks[n]["One Euro"]
        per[n] = dict(frames=int(len(dets[n]["valid"])), detect_rate=float(np.mean(dets[n]["valid"])),
                      shown_rate=float(np.mean(~np.isnan(pts).any(axis=(1, 2)))))

    print("3/4 Jitter and lag ...")
    keep = still_mask(dets["still"]["tips"], dets["still"]["valid"])
    still_frames = int(keep.sum())
    raw_pts, _ = tracks["slow_move"]["Raw"]
    results = {}
    for m in ("Raw", "EMA", "One Euro"):
        pts, vis = tracks["still"][m]
        j = jitter_rms(pts, vis, keep=keep)
        pts, vis = tracks["slow_move"][m]
        lg = lag_ms(raw_pts, pts, vis, dets["slow_move"]["t"])
        results[m] = dict(jitter=j, lag=lg)

    print("4/4 Speed and figure ...")
    spd = speed(names, dets, tracks)
    fig_detection(names, [per[n]["detect_rate"] * 100 for n in names], os.path.join(RES_DIR, "fig_detection.png"))

    # ---- metrics.json
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (float, np.floating)):
            return None if np.isnan(o) else round(float(o), 4)
        return o
    metrics = dict(detection=per, jitter_lag=results, speed=spd,
                   settings=dict(frame_width=hr.FRAME_WIDTH, euro_min_cutoff=hr.EURO_MIN_CUTOFF,
                                 euro_beta=hr.EURO_BETA, ema_weight=EMA_DEFAULT, hold_frames=hr.HOLD_FRAMES,
                                 still_frames_used=still_frames))
    with open(os.path.join(RES_DIR, "metrics.json"), "w") as f:
        json.dump(clean(metrics), f, indent=1)

    # ---- summary.md
    base = spd["detect_ms"] + spd["track_ms"]
    fps_best = 1000 / (base + min(spd["filter_ms"].values()))
    fps_worst = 1000 / (base + max(spd["filter_ms"].values()))
    L = ["# Evaluation results", "",
         f"Processing width {hr.FRAME_WIDTH}px  |  One Euro min_cutoff={hr.EURO_MIN_CUTOFF}, beta={hr.EURO_BETA}"
         f"  |  EMA weight {EMA_DEFAULT}", "",
         "## Detection (One Euro, the program's current setting)", "",
         "| Scenario | Frames | Both hands detected | Frame shown |", "|---|---|---|---|"]
    for n in names:
        L.append(f"| {n} | {per[n]['frames']} | {per[n]['detect_rate']:.0%} | {per[n]['shown_rate']:.0%} |")
    L += ["", "## Jitter and lag", "",
         f"Jitter measured on `still` ({still_frames} frames where the hands were really held still), "
         "lag on `slow_move`.", "",
         "| Method | Jitter (px RMS) | Lag (ms) |", "|---|---|---|"]
    for m in ("Raw", "EMA", "One Euro"):
        L.append(f"| {m} | {nanfmt(results[m]['jitter'], '{:.2f}')} | {nanfmt(results[m]['lag'], '{:.0f}')} |")
    L += ["", "## Speed (this computer)", "",
          f"- MediaPipe detection: {spd['detect_ms']:.1f} ms/frame",
          f"- Tracking (One Euro): {spd['track_ms']:.3f} ms/frame"]
    L += [f"- Filter {k}: {v:.1f} ms/frame" for k, v in spd["filter_ms"].items()]
    L += [f"- Estimated processing speed: about {fps_best:.0f} FPS with the fastest filter, "
          f"{fps_worst:.0f} FPS with the slowest (camera capture and display not included)", "",
          "## Figure", "", "- `fig_detection.png`: share of frames with both hands detected, per scenario", ""]
    with open(os.path.join(RES_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))
    print("\nSaved to", RES_DIR)


if __name__ == "__main__":
    main()
