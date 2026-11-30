"""
Step 3: compute all metrics and figures.

Run:  python evaluation/run_eval.py              (uses cached detections when available)
      python evaluation/run_eval.py --redetect   (re-run MediaPipe on every video)

What it measures (all on the recorded test videos, at the main program's FRAME_WIDTH):
  Detection rate   share of frames where MediaPipe finds both hands (per scenario)
  Accuracy         fingertip error in pixels and polygon IoU against the clicked ground truth
  Jitter           RMS of the fingertip positions around their local average while the hands
                   are held still (scenario "still")
  Lag              how many milliseconds the smoothed corners trail the raw detections while
                   the hands move smoothly (scenario "slow_move")
  Speed            milliseconds per frame for detection, tracking and each filter
Smoothing methods compared: Raw (no smoothing), EMA (the earlier fixed-weight moving average,
weight 0.5) and the One Euro filter with the main program's settings.

Outputs in evaluation/results/: summary.md, metrics.json and four figures (fig_*.png).
"""
import itertools
import json
import os
import sys
import time

import cv2
import numpy as np

from common import (CACHE_DIR, RES_DIR, SCENARIO_NAMES, annotation_frames, available_videos, hr,
                    load_annotations, load_times, video_path)

EMA_DEFAULT = 0.5                                   # weight of the old fixed moving average
EMA_SWEEP = [0.1, 0.2, 0.3, 0.5, 0.7, 0.85]
EURO_SWEEP = [0.3, 0.6, 1.2, 2.4, 4.8]              # min_cutoff values (beta kept at the program's value)
JITTER_WINDOW = 15                                  # frames in the local average used for jitter
STILL_SPEED = 5.0                                   # px/frame: slower than this counts as "held still"
MAX_LAG = 15                                        # frames searched when estimating lag
GOOD_ERR = 10.0                                     # "accurate" threshold for a fingertip, pixels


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
def align_gt(pred, gt):
    """Reorder the 4 clicked points to match the predicted corners (clicks can be in any order)."""
    best = min(itertools.permutations(range(4)), key=lambda p: np.linalg.norm(pred - gt[list(p)], axis=1).sum())
    return gt[list(best)]


def polygon_iou(a, b, size):
    W, H = size
    ma, mb = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    cv2.fillPoly(ma, [np.round(a).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(b).astype(np.int32)], 1)
    union = np.count_nonzero(ma | mb)
    return np.count_nonzero(ma & mb) / union if union else np.nan


def accuracy(name, d, pts, vis):
    ann = load_annotations(name)
    frames = [i for i in annotation_frames(len(pts)) if i in ann and ann[i] is not None]
    errs, ious, missed = [], [], 0
    for i in frames:
        if np.isnan(pts[i]).any():
            missed += 1
            continue
        gt = align_gt(pts[i], ann[i])
        errs.extend(np.linalg.norm(pts[i] - gt, axis=1))
        q = hr.order_quad(pts[i])
        order = [int(np.where((pts[i] == r).all(axis=1))[0][0]) for r in q]
        ious.append(polygon_iou(q, gt[order], d["size"]))
    return dict(n_gt=len(frames), missed=missed, errors=np.array(errs), ious=np.array(ious))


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
    filt_ms, area = {}, []
    for f, q in samples:
        m = np.zeros(f.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
        area.append(m.mean())
    for key, (fname, filt) in hr.FILTERS.items():
        times = []
        for f, q in samples:
            t0 = time.perf_counter()
            hr.apply_region_filter(f, q, filt, hr.FEATHER)
            times.append((time.perf_counter() - t0) * 1000)
        filt_ms[fname] = float(np.mean(times)) if times else np.nan
    return dict(detect_ms=float(np.mean(det_ms)), track_ms=float(track_ms), filter_ms=filt_ms,
                frame_area=float(np.mean(area)) if area else np.nan, n_filter_samples=len(samples))


# ---------------------------------------------------------------------------
# 5. Figures (matplotlib, light background, fixed categorical colors per method)
# ---------------------------------------------------------------------------
COLORS = {"One Euro": "#257de0", "EMA": "#f47230", "Raw": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=13, color=TEXT, pad=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT2, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT2, fontsize=10)


def fig_tradeoff(sweep, chosen, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=200)
    for meth in ("EMA", "One Euro"):
        pts = sorted(sweep[meth], key=lambda p: p["lag"])
        ax.plot([p["lag"] for p in pts], [p["jitter"] for p in pts], "-o", color=COLORS[meth],
                lw=2, ms=6, label=meth, zorder=3)
    raw = chosen["Raw"]
    ax.plot([raw["lag"]], [raw["jitter"]], "o", color=COLORS["Raw"], ms=8, label="Raw (no smoothing)", zorder=4)
    for meth, note in (("EMA", "old setting (weight 0.5)"), ("One Euro", "current setting")):
        p = chosen[meth]
        ax.plot([p["lag"]], [p["jitter"]], "o", ms=12, mfc="none", mec=COLORS[meth], mew=2, zorder=5)
        ax.annotate(f"{meth}: {note}", (p["lag"], p["jitter"]), xytext=(10, 8), textcoords="offset points",
                    fontsize=9, color=TEXT)
    _style(ax, "Jitter vs. lag: lower-left is better", "Lag while moving (ms)", "Jitter while still (px RMS)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def fig_bars(labels, values, title, unit, path, fmt="{:.0f}", color=COLORS["One Euro"], xmax=None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(labels) + 1.3), dpi=200)
    y = np.arange(len(labels))[::-1]
    vals = np.nan_to_num(values)
    ax.barh(y, vals, height=0.55, color=color, zorder=3)
    for yi, v, raw_v in zip(y, vals, values):
        txt = "n/a" if np.isnan(raw_v) else fmt.format(raw_v) + unit
        ax.text(v, yi, "  " + txt, va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, labels)
    _style(ax, title)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlim(0, xmax if xmax else max(vals.max(), 1e-6) * 1.25)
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
    if not names:
        print("No videos in videos/eval. Record them first: python evaluation/record.py")
        return
    os.makedirs(RES_DIR, exist_ok=True)

    print("1/4 Detecting hands ...")
    dets = {n: detect_video(n, redetect) for n in names}
    fps = {n: 1.0 / float(np.median(np.diff(dets[n]["t"]))) for n in names}

    print("2/4 Tracking and accuracy ...")
    tracks, per = {}, {}
    for n in names:
        tracks[n] = {m: run_tracker(dets[n], p) for m, p in methods_for(fps[n]).items()}
        per[n] = {"detect_rate": float(np.mean(dets[n]["valid"])), "frames": int(len(dets[n]["valid"])),
                  "fps": fps[n]}
        for m, (pts, vis) in tracks[n].items():
            acc = accuracy(n, dets[n], pts, vis)
            e = acc["errors"]
            per[n][m] = dict(shown_rate=float(np.mean(~np.isnan(pts).any(axis=(1, 2)))),
                             n_gt=acc["n_gt"], missed=acc["missed"],
                             err_mean=float(e.mean()) if e.size else np.nan,
                             err_median=float(np.median(e)) if e.size else np.nan,
                             within_10px=float(np.mean(e <= GOOD_ERR)) if e.size else np.nan,
                             iou=float(np.nanmean(acc["ious"])) if acc["ious"].size else np.nan)

    print("3/4 Jitter / lag ...")
    still = "still" if "still" in names else None
    # lag needs smooth, continuous motion: slow_move first (fast motion blurs the hands, and the
    # resulting detection jumps dominate the alignment)
    moving = [n for n in ("slow_move", "fast_move") if n in names] or [n for n in names if n != "still"]
    lag_src = moving[0] if moving else None

    keep = still_mask(dets[still]["tips"], dets[still]["valid"]) if still else None
    still_frames = int(keep.sum()) if still else 0

    def jitter_lag(params_by_video):
        j = jitter_rms(*run_tracker(dets[still], params_by_video(still)), keep=keep) if still else np.nan
        if lag_src:
            raw_pts, _ = tracks[lag_src]["Raw"]
            pts, vis = run_tracker(dets[lag_src], params_by_video(lag_src))
            lg = lag_ms(raw_pts, pts, vis, dets[lag_src]["t"])
        else:
            lg = np.nan
        return dict(jitter=j, lag=lg)

    chosen = {m: jitter_lag(lambda n, m=m: methods_for(fps[n])[m]) for m in ("Raw", "EMA", "One Euro")}
    sweep = {
        "EMA": [dict(param=a, **jitter_lag(lambda n, a=a: ema_params(a, fps[n]))) for a in EMA_SWEEP],
        "One Euro": [dict(param=c, **jitter_lag(lambda n, c=c: dict(min_cutoff=c, beta=hr.EURO_BETA,
                                                                       d_cutoff=hr.EURO_D_CUTOFF)))
                     for c in EURO_SWEEP],
    }

    print("4/4 Speed and figures ...")
    spd = speed(names, dets, tracks)

    # ---- figures
    if still and lag_src:
        fig_tradeoff(sweep, chosen, os.path.join(RES_DIR, "fig_tradeoff.png"))
    fig_bars(names, np.array([per[n]["detect_rate"] * 100 for n in names]),
             "Both hands detected (% of frames)", "%", os.path.join(RES_DIR, "fig_detection.png"), xmax=115)
    fig_bars(names, np.array([per[n]["One Euro"]["err_median"] for n in names]),
             "Median fingertip error, One Euro (px)", " px", os.path.join(RES_DIR, "fig_error.png"), fmt="{:.1f}")
    stages = ["MediaPipe detection", "Tracking"] + [f"Filter: {k}" for k in spd["filter_ms"]]
    fig_bars(stages, np.array([spd["detect_ms"], spd["track_ms"], *spd["filter_ms"].values()]),
             "Time per frame (ms)", " ms", os.path.join(RES_DIR, "fig_speed.png"), fmt="{:.1f}")

    # ---- metrics.json
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, (float, np.floating)):
            return None if np.isnan(o) else round(float(o), 4)
        return o
    metrics = dict(videos=per, jitter_lag=chosen, sweep=sweep, speed=spd,
                   settings=dict(frame_width=hr.FRAME_WIDTH, euro_min_cutoff=hr.EURO_MIN_CUTOFF,
                                 euro_beta=hr.EURO_BETA, ema_weight=EMA_DEFAULT, hold_frames=hr.HOLD_FRAMES,
                                 still_video=still, lag_video=lag_src))
    with open(os.path.join(RES_DIR, "metrics.json"), "w") as f:
        json.dump(clean(metrics), f, indent=1)

    # ---- summary.md
    worst_filter = max(spd["filter_ms"].values()) if spd["filter_ms"] else 0
    fps_est = 1000 / (spd["detect_ms"] + spd["track_ms"] + worst_filter)
    fps_best = 1000 / (spd["detect_ms"] + spd["track_ms"] + min(spd["filter_ms"].values() or [0]))
    all_err = {m: np.concatenate([np.atleast_1d(per[n][m]["err_median"]) for n in names]) for m in tracks[names[0]]}
    L = ["# Evaluation results", "",
         f"Videos: {', '.join(names)}  |  processing width {hr.FRAME_WIDTH}px  |  "
         f"One Euro min_cutoff={hr.EURO_MIN_CUTOFF}, beta={hr.EURO_BETA}", "",
         "## Per scenario (One Euro, the program's current setting)", "",
         "| Scenario | Frames | Both hands detected | Frame shown | Annotated | Missed | Median error (px) | Mean error (px) | Tips within 10 px | IoU |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        r = per[n]["One Euro"]
        L.append(f"| {n} | {per[n]['frames']} | {per[n]['detect_rate']:.0%} | {r['shown_rate']:.0%} | {r['n_gt']} | "
                 f"{r['missed']} | {nanfmt(r['err_median'])} | {nanfmt(r['err_mean'])} | "
                 f"{nanfmt(r['within_10px'] * 100 if r['within_10px'] == r['within_10px'] else np.nan, '{:.0f}%')} | "
                 f"{nanfmt(r['iou'], '{:.2f}')} |")
    L += ["", "## Smoothing: jitter while still vs. lag while moving", "",
          f"Jitter measured on `{still}` ({still_frames} frames where the hands were really held still), "
          f"lag on `{lag_src}`.", "",
          "| Method | Jitter (px RMS) | Lag (ms) | Median error, all videos (px) |", "|---|---|---|---|"]
    for m in ("Raw", "EMA", "One Euro"):
        L.append(f"| {m} | {nanfmt(chosen[m]['jitter'], '{:.2f}')} | {nanfmt(chosen[m]['lag'], '{:.0f}')} | "
                 f"{nanfmt(float(np.nanmedian(all_err[m])) if np.isfinite(all_err[m]).any() else np.nan)} |")
    L += ["", "## Speed (this computer)", "",
          f"- MediaPipe detection: {spd['detect_ms']:.1f} ms/frame",
          f"- Tracking (One Euro): {spd['track_ms']:.3f} ms/frame"]
    L += [f"- Filter {k}: {v:.1f} ms/frame" for k, v in spd["filter_ms"].items()]
    L += [f"- Frame region covers {nanfmt(spd['frame_area'] * 100, '{:.0f}')}% of the image on average "
          f"({spd['n_filter_samples']} sampled frames)",
          f"- Estimated processing speed: about {fps_best:.0f} FPS with the fastest filter, "
          f"{fps_est:.0f} FPS with the slowest (camera capture and display not included)",
          "", "## Figures", "",
          "- `fig_tradeoff.png`: jitter vs. lag for EMA and One Euro at several settings",
          "- `fig_detection.png`: share of frames with both hands detected, per scenario",
          "- `fig_error.png`: median fingertip error per scenario",
          "- `fig_speed.png`: time per frame for each stage", ""]
    with open(os.path.join(RES_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))
    print("\nSaved to", RES_DIR)


if __name__ == "__main__":
    main()
