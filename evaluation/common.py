"""
Shared settings and helpers for the evaluation scripts.

The evaluation only *calls* code from hand_region_mp.py (detection, fingertip extraction, tracking).
It never modifies the main program.
"""
import json
import os
import sys

import numpy as np

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(EVAL_DIR)
sys.path.insert(0, ROOT)

import hand_region_mp as hr          # noqa: E402  (needs ROOT on sys.path)

VIDEO_DIR = os.path.join(ROOT, "videos", "eval")       # test recordings (not uploaded to GitHub)
RES_DIR = os.path.join(EVAL_DIR, "results")            # metrics, tables, figures
CACHE_DIR = os.path.join(RES_DIR, "cache")             # cached MediaPipe detections

# Test scenarios: (name, seconds, what to do while recording)
SCENARIOS = [
    ("still",     8, "Frame with both hands and hold them as still as you can"),
    ("slow_move", 10, "Keep the frame and move it slowly: left/right, up/down"),
    ("fast_move", 8, "Keep the frame and move it quickly in different directions"),
    ("rotate",    10, "Rotate the frame, tilt the hands, cross them into a bowtie"),
    ("near_far",  10, "Move the frame slowly toward the camera, then away"),
    ("dim",       10, "Dim the lights (turn some off), then move the frame slowly"),
]
SCENARIO_NAMES = [s[0] for s in SCENARIOS]


def video_path(name):
    return os.path.join(VIDEO_DIR, f"{name}.mp4")


def times_path(name):
    return os.path.join(VIDEO_DIR, f"{name}_times.json")


def available_videos():
    """Scenario names whose video exists, in the order of SCENARIOS (plus any extra videos)."""
    if not os.path.isdir(VIDEO_DIR):
        return []
    found = {os.path.splitext(f)[0] for f in os.listdir(VIDEO_DIR) if f.endswith(".mp4")}
    ordered = [n for n in SCENARIO_NAMES if n in found]
    return ordered + sorted(found - set(ordered))


def load_times(name, n_frames, fps_fallback=30.0):
    """Capture timestamps (seconds) of each frame; falls back to a constant frame rate."""
    p = times_path(name)
    if os.path.exists(p):
        with open(p) as f:
            t = np.asarray(json.load(f), float)
        if len(t) >= n_frames:
            return t[:n_frames] - t[0]
    return np.arange(n_frames) / fps_fallback
