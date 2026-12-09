# Evaluation

These scripts measure how well the hand and frame part (`hand_region_mp.py`) works: detection rate, jitter, lag and speed. They only call the detection and tracking code of the main program and do not change it.

## Step 1: record the test videos (about 5 minutes)

```
python evaluation/record.py
```

The script asks for 6 short videos, 8 to 10 seconds each. Press the space bar before each one, and recording starts after a 3-second countdown.

| Scenario | What to do |
|---|---|
| `still` | Make the frame with both hands and hold them as still as possible (for jitter) |
| `slow_move` | Keep the frame and move it slowly left, right, up and down (for lag) |
| `fast_move` | Keep the frame and move it quickly in different directions |
| `rotate` | Rotate the frame, tilt the hands, and cross them into a bowtie |
| `near_far` | Move the frame slowly toward the camera, then away |
| `dim` | Turn off some lights, then move the frame slowly |

- Press `s` to skip a scenario and `q` to quit.
- To record only some scenarios again: `python evaluation/record.py still dim`
- The videos are saved to `videos/eval/` and are not uploaded to GitHub.

## Step 2: run the analysis (about 1 to 2 minutes)

```
python evaluation/run_eval.py
```

The results are saved to `evaluation/results/`:

| File | Content |
|---|---|
| `summary.md` | Tables with all the results |
| `fig_tradeoff.png` | Jitter vs. lag for EMA and the One Euro filter at several settings (lower-left is better) |
| `fig_detection.png` | Share of frames in which both hands are detected, for each scenario |
| `fig_speed.png` | Time per frame for each stage: detection, tracking and the four filters |
| `metrics.json` | All the raw numbers |

The MediaPipe detection results are cached, so running the analysis again is fast. If a video is recorded again, it is detected again automatically. To force a new detection on every video, add `--redetect`.

## Metrics

- **Detection rate**: share of frames in which both hands are detected.
- **Frame shown**: share of frames in which the frame is drawn in the output. It is usually higher than the detection rate, because the last frame is held for a short time when a hand is lost.
- **Jitter**: how much the corners move around their short-time (0.5 s) average position while the hands are still, in pixels (RMS). Measured on the `still` video.
- **Lag**: how many milliseconds the smoothed corners fall behind the raw corners while the hands move. Measured on the `slow_move` video.
- **Smoothing methods**: Raw (no smoothing), EMA (fixed weight 0.5, used in our first version) and One Euro (used in the final version).
- **Speed**: time per frame on the computer that runs the script. The estimated frame rate does not include camera capture and display, so the real frame rate is a little lower.
