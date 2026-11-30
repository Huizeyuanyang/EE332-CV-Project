# Evaluation results

Videos: still, slow_move, fast_move, rotate, near_far  |  processing width 1280px  |  One Euro min_cutoff=1.2, beta=0.01

## Per scenario (One Euro, the program's current setting)

| Scenario | Frames | Both hands detected | Frame shown | Annotated | Missed | Median error (px) | Mean error (px) | Tips within 10 px | IoU |
|---|---|---|---|---|---|---|---|---|---|
| still | 242 | 100% | 100% | 0 | 0 | n/a | n/a | n/a | n/a |
| slow_move | 301 | 100% | 100% | 0 | 0 | n/a | n/a | n/a | n/a |
| fast_move | 238 | 79% | 92% | 0 | 0 | n/a | n/a | n/a | n/a |
| rotate | 300 | 19% | 27% | 0 | 0 | n/a | n/a | n/a | n/a |
| near_far | 300 | 82% | 84% | 0 | 0 | n/a | n/a | n/a | n/a |

## Smoothing: jitter while still vs. lag while moving

Jitter measured on `still` (135 frames where the hands were really held still), lag on `slow_move`.

| Method | Jitter (px RMS) | Lag (ms) | Median error, all videos (px) |
|---|---|---|---|
| Raw | 4.54 | 0 | n/a |
| EMA | 3.82 | 33 | n/a |
| One Euro | 3.42 | 29 | n/a |

## Speed (this computer)

- MediaPipe detection: 19.8 ms/frame
- Tracking (One Euro): 0.027 ms/frame
- Filter Invert: 3.6 ms/frame
- Filter Hacker: 7.9 ms/frame
- Filter Cyberpunk: 10.9 ms/frame
- Filter Comic: 23.8 ms/frame
- Frame region covers 7% of the image on average (32 sampled frames)
- Estimated processing speed: about 43 FPS with the fastest filter, 23 FPS with the slowest (camera capture and display not included)

## Figures

- `fig_tradeoff.png`: jitter vs. lag for EMA and One Euro at several settings
- `fig_detection.png`: share of frames with both hands detected, per scenario
- `fig_error.png`: median fingertip error per scenario
- `fig_speed.png`: time per frame for each stage
