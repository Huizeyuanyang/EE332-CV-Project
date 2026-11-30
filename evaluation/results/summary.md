# Evaluation results

Videos: still, slow_move, fast_move, rotate, near_far  |  processing width 1280px  |  One Euro min_cutoff=1.2, beta=0.01

## Per scenario (One Euro, the program's current setting)

| Scenario | Frames | Both hands detected | Frame shown |
|---|---|---|---|
| still | 242 | 100% | 100% |
| slow_move | 301 | 100% | 100% |
| fast_move | 238 | 79% | 92% |
| rotate | 300 | 19% | 27% |
| near_far | 300 | 82% | 84% |

## Smoothing: jitter while still vs. lag while moving

Jitter measured on `still` (135 frames where the hands were really held still), lag on `slow_move`.

| Method | Jitter (px RMS) | Lag (ms) |
|---|---|---|
| Raw | 4.54 | 0 |
| EMA | 3.82 | 33 |
| One Euro | 3.42 | 29 |

## Speed (this computer)

- MediaPipe detection: 19.8 ms/frame
- Tracking (One Euro): 0.029 ms/frame
- Filter Invert: 4.1 ms/frame
- Filter Hacker: 8.9 ms/frame
- Filter Cyberpunk: 14.1 ms/frame
- Filter Comic: 28.8 ms/frame
- Frame region covers 7% of the image on average (32 sampled frames)
- Estimated processing speed: about 42 FPS with the fastest filter, 21 FPS with the slowest (camera capture and display not included)

## Figures

- `fig_tradeoff.png`: jitter vs. lag for EMA and One Euro at several settings
- `fig_detection.png`: share of frames with both hands detected, per scenario
- `fig_speed.png`: time per frame for each stage
