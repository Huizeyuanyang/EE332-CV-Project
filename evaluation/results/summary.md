# Evaluation results

Processing width 1280px  |  One Euro min_cutoff=1.2, beta=0.01  |  EMA weight 0.5

## Jitter and lag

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
- Estimated processing speed: about 42 FPS with the fastest filter, 21 FPS with the slowest (camera capture and display not included)
