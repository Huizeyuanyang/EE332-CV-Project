# Frame Shift: Real-Time Filters Inside a Hand-Made Frame

EE332 Introduction to Computer Vision, final project by Huiyuan Zhao and Taiyu Jin.

Make a frame in front of the webcam with the thumbs and index fingers of both hands. The four fingertips become the four corners of the frame. The image inside the frame is restyled by a filter, and the image outside the frame stays the same.

## Files

```
Project/
├── hand_region_mp.py     # main program: hand detection, fingertip tracking, frame construction
├── fancy_filters.py      # the four filters and the region compositing (mask, feathering, blending)
├── requirements.txt
├── models/               # MediaPipe hand model (downloaded automatically on the first run)
├── videos/               # optional test videos (set SOURCE to a video path to use one)
├── output/               # videos recorded with the r key (created automatically)
├── evaluation/           # scripts that measure jitter, lag and speed (see evaluation/README.md)
└── presentation/         # slides and scripts for the presentations
```

## Installation

Python 3 is required. Install the packages once:

```
pip install -r requirements.txt
```

## Running

```
python hand_region_mp.py
```

The webcam opens automatically. All settings (camera or video source, smoothing parameters, feathering, etc.) are at the top of `hand_region_mp.py`.

Keys:

- `1` to `4`: switch the filter (Invert, Hacker, Cyberpunk, Comic)
- `d`: show or hide the hand landmarks
- `r`: start or stop recording to `output/`
- `q`: quit

## How it works

Every webcam frame goes through five steps:

1. **Hand landmarks**: the MediaPipe Hand Landmarker (video mode) finds both hands and returns 21 landmarks per hand. Only point 4 (thumb tip) and point 8 (index fingertip) are used.
2. **Tracking**: the four fingertips are kept in a fixed order (A thumb, A index, B index, B thumb). When the hands cross, the order with the smaller distance to the last frame is kept. The positions are smoothed with a One Euro filter. If a hand is lost for a short time, the last frame is held for up to 6 frames and fades out.
3. **Frame construction**: the corners are connected in finger order, so a flipped hand gives a bowtie-shaped frame.
4. **Mask and blending**: an anti-aliased mask of the frame is feathered with a Gaussian blur, and only the bounding box of the frame is processed.
5. **Filter**: the selected filter is applied inside the frame and blended with the original image.

Steps 1 to 3 are in `hand_region_mp.py`, and steps 4 and 5 are in `fancy_filters.py`.
