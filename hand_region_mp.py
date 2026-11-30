"""
Finger frame: the thumb tips and index fingertips of both hands form a quadrilateral.
A filter is applied inside the frame and the rest of the image is left unchanged (real time).

Per-frame pipeline (and the method used in each step):
  1. MediaPipe Hand Landmarker: a palm detection network finds the hands, then a landmark
     network regresses 21 keypoints per hand. Keypoint 4 (thumb tip) and keypoint 8
     (index fingertip) are kept, giving 4 points for two hands
  2. Cross-frame tracking: identity-preserving matching + One Euro Filter smoothing,
     reuse the previous frame (fading out) during short dropouts       (TipTracker)
  3. Connect the four points in a fixed finger order (may self-intersect into a bowtie),
     or sort them by angle around the centroid for a non-crossing quad (order_quad)
  4. Quad -> mask (fillPoly) -> Gaussian blur feathering -> filter inside, original outside
                                                                       (apply_region_filter, in fancy_filters.py)
  5. Filters (all in fancy_filters.py): 1 invert, 2~4 (hacker / cyberpunk / comic halftone)

Gesture: open the thumb and index finger of both hands so the four fingertips form a frame
(hands can face any direction).

Keys:
  1~4  switch filter
  d    show / hide hand landmarks
  r    start / stop recording, saved to output/
  q    quit
"""
import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp

from fancy_filters import FILTERS, apply_region_filter, draw_outline

HERE = os.path.dirname(os.path.abspath(__file__))

# ===========================================================================
# Settings: edit these values, then run
# ===========================================================================
SOURCE = 0              # 0 = default webcam; or a video path, e.g. "videos/hands.mp4"
MIRROR = True           # mirror the image (feels like a mirror when using a webcam)
FRAME_WIDTH = 1280       # processing resolution (width); smaller is faster
# One Euro Filter for fingertip smoothing (Casiez et al., CHI 2012):
#   smaller EURO_MIN_CUTOFF -> steadier when still but more lag; larger EURO_BETA -> follows fast motion more tightly
EURO_MIN_CUTOFF = 1.2
EURO_BETA = 0.01
EURO_D_CUTOFF = 1.0
HOLD_FRAMES = 6         # max number of frames to reuse the last result when detection fails (fades out meanwhile)
FEATHER = 9             # Gaussian kernel size (odd, pixels) used to soften the frame edge; 0 or 1 means a hard edge
DRAW_OUTLINE = True     # draw an offset two-color outline around the frame
OUTLINE_COLOR_A = (255, 0, 255)   # magenta (BGR)
OUTLINE_COLOR_B = (255, 255, 0)   # cyan (BGR)
OUTLINE_THICKNESS = 3
OUTLINE_OFFSET = 3      # how many pixels the two outline colors are offset from each other
START_FILTER = 2        # filter used at startup (1~4)
MIN_CONFIDENCE = 0.5    # MediaPipe detection / tracking confidence threshold
ALLOW_CROSS = True      # True: fixed connection order by finger identity; crossing hands gives a bowtie
                        # False: sort by angle, always a non-crossing quad (original behavior)
# ===========================================================================

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(HERE, "models", "hand_landmarker.task")

THUMB_TIP, INDEX_TIP = 4, 8     # indices of the thumb tip and index fingertip among MediaPipe's 21 hand keypoints


# ---------------------------------------------------------------------------
# 1. MediaPipe hand landmark detection
# ---------------------------------------------------------------------------
def ensure_model():
    """Download the model file if it does not exist (about 7.5 MB, only needed once)"""
    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        print("Downloading hand landmark model ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download finished:", MODEL_PATH)


class HandDetector:
    def __init__(self):
        ensure_model()
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=MIN_CONFIDENCE,
            min_hand_presence_confidence=MIN_CONFIDENCE,
            min_tracking_confidence=MIN_CONFIDENCE,
        )
        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self.last_ts = -1

    def detect(self, frame_bgr):
        """Return a list with one 21x2 array of pixel coordinates per hand (at most two hands)"""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)   # VIDEO mode requires strictly increasing timestamps
        self.last_ts = ts
        result = self.landmarker.detect_for_video(image, ts)
        return [np.array([[p.x * w, p.y * h] for p in hand]) for hand in result.hand_landmarks]

    def close(self):
        self.landmarker.close()


def get_tips(hands):
    """If both hands are detected, return 4x2 fingertip coordinates (two thumb tips + two index tips); otherwise None"""
    if len(hands) < 2:
        return None
    # Fixed order [hand A thumb, hand A index, hand B index, hand B thumb]; hand A is the one further left in the image
    a, b = sorted(hands[:2], key=lambda h: h[[THUMB_TIP, INDEX_TIP], 0].mean())
    return np.vstack([[a[THUMB_TIP], a[INDEX_TIP]], [b[INDEX_TIP], b[THUMB_TIP]]])


# Hand skeleton connections, only used for drawing the debug view
HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
                    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def draw_hands(img, hands):
    for pts in hands:
        p = np.int32(pts)
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, tuple(p[a]), tuple(p[b]), (0, 255, 0), 1, cv2.LINE_AA)
        for i, q in enumerate(p):
            r, color = (6, (0, 0, 255)) if i in (THUMB_TIP, INDEX_TIP) else (2, (255, 255, 255))
            cv2.circle(img, tuple(q), r, color, -1)


# ---------------------------------------------------------------------------
# 2. Cross-frame tracking
# ---------------------------------------------------------------------------
class OneEuroFilter:
    """One Euro Filter: an adaptive low-pass filter, applied element-wise to a numpy array.

    The cutoff frequency rises with the (smoothed) speed of the signal:
    when the hand is still the cutoff is low (strong smoothing, no jitter);
    when it moves fast the cutoff is high (little lag).
    """

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self):
        self.x_prev = self.dx_prev = self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x, np.zeros_like(x), t
            return x.copy()
        dt = max(t - self.t_prev, 1e-6)
        # 1) smooth the speed
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        # 2) the faster the motion, the higher the cutoff
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat.copy()


class TipTracker:
    def __init__(self, hold, **euro_kwargs):
        self.filter = OneEuroFilter(**euro_kwargs)
        self.hold = hold
        self.pts = None
        self.missing = 0

    def update(self, det, diag, t):
        """Return (smoothed 4x2 points or None, visibility 0~1).

        Visibility is 1 while the hands are detected and fades towards 0 during a short dropout.
        """
        if det is None:
            self.missing += 1
            if self.pts is None or self.missing > self.hold:
                self.pts = None
                self.filter.reset()
                return None, 0.0
            return self.pts, 1.0 - self.missing / (self.hold + 1)

        det = np.asarray(det, float)
        self.missing = 0
        if self.pts is None:
            self.filter.reset()
            self.pts = self.filter(det, t)
            return self.pts, 1.0

        # Thumb / index identity comes from MediaPipe and must not be swapped; only the order
        # of the two hands can change, so compare just "no swap" and "swap hands" and pick
        # the one with the smaller total distance
        # (this keeps point identity stable across frames, so the connection order stays
        #  the same when the hands cross, which is what produces the bowtie)
        best = min([(0, 1, 2, 3), (3, 2, 1, 0)],
                   key=lambda p: np.linalg.norm(self.pts - det[list(p)], axis=1).sum())
        det = det[list(best)]
        if np.linalg.norm(self.pts - det, axis=1).mean() > 0.25 * diag:
            self.filter.reset()                  # jumped too far: treat as a re-appearance and reset
        self.pts = self.filter(det, t)
        return self.pts, 1.0


def order_quad(pts):
    """Decide the order in which the four points are connected

    ALLOW_CROSS=True: connect by finger identity, thumb A -> index A -> index B -> thumb B -> back to thumb A.
      When the hands are symmetric (e.g. both thumbs below, both index fingers above) this is a normal quad;
      when the hands cross / flip, two edges intersect and it becomes a bowtie (two opposite triangles).
    ALLOW_CROSS=False: sort by angle around the centroid, guaranteeing a non-crossing quad.
    """
    if ALLOW_CROSS:
        return pts
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return pts[np.argsort(ang)]


# ---------------------------------------------------------------------------
# 3. Full per-frame processing
# ---------------------------------------------------------------------------
class HandFrameMP:
    def __init__(self, detector=None):
        self.detector = detector or HandDetector()
        self.tracker = TipTracker(HOLD_FRAMES, min_cutoff=EURO_MIN_CUTOFF,
                                  beta=EURO_BETA, d_cutoff=EURO_D_CUTOFF)

    def process(self, frame, filt):
        H, W = frame.shape[:2]
        hands = self.detector.detect(frame)
        pts, vis = self.tracker.update(get_tips(hands), np.hypot(W, H), time.perf_counter())

        out, quad = frame, None
        if pts is not None:
            quad = order_quad(pts)
            out, ok = apply_region_filter(frame, quad, filt, FEATHER, min_area=0.005 * H * W, visibility=vis)
            if ok:
                if DRAW_OUTLINE and vis > 0.5:
                    draw_outline(out, quad, OUTLINE_COLOR_A, OUTLINE_COLOR_B, OUTLINE_THICKNESS, OUTLINE_OFFSET)
            else:
                quad = None
        return out, {"hands": hands, "quad": quad}


# ---------------------------------------------------------------------------
# 4. Main loop
# ---------------------------------------------------------------------------
def main():
    src = SOURCE
    if isinstance(src, str) and not os.path.isabs(src):
        src = os.path.join(HERE, src)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input: {SOURCE} (camera is busy, or the video path is wrong)")

    proc = HandFrameMP()
    filter_id = START_FILTER
    show_hands = True
    writer = None
    fps, t_last = 0.0, time.time()

    print(__doc__)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if MIRROR:
            frame = cv2.flip(frame, 1)
        scale = FRAME_WIDTH / frame.shape[1]
        frame = cv2.resize(frame, None, fx=scale, fy=scale)
        H, W = frame.shape[:2]

        name, filt = FILTERS[filter_id]
        out, info = proc.process(frame, filt)

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
        t_last = now
        hud = out.copy()
        if show_hands:
            draw_hands(hud, info["hands"])
        status = "tracking" if info["quad"] is not None else f"hands: {len(info['hands'])}/2"
        cv2.putText(hud, f"{name}  |  {status}  |  {fps:.0f} FPS", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if writer is not None:
            writer.write(out)                      # the recorded video has no landmarks or text
            cv2.circle(hud, (W - 20, 20), 8, (0, 0, 255), -1)
        cv2.imshow("Hand Region Filter (MediaPipe)", hud)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif ord("1") <= key < ord("1") + len(FILTERS):
            filter_id = key - ord("0")
        elif key == ord("d"):
            show_hands = not show_hands
        elif key == ord("r"):
            if writer is None:
                os.makedirs(os.path.join(HERE, "output"), exist_ok=True)
                path = os.path.join(HERE, "output", time.strftime("rec_mp_%Y%m%d_%H%M%S.mp4"))
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20, (W, H))
                print("Recording started:", path)
            else:
                writer.release()
                writer = None
                print("Recording saved")

    if writer is not None:
        writer.release()
    cap.release()
    proc.detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
