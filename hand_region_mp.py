"""
Frame Shift: frame a region of the webcam image with two hands and restyle only that region.

Pipeline per frame: MediaPipe hand landmarks -> thumb and index tips of both hands form a quad
-> One Euro smoothing and tracking -> filter inside the quad (fancy_filters.py).

Run: python hand_region_mp.py
Keys: 1-4 switch filter, d toggle hand skeleton, r start/stop recording, q quit.
"""
import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp

from fancy_filters import FILTERS, apply_region_filter, draw_outline

HERE = os.path.dirname(os.path.abspath(__file__))

# --- Settings ---------------------------------------------------------------
SOURCE = 0              # camera index or video path
MIRROR = True           # flip horizontally like a mirror
FRAME_WIDTH = 1280      # frames are resized to this width before processing
EURO_MIN_CUTOFF = 1.2   # One Euro: lower = smoother when still
EURO_BETA = 0.01        # One Euro: higher = less lag when moving
EURO_D_CUTOFF = 1.0
HOLD_FRAMES = 6         # keep and fade the frame for this many frames after hands are lost
FEATHER = 9             # Gaussian kernel size for the soft mask edge
DRAW_OUTLINE = True
OUTLINE_COLOR_A = (255, 0, 255)
OUTLINE_COLOR_B = (255, 255, 0)
OUTLINE_THICKNESS = 3
OUTLINE_OFFSET = 3
START_FILTER = 2        # key of the filter used at start
MIN_CONFIDENCE = 0.5
ALLOW_CROSS = True      # allow a self-intersecting (bowtie) quad

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(HERE, "models", "hand_landmarker.task")

THUMB_TIP, INDEX_TIP = 4, 8     # MediaPipe landmark indices


def ensure_model():
    """Download the MediaPipe hand model on first run."""
    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        print("Downloading hand landmark model ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download finished:", MODEL_PATH)


class HandDetector:
    """MediaPipe Hand Landmarker in VIDEO mode (reuses tracking between frames)."""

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
        """Return a list of (21, 2) landmark arrays in pixel coordinates."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode needs strictly increasing timestamps
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)
        self.last_ts = ts
        result = self.landmarker.detect_for_video(image, ts)
        return [np.array([[p.x * w, p.y * h] for p in hand]) for hand in result.hand_landmarks]

    def close(self):
        self.landmarker.close()


def get_tips(hands):
    """Quad corners [A thumb, A index, B index, B thumb], hand A being the left one on screen."""
    if len(hands) < 2:
        return None
    a, b = sorted(hands[:2], key=lambda h: h[[THUMB_TIP, INDEX_TIP], 0].mean())
    return np.vstack([[a[THUMB_TIP], a[INDEX_TIP]], [b[INDEX_TIP], b[THUMB_TIP]]])


HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
                    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def draw_hands(img, hands):
    """Debug overlay: hand skeleton, with the thumb and index tips in red."""
    for pts in hands:
        p = np.int32(pts)
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, tuple(p[a]), tuple(p[b]), (0, 255, 0), 1, cv2.LINE_AA)
        for i, q in enumerate(p):
            r, color = (6, (0, 0, 255)) if i in (THUMB_TIP, INDEX_TIP) else (2, (255, 255, 255))
            cv2.circle(img, tuple(q), r, color, -1)


class OneEuroFilter:
    """One Euro filter (Casiez et al. 2012): a low-pass filter whose cutoff rises with speed,
    so the output is steady when the hand is still and follows quickly when it moves."""

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self):
        self.x_prev = self.dx_prev = self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        # Smoothing factor of a first-order low-pass filter for this cutoff and time step
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, float)
        if self.x_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x, np.zeros_like(x), t
            return x.copy()
        dt = max(t - self.t_prev, 1e-6)
        # Smoothed speed sets the cutoff for the position
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat.copy()


class TipTracker:
    """Smooths the four corners over time and keeps each corner tied to the same fingertip.

    update() returns (points, visibility). When detection drops, the last points are held for
    `hold` frames while visibility fades to 0.
    """

    def __init__(self, hold, **euro_kwargs):
        self.filter = OneEuroFilter(**euro_kwargs)
        self.hold = hold
        self.pts = None
        self.missing = 0

    def update(self, det, diag, t):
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

        # The hands are sorted left to right, so crossing them swaps A and B.
        # Keep whichever order (normal or swapped) is closer to the last frame.
        best = min([(0, 1, 2, 3), (3, 2, 1, 0)],
                   key=lambda p: np.linalg.norm(self.pts - det[list(p)], axis=1).sum())
        det = det[list(best)]
        # A large jump means a new pair of hands: restart smoothing instead of sliding over
        if np.linalg.norm(self.pts - det, axis=1).mean() > 0.25 * diag:
            self.filter.reset()
        self.pts = self.filter(det, t)
        return self.pts, 1.0


def order_quad(pts):
    """Keep the tracked order (a flipped hand gives a bowtie), or sort corners by angle."""
    if ALLOW_CROSS:
        return pts
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return pts[np.argsort(ang)]


class HandFrameMP:
    """Detection, tracking and region filtering for one frame."""

    def __init__(self, detector=None):
        self.detector = detector or HandDetector()
        self.tracker = TipTracker(HOLD_FRAMES, min_cutoff=EURO_MIN_CUTOFF,
                                  beta=EURO_BETA, d_cutoff=EURO_D_CUTOFF)

    def process(self, frame, filt):
        """Return (output frame, info with the detected hands and the quad or None)."""
        H, W = frame.shape[:2]
        hands = self.detector.detect(frame)
        pts, vis = self.tracker.update(get_tips(hands), np.hypot(W, H), time.perf_counter())

        out, quad = frame, None
        if pts is not None:
            quad = order_quad(pts)
            # Ignore quads smaller than 0.5% of the image
            out, ok = apply_region_filter(frame, quad, filt, FEATHER, min_area=0.005 * H * W, visibility=vis)
            if ok:
                if DRAW_OUTLINE and vis > 0.5:
                    draw_outline(out, quad, OUTLINE_COLOR_A, OUTLINE_COLOR_B, OUTLINE_THICKNESS, OUTLINE_OFFSET)
            else:
                quad = None
        return out, {"hands": hands, "quad": quad}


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
        # HUD (on-screen text and skeleton) is drawn on a copy, so recordings stay clean
        fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
        t_last = now
        hud = out.copy()
        if show_hands:
            draw_hands(hud, info["hands"])
        status = "tracking" if info["quad"] is not None else f"hands: {len(info['hands'])}/2"
        cv2.putText(hud, f"{name}  |  {status}  |  {fps:.0f} FPS", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if writer is not None:
            writer.write(out)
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
