"""
Step 2: click the true fingertip positions (ground truth) on a few frames of each video.

Run:  python evaluation/annotate.py           (all videos that still have frames to annotate)
      python evaluation/annotate.py still     (only this video)

For each video, N_ANNOTATE frames spread over the clip are shown one by one.
Click the 4 fingertips in any order: both THUMB tips and both INDEX fingertips
(click the very end of each finger, where the main program puts its corner).
  left click   add a point (a 3x magnifier follows the mouse in the top-right corner)
  right click  remove the last point
  SPACE/ENTER  accept the frame (needs exactly 4 points)
  n            not all 4 fingertips are visible in this frame -> mark it and go on
  b            go back to the previous frame
  q            save and quit (progress is saved after every frame, so you can resume later)
Results are saved to evaluation/annotations/<video>.json
"""
import sys

import cv2
import numpy as np

from common import annotation_frames, available_videos, load_annotations, save_annotations, video_path

MAX_DISPLAY_WIDTH = 1280      # frames wider than this are shown scaled down (clicks are mapped back)
ZOOM, ZOOM_HALF = 3, 40       # magnifier: 3x zoom of an 80x80 pixel area


class Clicker:
    def __init__(self):
        self.points = []          # in original frame coordinates
        self.mouse = (0, 0)
        self.scale = 1.0

    def on_mouse(self, event, x, y, flags, param):
        self.mouse = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and len(self.points) < 4:
            self.points.append((x / self.scale, y / self.scale))
        elif event == cv2.EVENT_RBUTTONDOWN and self.points:
            self.points.pop()


def render(frame, clicker, title_lines):
    view = cv2.resize(frame, None, fx=clicker.scale, fy=clicker.scale) if clicker.scale != 1 else frame.copy()
    for i, (x, y) in enumerate(clicker.points):
        p = (int(round(x * clicker.scale)), int(round(y * clicker.scale)))
        cv2.circle(view, p, 6, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(view, p, (0, 255, 255), cv2.MARKER_CROSS, 10, 1)
        cv2.putText(view, str(i + 1), (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # magnifier around the mouse
    H, W = view.shape[:2]
    mx, my = clicker.mouse
    x0, y0 = int(np.clip(mx - ZOOM_HALF, 0, W - 2 * ZOOM_HALF)), int(np.clip(my - ZOOM_HALF, 0, H - 2 * ZOOM_HALF))
    crop = view[y0:y0 + 2 * ZOOM_HALF, x0:x0 + 2 * ZOOM_HALF]
    if crop.size:
        mag = cv2.resize(crop, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
        cv2.drawMarker(mag, ((mx - x0) * ZOOM, (my - y0) * ZOOM), (0, 255, 0), cv2.MARKER_CROSS, 24, 1)
        view[0:mag.shape[0], W - mag.shape[1]:W] = mag
        cv2.rectangle(view, (W - mag.shape[1], 0), (W - 1, mag.shape[0] - 1), (255, 255, 255), 1)

    y = 28
    for line in title_lines:
        cv2.putText(view, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(view, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        y += 28
    return view


def annotate_video(name):
    """Returns False if the user pressed q."""
    cap = cv2.VideoCapture(video_path(name))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = annotation_frames(n)
    ann = load_annotations(name)
    todo = [i for i in frames if i not in ann]
    if not todo:
        print(f"{name}: already fully annotated ({len(frames)} frames)")
        return True

    win = "annotate"
    clicker = Clicker()
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, clicker.on_mouse)

    pos = frames.index(todo[0])
    while 0 <= pos < len(frames):
        idx = frames[pos]
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            pos += 1
            continue
        clicker.scale = min(1.0, MAX_DISPLAY_WIDTH / frame.shape[1])
        prev = ann.get(idx)
        clicker.points = [] if prev is None else [tuple(p) for p in prev]
        done = sum(1 for i in frames if i in ann)
        while True:
            lines = [f"{name}  frame {idx}   ({done}/{len(frames)} done)   points: {len(clicker.points)}/4",
                     "click 2 thumb tips + 2 index tips | right-click undo | SPACE accept | n not visible | b back | q quit"]
            cv2.imshow(win, render(frame, clicker, lines))
            key = cv2.waitKey(20) & 0xFF
            if key in (ord(" "), 13) and len(clicker.points) == 4:
                ann[idx] = np.array(clicker.points)
                save_annotations(name, ann)
                pos += 1
                break
            if key == ord("n"):
                ann[idx] = None
                save_annotations(name, ann)
                pos += 1
                break
            if key == ord("b"):
                pos = max(0, pos - 1)
                break
            if key == ord("q"):
                cap.release()
                return False
    cap.release()
    print(f"{name}: done, saved {sum(1 for i in frames if i in ann)} frames")
    return True


def main():
    names = sys.argv[1:] or available_videos()
    if not names:
        print("No videos found. Record them first: python evaluation/record.py")
        return
    for name in names:
        if not annotate_video(name):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
