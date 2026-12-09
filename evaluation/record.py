"""
Step 1: record the test videos.

Run:  python evaluation/record.py            (records every scenario in order)
      python evaluation/record.py still rotate  (re-records only these scenarios)

For each scenario a live preview opens with an instruction at the top:
  SPACE  start (3-second countdown, then it records automatically)
  s      skip this scenario
  q      quit
Videos are saved to videos/eval/<scenario>.mp4, together with <scenario>_times.json
(the capture time of every frame, so the smoothing filters see the real frame timing).
Frames are saved exactly as the main program would process them: mirrored and resized
to FRAME_WIDTH, with no filter and no overlay.
"""
import json
import os
import sys
import time

import cv2

from common import SCENARIOS, VIDEO_DIR, hr, times_path, video_path

CAMERA = 0


def put_lines(img, lines, color=(255, 255, 255)):
    y = 34
    for line in lines:
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        y += 34


def grab(cap):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Cannot read from the camera")
    if hr.MIRROR:
        frame = cv2.flip(frame, 1)
    scale = hr.FRAME_WIDTH / frame.shape[1]
    return cv2.resize(frame, None, fx=scale, fy=scale)


def record_one(cap, name, seconds, instruction):
    """Returns 'done', 'skip' or 'quit'."""
    while True:                                   # preview, wait for SPACE
        frame = grab(cap)
        hud = frame.copy()
        put_lines(hud, [f"[{name}] {instruction}", "SPACE: start    s: skip    q: quit"])
        cv2.imshow("record", hud)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            break
        if key == ord("s"):
            return "skip"
        if key == ord("q"):
            return "quit"

    t_end = time.time() + 3                       # countdown
    while time.time() < t_end:
        hud = grab(cap)
        put_lines(hud, [f"[{name}] get ready... {int(t_end - time.time()) + 1}"], (0, 255, 255))
        cv2.imshow("record", hud)
        cv2.waitKey(1)

    os.makedirs(VIDEO_DIR, exist_ok=True)
    frame = grab(cap)
    H, W = frame.shape[:2]
    writer = cv2.VideoWriter(video_path(name), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    times = []
    t0 = time.perf_counter()
    while True:
        t = time.perf_counter() - t0
        if t > seconds:
            break
        writer.write(frame)
        times.append(t)
        hud = frame.copy()
        put_lines(hud, [f"[{name}] REC {seconds - t:4.1f}s   {instruction}"], (0, 0, 255))
        cv2.imshow("record", hud)
        cv2.waitKey(1)
        frame = grab(cap)
    writer.release()
    with open(times_path(name), "w") as f:
        json.dump([round(x, 5) for x in times], f)
    fps = len(times) / max(times[-1], 1e-6)
    print(f"  saved {name}.mp4: {len(times)} frames, {fps:.1f} fps")
    return "done"


def main():
    wanted = sys.argv[1:]
    todo = [s for s in SCENARIOS if not wanted or s[0] in wanted]
    if wanted and len(todo) != len(wanted):
        names = [s[0] for s in SCENARIOS]
        print("Unknown scenario name. Choose from:", ", ".join(names))
        return
    cap = cv2.VideoCapture(CAMERA)
    if not cap.isOpened():
        raise RuntimeError("Cannot open the camera (is another program using it?)")
    try:
        for name, seconds, instruction in todo:
            print(f"{name}: {instruction}")
            if record_one(cap, name, seconds, instruction) == "quit":
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("Recordings are in", VIDEO_DIR)


if __name__ == "__main__":
    main()
