q"""
手指取景框：两只手的拇指尖和食指尖围出一个四边形，框内加滤镜，框外保持原样（实时）

每一帧的流程（每一步用的方法）：
  1. MediaPipe Hand Landmarker：先用手掌检测网络找到手，再用关键点网络回归 21 个关键点
     取 4 号点（拇指尖）和 8 号点（食指尖），两只手一共 4 个点
  2. 跨帧跟踪：最近邻匹配 + 指数平滑，短暂丢失时沿用上一帧        （TipTracker）
  3. 四个点按绕中心的角度排序，连成不交叉的四边形                  （order_quad）
  4. 四边形 -> 掩模（fillPoly）-> 高斯模糊羽化 -> 框内滤镜、框外原图 （apply_region_filter）
  5. 滤镜：1 反色，2~4 在 fancy_filters.py 里（黑客风 / 赛博朋克风 / 漫画网点风）

手势：两只手的拇指和食指张开，四个指尖围成一个框（手可以任意方向）。

按键：
  1~4  切换滤镜
  d    显示 / 隐藏手部关键点
  r    开始 / 停止录制，保存到 output/
  q    退出
"""
import itertools
import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp

from fancy_filters import FANCY_FILTERS

HERE = os.path.dirname(os.path.abspath(__file__))

# ===========================================================================
# 设置区：直接改这里，然后点运行
# ===========================================================================
SOURCE = 0              # 0 = 电脑默认摄像头；也可以写视频路径，例如 "videos/hands.mp4"
MIRROR = True           # 镜像显示（用摄像头时像照镜子一样）
FRAME_WIDTH = 640       # 处理分辨率（宽），越小越快
SMOOTH = 0.5            # 指尖平滑系数 0~1，越大越稳但跟随越慢
HOLD_FRAMES = 8         # 检测不到时，沿用上一帧结果的最大帧数
FEATHER = 9             # 框边缘的羽化程度（像素），0 表示硬边
START_FILTER = 2        # 启动时用哪个滤镜（1~4）
MIN_CONFIDENCE = 0.5    # MediaPipe 检测 / 跟踪的置信度阈值
# ===========================================================================

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(HERE, "models", "hand_landmarker.task")

THUMB_TIP, INDEX_TIP = 4, 8     # MediaPipe 手部 21 个关键点里，拇指尖和食指尖的编号


# ---------------------------------------------------------------------------
# 1. MediaPipe 手部关键点检测
# ---------------------------------------------------------------------------
def ensure_model():
    """模型文件不存在时自动下载（约 7.5 MB，只需下载一次）"""
    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        print("正在下载手部关键点模型 ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("下载完成：", MODEL_PATH)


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
        """返回列表，每只手是 21x2 的像素坐标数组（最多两只手）"""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.monotonic() * 1000), self.last_ts + 1)   # VIDEO 模式要求时间戳严格递增
        self.last_ts = ts
        result = self.landmarker.detect_for_video(image, ts)
        return [np.array([[p.x * w, p.y * h] for p in hand]) for hand in result.hand_landmarks]

    def close(self):
        self.landmarker.close()


def get_tips(hands):
    """两只手都检测到时，返回 4x2 的指尖坐标（两个拇指尖 + 两个食指尖）；否则返回 None"""
    if len(hands) < 2:
        return None
    return np.vstack([[h[THUMB_TIP], h[INDEX_TIP]] for h in hands[:2]])


# 手部骨架的连线，只用来画调试画面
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
# 2. 跨帧跟踪
# ---------------------------------------------------------------------------
class TipTracker:
    def __init__(self, smooth, hold):
        self.smooth = smooth
        self.hold = hold
        self.pts = None
        self.missing = 0

    def update(self, det, diag):
        if det is None:
            self.missing += 1
            if self.missing > self.hold:
                self.pts = None
            return self.pts

        det = np.asarray(det, float)
        self.missing = 0
        if self.pts is None:
            self.pts = det
            return self.pts

        # 4 个点只有 24 种对应方式，直接枚举，选总距离最小的
        best = min(itertools.permutations(range(4)),
                   key=lambda p: np.linalg.norm(self.pts - det[list(p)], axis=1).sum())
        det = det[list(best)]
        if np.linalg.norm(self.pts - det, axis=1).mean() > 0.25 * diag:
            self.pts = det                       # 跳得太远，认为是重新出现，直接重置
        else:
            self.pts = self.smooth * self.pts + (1 - self.smooth) * det
        return self.pts


def order_quad(pts):
    """四个点按绕中心的角度排序，保证连成不交叉的四边形"""
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return pts[np.argsort(ang)]


# ---------------------------------------------------------------------------
# 3. 滤镜和区域合成
# ---------------------------------------------------------------------------
def f_invert(img):
    return 255 - img





def apply_region_filter(frame, quad, filt, feather):
    """只在四边形区域里加滤镜，框外保持原样"""
    H, W = frame.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 255)
    if feather > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), feather / 2)

    x, y, w, h = cv2.boundingRect(np.round(quad).astype(np.int32))
    pad = feather * 2
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return frame

    roi = frame[y0:y1, x0:x1]
    styled = filt(roi)                               # 只对外接矩形做滤镜，省时间
    a = mask[y0:y1, x0:x1, None].astype(np.float32) / 255.0
    out = frame.copy()
    out[y0:y1, x0:x1] = (a * styled + (1 - a) * roi).astype(np.uint8)
    return out


# 按键 1~4：反色、黑客风、赛博朋克风、漫画网点风
FILTERS = {i + 1: f for i, f in enumerate([("Invert", f_invert), *FANCY_FILTERS.values()])}


# ---------------------------------------------------------------------------
# 4. 每一帧的完整处理
# ---------------------------------------------------------------------------
class HandFrameMP:
    def __init__(self, detector=None):
        self.detector = detector or HandDetector()
        self.tracker = TipTracker(SMOOTH, HOLD_FRAMES)

    def process(self, frame, filt):
        H, W = frame.shape[:2]
        hands = self.detector.detect(frame)
        pts = self.tracker.update(get_tips(hands), np.hypot(W, H))

        out, quad = frame, None
        if pts is not None:
            quad = order_quad(pts)
            if cv2.contourArea(quad.astype(np.float32)) > 0.005 * H * W:
                out = apply_region_filter(frame, quad, filt, FEATHER)
                cv2.polylines(out, [np.round(quad).astype(np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                quad = None
        return out, {"hands": hands, "quad": quad}


# ---------------------------------------------------------------------------
# 5. 主循环
# ---------------------------------------------------------------------------
def main():
    src = SOURCE
    if isinstance(src, str) and not os.path.isabs(src):
        src = os.path.join(HERE, src)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"打不开输入：{SOURCE}（摄像头被占用，或者视频路径不对）")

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
            writer.write(out)                      # 录制的视频里不带关键点和文字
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
                print("开始录制：", path)
            else:
                writer.release()
                writer = None
                print("录制已保存")

    if writer is not None:
        writer.release()
    cap.release()
    proc.detector.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
