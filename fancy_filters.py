"""
三个风格化滤镜，用法和 hand_region.py 里的滤镜一样：输入一块 BGR 图像，返回同样大小的 BGR 图像。

  f_hacker     黑客风：绿色单色 + 亮绿边缘 + 下落的字符雨 + 扫描线
  f_cyberpunk  赛博朋克风：青/品红分离调色 + 霓虹边缘发光 + 色差 + 扫描线 + 随机故障条纹
  f_comic      漫画网点风：颜色量化 + 粗黑描边 + 半色调网点（Ben-Day dots）

用到的方法：
  Canny 边缘检测、膨胀、高斯模糊（发光）、颜色空间转换、查找表调色、
  通道平移（色差）、颜色量化、按格子求平均（半色调网点）
动画效果（字符雨、故障条纹）用当前时间计算，不需要保存状态。
"""
import time

import cv2
import numpy as np


def _hash(*xs):
    """把几个整数变成一个稳定的伪随机整数，用来给每一列字符雨定速度和起点"""
    h = 2166136261
    for x in xs:
        h = ((h ^ (int(x) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
    return h


def _scanlines(img, strength=0.25, period=3):
    """每隔几行压暗一行，模拟显示器扫描线"""
    out = img.astype(np.float32)
    out[::period] *= (1 - strength)
    return out


# ---------------------------------------------------------------------------
# 1. 黑客风
# ---------------------------------------------------------------------------
CHARS = "0123456789ABCDEF<>/\\{}[]#$%&*+=?"


def f_hacker(img, cell=12):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)                                  # 拉开对比度

    # 底图：压暗的绿色单色画面
    base = np.zeros_like(img, dtype=np.float32)
    base[:, :, 1] = gray * 0.55
    base[:, :, 0] = gray * 0.08
    base[:, :, 2] = gray * 0.08

    # 亮绿色边缘
    edges = cv2.Canny(gray, 60, 140)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    base[edges > 0] = (60, 255, 90)

    out = np.clip(_scanlines(base, 0.35, 3), 0, 255).astype(np.uint8)   # putText 只能画在 uint8 上

    # 字符雨：每一列有自己的速度和起点，头部最亮，尾巴逐渐变暗
    t = time.time()
    rows, cols = h // cell + 1, w // cell + 1
    tail = max(6, rows // 2)
    for c in range(cols):
        hc = _hash(c)
        speed = 4 + hc % 9                                         # 每秒下落多少行
        head = int(t * speed + (hc >> 8) % 97) % (rows + tail)
        for k in range(tail):
            r = head - k
            if 0 <= r < rows:
                ch = CHARS[_hash(c, r, int(t * 8) if k == 0 else int(t * 2)) % len(CHARS)]
                fade = 1.0 - k / tail
                color = (180, 255, 180) if k == 0 else (0, int(230 * fade), int(40 * fade))
                cv2.putText(out, ch, (c * cell, r * cell + cell - 2),
                            cv2.FONT_HERSHEY_PLAIN, cell / 14, color, 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# 2. 赛博朋克风
# ---------------------------------------------------------------------------
def _cyber_lut():
    """调色查找表：暗部偏深蓝紫，中间调偏品红，亮部偏青"""
    x = np.arange(256, dtype=np.float32) / 255
    b = 255 * np.clip(0.35 + 0.65 * x, 0, 1)
    g = 255 * np.clip(1.4 * (x - 0.45), 0, 1)
    r = 255 * np.clip(np.sin(np.pi * x) * 0.9 + 0.15 * x, 0, 1)
    return np.stack([b, g, r], axis=1).astype(np.uint8)


CYBER_LUT = _cyber_lut()


def f_cyberpunk(img):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    graded = CYBER_LUT[gray].astype(np.float32)                     # 用亮度查表上色
    graded = 0.75 * graded + 0.25 * img.astype(np.float32)          # 保留一点原来的颜色

    # 霓虹边缘发光：边缘上色后高斯模糊，再叠加回去
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 50, 130)
    neon = np.zeros((h, w, 3), np.float32)
    neon[edges > 0] = (255, 80, 255)                                # 品红
    neon[:, :w // 2][edges[:, :w // 2] > 0] = (255, 255, 60)        # 左半边青色
    glow = cv2.GaussianBlur(neon, (0, 0), 4) * 2.0 + neon
    out = graded + glow

    # 色差：红通道往右挪、蓝通道往左挪
    s = max(2, w // 120)
    out[:, :, 2] = np.roll(out[:, :, 2], s, axis=1)
    out[:, :, 0] = np.roll(out[:, :, 0], -s, axis=1)

    out = _scanlines(out, 0.2, 2)

    # 故障条纹：每隔一小段时间，随机几条横带左右错位
    tick = int(time.time() * 6)
    if _hash(tick) % 3 == 0:
        for k in range(3):
            hk = _hash(tick, k)
            y0 = hk % max(1, h - 8)
            bh = 3 + (hk >> 8) % 10
            shift = ((hk >> 16) % 31) - 15
            out[y0:y0 + bh] = np.roll(out[y0:y0 + bh], shift, axis=1)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 3. 漫画网点风
# ---------------------------------------------------------------------------
def f_comic(img, cell=7):
    h, w = img.shape[:2]
    smooth = cv2.bilateralFilter(img, 7, 60, 60)

    # 颜色量化 + 提高饱和度，得到平涂色块
    hsv = cv2.cvtColor(smooth, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.6, 0, 255)
    hsv[:, :, 2] = np.clip((hsv[:, :, 2] // 64) * 64 + 48, 0, 255)
    flat = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 半色调网点：每个格子里画一个圆点，越暗的地方点越大
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    gh, gw = (h + cell - 1) // cell, (w + cell - 1) // cell
    cell_dark = cv2.resize(1 - gray, (gw, gh), interpolation=cv2.INTER_AREA)
    radius = cv2.resize(cell_dark, (w, h), interpolation=cv2.INTER_NEAREST) * cell * 0.75
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx % cell - cell / 2, yy % cell - cell / 2)
    dots = d < radius

    out = flat.copy()
    out[dots] = (flat[dots] * 0.45).astype(np.uint8)                # 网点用同色加深

    # 粗黑描边
    edges = cv2.adaptiveThreshold(cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5), 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 6)
    out[edges == 0] = (20, 20, 20)
    return out


FANCY_FILTERS = {7: ("Hacker", f_hacker), 8: ("Cyberpunk", f_cyberpunk), 9: ("Comic", f_comic)}
