# 手指取景框（Hand Region Filter）

实时摄像头画面里，两只手的拇指和食指张开，四个指尖围成一个四边形，框内加滤镜，框外保持原样。

## 文件

```
Project/
├── hand_region_mp.py     # 主程序：MediaPipe 找指尖 + 跟踪 + 区域合成 + 反色滤镜
├── fancy_filters.py      # 风格滤镜：黑客风、赛博朋克风、漫画网点风
├── models/
│   └── hand_landmarker.task   # MediaPipe 手部模型（第一次运行自动下载）
├── videos/               # 可以放测试视频，在程序的设置区把 SOURCE 改成视频路径
└── output/               # 按 r 录制的视频（自动创建）
```

## 安装（只需一次）

在 PyCharm 的 Terminal 里（已激活 .venv）：

```
pip install -r requirements.txt
```

## 运行

直接运行 `hand_region_mp.py`，会打开摄像头。设置（摄像头 / 视频、平滑系数、羽化程度等）都在文件开头的「设置区」。

按键：
- `1`~`4` 切换滤镜：反色、黑客风、赛博朋克风、漫画网点风
- `d` 显示 / 隐藏手部关键点
- `r` 开始 / 停止录制，保存到 `output/`
- `q` 退出

## 每一帧的流程

1. MediaPipe Hand Landmarker：手掌检测网络找到手，关键点网络回归 21 个关键点，取 4 号点（拇指尖）和 8 号点（食指尖）
2. 跨帧跟踪：最近邻匹配 + 指数平滑，短暂丢失时沿用上一帧
3. 四个点按绕中心的角度排序，连成不交叉的四边形
4. 四边形掩模 → 高斯模糊羽化 → 框内滤镜、框外原图（alpha 混合）
