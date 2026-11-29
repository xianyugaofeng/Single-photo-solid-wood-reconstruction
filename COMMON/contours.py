"""OpenCV 轮廓后处理与绘制。

论文 Sec 3.3 的检测仍由 RingDetector 的行走法完成；本模块只负责把折线
在图像边界处切成开放段，以及可视化，不参与检测决策、不回写曲线坐标。
"""
import numpy as np
import cv2


def split_open_contours(binary, min_len=35):
    """把二值图轮廓按图像边界切成开放折线；闭合且完全在图内的轮廓保持闭合。"""
    mask = (np.asarray(binary) > 0).astype(np.uint8)
    H, W = mask.shape
    found = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    out = []
    for c in found:
        pts = c[:, 0, :].astype(np.float64)
        if len(pts) < 2:
            continue
        inside = ((pts[:, 0] >= 1) & (pts[:, 0] <= W - 2)
                  & (pts[:, 1] >= 1) & (pts[:, 1] <= H - 2))
        if inside.all():
            if len(pts) >= min_len:
                out.append(np.vstack([pts, pts[:1]]))
            continue
        # 旋转到第一个出界点，再按内外状态切段
        start = int(np.flatnonzero(~inside)[0])
        pts = np.roll(pts, -start, axis=0)
        inside = np.roll(inside, -start)
        cur = []
        for p, ok in zip(pts, inside):
            if ok:
                cur.append(p)
            elif cur:
                if len(cur) >= 2:
                    out.append(np.asarray(cur, dtype=np.float64))
                cur = []
        if len(cur) >= 2:
            out.append(np.asarray(cur, dtype=np.float64))
    return out


def draw_curves(img, curves, color=(0, 255, 0), thickness=1):
    """在 RGB [0,1] 图上画曲线，返回 uint8 RGB 图。"""
    a = np.asarray(img, dtype=np.float64)
    if a.max() <= 1.5:
        a = a * 255.0
    canvas = np.clip(a, 0, 255).astype(np.uint8)
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)
    for c in curves:
        pts = np.asarray(c, dtype=np.float32)
        if len(pts) >= 2:
            cv2.polylines(canvas, [np.round(pts).astype(np.int32)],
                          False, color, thickness, cv2.LINE_AA)
    return canvas
