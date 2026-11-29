"""通用数值预处理（与具体算法无关）。"""
import numpy as np


def normalize_to_01(img):
    """把 0..255 的整型/浮点图像归一化到 0..1；已是 0..1 时原样返回。"""
    a = np.asarray(img)
    return a / 255.0 if a.max() > 1.5 else a


def pixel_anchors(h, w):
    """逐像素锚点坐标 (N,2)，列为 (x, y)，dtype=float64。

    论文 Sec 3.2 要求围绕每个像素构造弯曲区域（stride=1），
    detect_init 的 curved-Gabor 累加直接消费这组锚点。
    """
    gy, gx = np.mgrid[0:h, 0:w]
    return np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)
