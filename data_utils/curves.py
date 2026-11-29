"""曲线读取、接缝插值与 2D 场采样。

这些是 board_place_paper 的“只读几何预处理”：只给曲线补采样点、查方向场，
不改写交付曲线，也不做任何取整/栅格吸附。
"""
import numpy as np

from .npz_io import load_npz

SEAM_MIN_GAP = 4.0
SEAM_MAX_GAP = 40.0
SEAM_INTERP_STEP = 0.5


def sample_field_bilinear(f, x, y):
    """双线性采样 2D 场（仅查场，永不修改曲线坐标）。"""
    H, W = f.shape
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, W - 1.001)
    y = np.clip(np.asarray(y, dtype=np.float64), 0.0, H - 1.001)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = x - x0
    fy = y - y0
    x1 = x0 + 1
    y1 = y0 + 1
    return (f[y0, x0] * (1 - fx) * (1 - fy) + f[y0, x1] * fx * (1 - fy)
            + f[y1, x0] * (1 - fx) * fy + f[y1, x1] * fx * fy)


def interp_seam(curve, min_gap=SEAM_MIN_GAP, max_gap=SEAM_MAX_GAP,
                step=SEAM_INTERP_STEP):
    """只读副本上的接缝插值：沿长弦插入浮点中间点；返回新数组。"""
    c = np.asarray(curve, dtype=np.float64)
    if len(c) < 2:
        return c.copy()
    seg = np.hypot(np.diff(c[:, 0]), np.diff(c[:, 1]))
    big = np.flatnonzero(seg > min_gap)
    if big.size == 0:
        return c.copy()
    parts = []
    prev = 0
    for k in big:
        parts.append(c[prev:k + 1])
        g = float(seg[k])
        if g <= max_gap:
            n = int(np.ceil(g / step))
            if n >= 1:
                t = np.linspace(0.0, 1.0, n + 1)[1:-1]
                xs = c[k, 0] + t * (c[k + 1, 0] - c[k, 0])
                ys = c[k, 1] + t * (c[k + 1, 1] - c[k, 1])
                parts.append(np.column_stack([xs, ys]).astype(np.float64))
        prev = k + 1
    parts.append(c[prev:])
    return np.vstack([p for p in parts if len(p) > 0]).astype(np.float64)


def preprocess_for_detection(curves, shape, cos_t=None, sin_t=None):
    """只读副本几何预处理：仅接缝插值。不修改传入 curves。"""
    out = []
    for c in curves:
        ci = interp_seam(np.asarray(c, dtype=np.float64))
        if len(ci) >= 2:
            out.append(ci)
    return out


def load_curves(path):
    """从 init npz 读取曲线列表 (curve_xy/curve_off) 与原始 npz 对象。"""
    npz = load_npz(path)
    if "curve_xy" not in npz.files:
        return [], npz
    xy = npz["curve_xy"].astype(np.float64)
    off = npz["curve_off"].astype(int)
    return [xy[off[i]:off[i + 1]] for i in range(len(off) - 1)
            if off[i + 1] > off[i]], npz
