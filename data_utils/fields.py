"""2D 场采样与可选路径守卫（oblique 与 volume 共用的低层原语）。

两个函数从原 volume_validate.py 原样移出，逐位数值不变：
oblique 的 cube_vol 采样和体积验证必须用同一个 bilinear，避免数值漂移。
"""
import os

import numpy as np

ALLOWED_ROOT = os.environ.get("DENDRO_ALLOWED_ROOT", "").strip() or None


def assert_allowed_paths(items):
    """可选路径守卫：仅当 DENDRO_ALLOWED_ROOT 设置时限制在该根目录内。"""
    if not ALLOWED_ROOT:
        return
    root = os.path.abspath(os.path.expanduser(ALLOWED_ROOT))
    for label, p in items:
        if not p:
            continue
        raw = os.path.abspath(os.path.expanduser(str(p)))
        if raw != root and not raw.startswith(root + os.sep):
            raise RuntimeError(
                f"[path policy] {label}={raw} 超出允许根目录 {root}"
                f"（由环境变量 DENDRO_ALLOWED_ROOT 指定）")


def bilinear(img, xs, ys):
    """Bilinear sample img(H,W) at float (xs, ys). Pure numpy (no matmul)."""
    H, W = img.shape
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx = xs - x0
    fy = ys - y0
    x0c = np.clip(x0, 0, W - 1)
    x1c = np.clip(x0 + 1, 0, W - 1)
    y0c = np.clip(y0, 0, H - 1)
    y1c = np.clip(y0 + 1, 0, H - 1)
    return (img[y0c, x0c] * (1 - fx) * (1 - fy)
            + img[y0c, x1c] * fx * (1 - fy)
            + img[y1c, x0c] * (1 - fx) * fy
            + img[y1c, x1c] * fx * fy)
