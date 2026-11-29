"""图像读取、彩色参考图、PNG 落盘。

与算法无关，供 detect_init / phase_c / volume_validate 共用。
"""
import os

import numpy as np
from PIL import Image

from .constants import PAPER_H, PAPER_W
from .paths import resolve_face
from .preprocess import normalize_to_01

# ITU-R 601-2 luma, identical to PIL's Image.convert("L").
LUMA_W = np.array([0.299, 0.587, 0.114], dtype=np.float64)


def load_gray_01(path, size=(PAPER_W, PAPER_H), resize=True,
                 divide_by_255=False):
    """读外观照片 -> 灰度 float64 [0,1]，按论文 750x735 LANCZOS 降采样。

    用途：替换 detect_init 内联的 Image.open/convert/resize/归一化。
    作用：size=None 或 resize=False 时保持原分辨率；默认按最大值自动判断
    是否 /255；divide_by_255=True 时强制 /255（阶段 C 的灰度兜底路径）。
    论文联系：Sec 4 的输入尺度；下游 phase_c 直接复用写进 npz 的 J。
    """
    pil = Image.open(path).convert("L")
    if resize and size is not None and pil.size != tuple(size):
        pil = pil.resize(tuple(size), Image.LANCZOS)
    arr = np.array(pil).astype(np.float64)
    return arr / 255.0 if divide_by_255 else normalize_to_01(arr)


def rgb_luma(a):
    """RGB 的 Rec.601 亮度投影 (..., 3) -> (...)。

    用途：把彩色颜色图/渲染转成与 detect_init 的 .convert("L") 同口径的灰度。
    作用：逐通道线性加权；线性运算与 LUT 的线性插值可交换。
    论文联系：Fig.9 用 HSL 亮度定位晚材过渡；这里用等价的 Rec.601 luma。
    实现说明：不用 np.tensordot，因为本机 numpy 2.5.2 在 BLAS 路径会原生崩溃。
    """
    a = np.asarray(a, dtype=np.float64)
    return (a[..., 0] * LUMA_W[0] + a[..., 1] * LUMA_W[1]
            + a[..., 2] * LUMA_W[2])


def load_color_reference(data_dir, name, z, shape, extra_dirs=()):
    """加载 Eq.6 的参考图 J，返回 RGB (H,W,3)、float [0,1]。

    用途：为 Stage 2 提供真正的彩色参考；npz 里的 'J' 只是灰度投影，不能用于
    颜色重建。
    作用：优先读 npz 的 J_rgb；否则在多目录布局中找彩色照片，按 detect_init
    相同的尺寸 LANCZOS 对齐；灰度照片、色度近零、找不到照片都直接报错，
    不静默回退到灰度。若 npz 有灰度 J，还会报告 luma 对齐残差。
    论文联系：Eq.6/7 的 J 与 I 都是彩色；静默回退会复现“输出恒灰”的旧 bug。
    """
    H, W = shape
    if "J_rgb" in z.files:
        a = np.asarray(z["J_rgb"], dtype=np.float64)
        if a.ndim == 3 and a.shape[:2] == (H, W) and a.shape[2] >= 3:
            if a.max() > 1.5:
                a = a / 255.0
            return np.clip(a[..., :3], 0.0, 1.0)
    dirs = [data_dir] + [d for d in extra_dirs if d]
    img_path = None
    for d in dirs:
        img_path = resolve_face(d, name)
        if img_path is not None:
            break
    if img_path is None:
        raise RuntimeError(
            f"[{name}] no COLOUR face photo under {dirs!r}. "
            f"Paper Eq.6/7 reconstructs the RGB color map c(q_r) from the "
            f"original photograph; the *_init.npz 'J' is only its grayscale "
            f"projection (detect_init.py .convert('L')) and cannot be used. "
            f"Point --data at a directory containing <NAME>.png, "
            f"<F>_col.png or <BLOCK>/<F>_col.png in RGB mode.")
    im = Image.open(img_path)
    if im.mode in ("L", "LA", "I", "I;16", "1"):
        raise RuntimeError(
            f"[{name}] {img_path} is {im.mode} (grayscale). Stage 2 needs the "
            f"original RGB photograph; the npz 'J' is the already-grayscaled "
            f"version of it. Using a gray source would keep the output gray.")
    rgb = im.convert("RGB")
    if rgb.size != (W, H):
        rgb = rgb.resize((W, H), Image.LANCZOS)
    a = np.asarray(rgb, dtype=np.float64) / 255.0
    chroma = float(np.mean(np.abs(a - a.mean(axis=2, keepdims=True))))
    if chroma < 1e-3:
        raise RuntimeError(
            f"[{name}] {img_path} has no colour variation (chroma={chroma:.2e}); "
            f"it is effectively grayscale. Refusing to produce a gray fit model.")
    if "J" in z.files:
        g = np.asarray(z["J"], dtype=np.float64)
        if g.max() > 1.5:
            g = g / 255.0
        if g.shape == (H, W):
            L = np.asarray(rgb.convert("L"), dtype=np.float64) / 255.0
            align = float(np.mean(np.abs(L - g)))
            print(f"[{name}] J_rgb from {os.path.basename(img_path)} "
                  f"(RGB chroma={chroma:.4f}, luma-vs-npz-J mean|diff|={align:.5f})")
            if align > 0.02:
                print(f"[{name}] WARNING: colour photo does not match the npz "
                      f"grayscale J (mean|diff|={align:.4f}). Check --data points "
                      f"at the SAME photo detect_init was run on.")
    return a


def save_recon_png(path, render, vmin=0.0, vmax=1.0):
    """把 Stage 2 的彩色重建图 I = R(T,sr,d,c) 写成 8-bit PNG（只用 PIL）。

    用途：保证 --no-fig 批量模式下重建图仍无条件产出。
    作用：输入可为 (H,W,3) RGB 或 (H,W) 灰度，自动裁剪到 [0,1] 并存盘。
    论文联系：对应 Fig.8 第 3 行“frontal view of fit model（仅漫反射）”。
    """
    a = np.asarray(render, dtype=np.float64)
    a = np.nan_to_num(a, nan=0.0, posinf=vmax, neginf=vmin)
    a = np.clip((a - vmin) / max(float(vmax) - float(vmin), 1e-12), 0.0, 1.0)
    u8 = (a * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(u8).save(path)
    return path


def save_colormap_png(path, c_lut_rgb, q_scale=6, ring_scale=6):
    """输出论文 Fig.8 第 5 行“fit color map”/ Fig.9 的彩色 colorbar。

    用途：把拟合出的逐环颜色图 c_k(q_r) 直接可视化。
    作用：每环一行，横轴为 q_r∈[0,1]；灰度输入如实画灰，不伪造彩色。
    论文联系：对应 Eq.7 的颜色图 c(q_r) 与 Fig.9 的 inverted lightness 表达。
    """
    a = np.clip(np.asarray(c_lut_rgb, dtype=np.float64), 0.0, 1.0)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    bar = np.repeat(a, q_scale, axis=1)
    bar = np.repeat(bar, max(1, ring_scale), axis=0)
    Image.fromarray((bar * 255.0 + 0.5).astype(np.uint8)).save(path)
    return path
