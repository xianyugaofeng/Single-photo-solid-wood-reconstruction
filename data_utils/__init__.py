"""data_utils -- 数据预处理与 IO 公共层。

参考 mokumeproject/COMMON 的组织方式：顶层保留算法脚本，公共的数据读取、
图像缩放、npz 契约、曲线预处理集中到本包。本包只做“数据 -> 内存”的准备，
不包含 Gabor、板位估计、相位抛光等算法。
"""
from .constants import BORDER, FACE_LETTERS, PAPER_H, PAPER_W
from .paths import (color_npz_path, init_npz_path, polished_npz_path,
                    project_root, resolve_face)
from .image_io import (load_color_reference, load_gray_01, rgb_luma,
                       save_colormap_png, save_recon_png)
from .npz_io import load_npz, save_npz
from .preprocess import normalize_to_01, pixel_anchors
from .curves import (interp_seam, load_curves, preprocess_for_detection,
                     sample_field_bilinear)

__all__ = [
    "BORDER", "FACE_LETTERS", "PAPER_H", "PAPER_W",
    "color_npz_path", "init_npz_path", "polished_npz_path",
    "project_root", "resolve_face",
    "load_color_reference", "load_gray_01", "rgb_luma",
    "save_colormap_png", "save_recon_png",
    "load_npz", "save_npz",
    "normalize_to_01", "pixel_anchors",
    "interp_seam", "load_curves", "preprocess_for_detection",
    "sample_field_bilinear",
]
