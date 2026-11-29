"""论文参数对象（替代散落常量与长参数列表）。"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ImageParams:
    width: int = 750
    height: int = 735
    border: int = 8


@dataclass(frozen=True)
class GaborParams:
    p: int = 80
    q: int = 80
    sigma_along: float = 12.0
    sigma_x_min: float = 3.0
    sigma_x_max: float = 15.0
    hp_sigma: float = 15.0
    max_freq: float = 0.30
    period_lo: float = 12.0
    period_hi: float = 120.0
    mag_pctl: float = 5.0
    phase_smooth_sigma: float = 2.0


@dataclass(frozen=True)
class WalkParams:
    target_phase: float = math.pi / 2.0
    step: float = 1.2
    max_steps: int = 3000
    seed_tol: float = 0.6
    max_corr: float = 0.5
    min_ring_len: float = 35.0
    merge_dist_base: float = 8.0
    fade_dist: float = 40.0
    bridge_cont_cos: float = 0.80
    corridor_band: float = 8.0
    corridor_full_dist: float = 20.0


@dataclass(frozen=True)
class BoardParams:
    tol_scale: float = 0.45
    min_ring_width: float = 5.0
    odeg: int = 6


@dataclass(frozen=True)
class PolishParams:
    iters: int = 500
    lr: float = 0.03
    mag_pctl: float = 50.0
    jsmooth: float = 1.5
    pair_border: int = 8


@dataclass(frozen=True)
class ColorParams:
    n_t: int = 48
    iters: int = 400
    lr: float = 0.05
    min_cnt: int = 8
    smooth_w: float = 0.02


def resolve_device(device="auto"):
    """把 'auto' 解析为当前环境可用的 torch 设备。

    未显式指定时，有 CUDA 用 cuda，否则退到 cpu（阶段 3 可在 CPU 上运行；
    阶段 1 的 curved-Gabor 累积本身是 GPU-only，会在那里给出明确错误）。
    """
    if device not in (None, "auto"):
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
