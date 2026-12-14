"""斜切面装配的对齐自检：索引往返、轴序、depth-0 闭环。"""
import numpy as np

from data_utils.fields import bilinear

from .config import (COORD_HI, COORD_LO, CUBE_AXIS_ORDER, OBS_FACE_Z,
                     STATUS_OK)
from .volume import cube_to_texture, sample_texture

# ------------------------------------------------------------------ alignment checks
def index_roundtrip_check(N):
    rng = np.random.default_rng(20261109)
    c = rng.uniform(COORD_LO, COORD_HI - 1e-9, size=(4096, 3))
    idx = np.clip(np.floor((c + 0.5) * N), 0, N - 1).astype(np.int64)
    back = (idx + 0.5) / N - 0.5
    idx2 = np.clip(np.floor((back + 0.5) * N), 0, N - 1).astype(np.int64)
    err = int(np.count_nonzero(idx != idx2))
    max_dc = float(np.max(np.abs(back - c)))
    return {"pass": err == 0 and max_dc <= 1.0 / N + 1e-12,
            "mismatched_indices": err, "max_center_error": max_dc,
            "N": N, "samples": int(c.shape[0])}


def axis_order_check(cache, N):
    """确认 cube_vol[iz,ix,iy] 与解析式在同一体素中心给出相同颜色。"""
    if not cache:
        return {"pass": True, "note": "no fit loaded; skipped"}
    name, (V, cube, _) = next(iter(cache.items()))
    rng = np.random.default_rng(7)
    errs = []
    for _ in range(64):
        iz, ix, iy = rng.integers(0, N, size=3)
        cx = (ix + 0.5) / N - 0.5
        cy = (iy + 0.5) / N - 0.5
        cz = (iz + 0.5) / N - 0.5
        X, Y, Z = cube_to_texture(cx, cy, cz, V["img_hw"])
        r = sample_texture(V, np.array([[X]]), np.array([[Y]]),
                           np.array([[Z]]))
        errs.append(float(np.max(np.abs(
            r["color"][0, 0].astype(np.float64) -
            cube["color"][iz, ix, iy].astype(np.float64)))))
    m = float(np.max(errs))
    return {"pass": m < 1e-6, "max_abs_diff": m, "voxels_checked": len(errs),
            "fit": name, "axis_order": CUBE_AXIS_ORDER}


def depth0_closure_check(cache, face_a_lut):
    """A 面 z=+0.5 -> Z=0；分两级闭环，避免把重采样平滑误报成几何误差。

    (1) exact: 在拟合原始 (H,W) 网格上取 Z=0，解析采样应逐像素等于
        color_render_rgb（只受 float32 npz 舍入影响，量级 1e-7）。
    (2) lut_resample: 用作者 A 面 256x256 LUT 重采样回原图，锯齿状颜色
        经过双线性会平滑，量级 1e-3 属预期，只报告、不作通过门槛。
    """
    if not cache:
        return {"pass": True, "note": "no fit loaded; skipped"}
    name, (V, _, _) = next(iter(cache.items()))
    if V["color_render_rgb"] is None:
        return {"pass": True, "note": "color_render_rgb absent; skipped",
                "fit": name}
    H, W = V["img_hw"]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    r0 = sample_texture(V, xx, yy, np.zeros_like(xx))
    d0 = np.abs(r0["color"].astype(np.float64) - V["color_render_rgb"])
    ok0 = r0["status"] == STATUS_OK
    exact_mean = float(d0[ok0].mean()) if ok0.any() else None
    exact_max = float(d0[ok0].max()) if ok0.any() else None
    exact_p99 = float(np.percentile(d0[ok0], 99)) if ok0.any() else None
    # 极少数恰好落在环边界的像素：落盘 s_grid 为 float32，而解析式以
    # float64 重建 r_cyl，约 3e-5 px 的舍入可翻转 floor(R)，使颜色跳到
    # 相邻环。这是周期性边界效应，不是几何错误；故用「均值 + 超阈比例」
    # 判定，而不是单看 max。
    frac_gt = float(np.mean(d0[ok0] > 1e-4)) if ok0.any() else None

    x, y = face_a_lut[:, :, 0], face_a_lut[:, :, 1]
    X, Y, Z = cube_to_texture(x, y, np.full_like(x, OBS_FACE_Z), V["img_hw"])
    r = sample_texture(V, X, Y, Z)
    ref = np.stack([bilinear(V["color_render_rgb"][:, :, ch],
                                np.clip(X, 0, W - 1), np.clip(Y, 0, H - 1))
                    for ch in range(3)], axis=-1)
    ok = r["status"] == STATUS_OK
    d = np.abs(r["color"].astype(np.float64) - ref)
    lut_mean = float(d[ok].mean()) if ok.any() else None
    lut_p99 = float(np.percentile(d[ok], 99)) if ok.any() else None
    return {"pass": bool(ok0.any() and exact_mean is not None
                         and exact_mean < 1e-6 and frac_gt < 1e-4),
            "exact_on_fit_grid": {"mean_abs_diff": exact_mean,
                                  "p99_abs_diff": exact_p99,
                                  "max_abs_diff": exact_max,
                                  "frac_gt_1e_4": frac_gt,
                                  "pixels": int(ok0.sum()),
                                  "boundary_note": "s_grid stored as float32 "
                                  "while r_cyl is rebuilt in float64; ~3e-5 px "
                                  "can flip floor(R) exactly at a ring boundary"},
            "lut_resample": {"mean_abs_diff": lut_mean,
                             "p99_abs_diff": lut_p99,
                             "valid_pixels": int(ok.sum()),
                             "note": "bilinear resampling of the sawtooth-like "
                                     "per-ring colour map; ~1e-3 is expected"},
            "fit": name}
