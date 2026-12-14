"""真实斜切面照片读取、固定对齐、差异统计与确定性产物落盘。

差异用纯 numpy 手算（避开本机 np.corrcoef 的 BLAS 崩溃）；npz 的 zip
时间戳固定，保证逐位可复现。
"""
import json
import math
import os
import zipfile

import numpy as np
from PIL import Image

from .config import (DATASET_HWD, PHOTO_ORIENT, STATUS_GEOM, STATUS_INVALID,
                     STATUS_MISSING_FIT, STATUS_OK, STATUS_RING)

# ------------------------------------------------------------------ real cut photo
def area_resize(img, out_h, out_w):
    """固定面积分箱平均（等价 INTER_AREA），纯 numpy，无 cv2 依赖。"""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 2:
        img = img[:, :, None]
    H, W, C = img.shape
    if out_h > H or out_w > W:
        raise ValueError("area_resize only supports downsampling")
    yb = np.floor(np.linspace(0, H, out_h + 1)).astype(np.int64)
    xb = np.floor(np.linspace(0, W, out_w + 1)).astype(np.int64)
    ii = np.pad(img.cumsum(axis=0).cumsum(axis=1),
                ((1, 0), (1, 0), (0, 0)), mode="constant")
    y0, y1 = yb[:-1], yb[1:]
    x0, x1 = xb[:-1], xb[1:]
    s = (ii[y1[:, None], x1[None, :]] - ii[y0[:, None], x1[None, :]]
         - ii[y1[:, None], x0[None, :]] + ii[y0[:, None], x0[None, :]])
    area = np.maximum((y1[:, None] - y0[:, None]) *
                      (x1[None, :] - x0[None, :]), 1)[:, :, None]
    return s / area


def load_real_cut(path, out_h=DATASET_HWD, out_w=DATASET_HWD):
    """真实 cut 照片 -> 与 LUT 同网格的 float[0,1]，应用固定翻转表。"""
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
    small = area_resize(rgb, out_h, out_w)             # (out_h,out_w,3) photo 朝向
    if PHOTO_ORIENT == "transpose":
        lut = small.transpose(1, 0, 2).copy()          # photo[row,col] -> lut[col,row]
    elif PHOTO_ORIENT == "identity":
        lut = small
    else:
        raise ValueError(PHOTO_ORIENT)
    return np.clip(lut, 0.0, 1.0), np.clip(small, 0.0, 1.0)


def to_photo_orient(a):
    """把 LUT 朝向的数组转回照片朝向，用于出图与差异计算。"""
    return a.transpose(1, 0, 2) if a.ndim == 3 else a.T


def diff_summary(virt_lut, real_lut, status):
    """纯 numpy 的对齐差异（手写 NCC，避开本机 np.corrcoef 原生崩溃）。"""
    ok = status == STATUS_OK
    v = virt_lut.astype(np.float64)
    r = real_lut.astype(np.float64)
    out = {"valid_pixels": int(ok.sum()),
           "valid_fraction": float(ok.mean())}
    if not ok.any():
        out.update({"mae": None, "mean_abs_diff_per_channel": None,
                    "ncc_zero_mean": None, "virt_mean_rgb": None,
                    "real_mean_rgb": None})
        return out
    d = np.abs(v[ok] - r[ok])
    out["mae"] = float(d.mean())
    out["mean_abs_diff_per_channel"] = [float(x) for x in d.mean(axis=0)]
    out["p99_abs_diff"] = float(np.percentile(d, 99))
    a = v[ok].ravel() - float(v[ok].mean())
    b = r[ok].ravel() - float(r[ok].mean())
    # 显式逐元素求和：本机 numpy 2.5.2 的一维 `a @ a` 会走 BLAS 并原生
    # 崩溃（EXIT=127 无 traceback），这里避免点积，行为完全等价。
    sa = float(np.sum(a * a))
    sb = float(np.sum(b * b))
    sab = float(np.sum(a * b))
    den = math.sqrt(sa * sb)
    out["ncc_zero_mean"] = (sab / den) if den > 0 else None
    out["virt_mean_rgb"] = [float(x) for x in v[ok].mean(axis=0)]
    out["real_mean_rgb"] = [float(x) for x in r[ok].mean(axis=0)]
    return out


# ------------------------------------------------------------------ outputs
def _savez_deterministic(path, **arrays):
    """固定 zip 时间戳，保证两次运行 npz 逐位一致。"""
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    with zipfile.ZipFile(tmp, "r") as zin, \
            zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in sorted(zin.infolist(), key=lambda it: it.filename):
            zi = zipfile.ZipInfo(item.filename, date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = item.external_attr
            zout.writestr(zi, zin.read(item.filename))
    os.remove(tmp)


def _to_u8(a):
    return np.clip(np.rint(np.asarray(a, dtype=np.float64) * 255.0),
                   0, 255).astype(np.uint8)


def save_png(path, a):
    Image.fromarray(_to_u8(a)).save(path)


def save_status_png(path, status):
    pal = np.zeros((*status.shape, 3), dtype=np.float64)
    pal[status == STATUS_OK] = (0.15, 0.55, 0.25)
    pal[status == STATUS_GEOM] = (0.95, 0.65, 0.10)
    pal[status == STATUS_RING] = (0.85, 0.25, 0.20)
    pal[status == STATUS_INVALID] = (0.45, 0.10, 0.55)
    pal[status == STATUS_MISSING_FIT] = (0.10, 0.10, 0.10)
    Image.fromarray(_to_u8(pal)).save(path)


def write_sample_outputs(out_dir, block, cut_type, virt, real_lut, real_photo,
                         sample_rep, diff, fit_name, spec):
    os.makedirs(out_dir, exist_ok=True)
    stem = f"{block}_{cut_type}"
    v_lut = virt["color"]
    v_photo = to_photo_orient(v_lut)
    s_photo = to_photo_orient(virt["status"])
    paths = {
        "virtual_png": os.path.join(out_dir, stem + "_virtual.png"),
        "status_png": os.path.join(out_dir, stem + "_status.png"),
        "npz": os.path.join(out_dir, stem + ".npz"),
        "json": os.path.join(out_dir, stem + ".json"),
    }
    save_png(paths["virtual_png"], v_photo)
    save_status_png(paths["status_png"], s_photo)
    if real_photo is not None:
        paths["real_png"] = os.path.join(out_dir, stem + "_real256.png")
        save_png(paths["real_png"], real_photo)
        paths["diff_png"] = os.path.join(out_dir, stem + "_diff.png")
        save_png(paths["diff_png"], np.abs(v_photo - real_photo))

    _savez_deterministic(
        paths["npz"],
        virtual_lut=v_lut.astype(np.float32),
        virtual_photo=v_photo.astype(np.float32),
        status=virt["status"].astype(np.uint8),
        sigma_t=virt["sigma"].astype(np.float32),
        latewood=virt["late"].astype(np.uint8),
        iz=virt["iz"].astype(np.int16), ix=virt["ix"].astype(np.int16),
        iy=virt["iy"].astype(np.int16),
        real_lut=(real_lut if real_lut is not None else
                  np.full_like(v_lut, np.nan, dtype=np.float32)).astype(np.float32),
        spec_json=np.str_(json.dumps(spec, sort_keys=True, ensure_ascii=False)),
    )
    rep = {"block": block, "cut_type": cut_type, "fit_name": fit_name,
           "plane_spec": spec, "sampling": sample_rep, "diff": diff,
           "outputs": {k: os.path.basename(v) for k, v in paths.items()}}
    with open(paths["json"], "w", encoding="utf-8") as fh:
        json.dump(rep, fh, sort_keys=True, indent=2, ensure_ascii=False)
    return paths, rep
