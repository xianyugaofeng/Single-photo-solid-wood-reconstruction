#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""eval_table1.py -- 按 Nindel 2023 (§4.3 / Table 1) 的口径评测年轮检测。

论文原文口径（paper.txt §4.3, Table 1 caption）
-------------------------------------------------
  "To detect rings in dendrochronolgy images, the images are first being scaled
   to uniform width, and then converted to HSV colorspace, from which only the
   V-channel is used. The detection procedure is executed as detailed above.
   The phase sign ambiguity is resolved by assuming an image orientation with
   the youngest rings at the bottom ... The recovered rings are then compared to
   ground-truth by measuring the closest distance between the ground-truth label
   (one x/y coordinate pair for each ring). If the distance is smaller than
   3 pixels ... the ring is counted as a match."
  Table 1 给出 sensitivity(sen) 与 precision(pre)。

本脚本严格实现上面第 4/5 步：
  * GT = 每条年轮一个 x/y 点（工作分辨率下）；
  * 该点到最近【检出年轮像素】的距离 < tol 即匹配；
  * sen = 匹配环数 / GT 环数；
  * pre = 匹配的"检出环"数 / 检出环总数（检出环 = 检出掩码的 8 连通分量）。

关于 GT 的说明
--------------
Mokume 数据集的 *_ann.png 不是"单点"，而是【像素级整数年份标签】
（每环一个唯一整数，背景 255）。比论文的单点 GT 信息量大得多，
所以除了论文的"每环 1 点"口径，脚本额外给出两个更严的变体：
  sens@1pt    严格照论文（每环取弧长中位点，mediate 性质，可复现）
  sens@8pts   每环沿弧长均布 8 点（既测"是否检出该环"也测"是否贴合整条环"）
  sens@all    该环全部 GT 像素（最严格，"整条环都贴合"）
精度给两种：
  pre@comp    检出连通分量是否命中任一 GT 像素（论文"检出环"口径）
  pre@pix     检出像素中有多少落在 GT 线的 tol 内（更细，反映毛刺）

关于分辨率与 3px
----------------
论文把图像缩放到"统一宽度"后检测，3px 是那个空间里的像素。
本脚本默认在【检测工作分辨率】(如 750) 上评测，因此 3px 与论文同量纲。
用 --space ann 可以改到标注原生 256 空间评测（那等于放宽到 3px@256，
约合工作分辨率下的 8.8px），仅供与旧指标对照。

用法
----
  python eval_table1.py --data-dir D:/data/texture/MokumeDataset/H18 \
      --init-dir D:/data/texture/_diag --faces D F [--tol 3] [--space work]
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detect_init as di


# --------------------------------------------------------------------------- GT
def load_gt(ann_path):
    """读整数年份标签标注 -> {label: Nx2 (x,y) in ann space}。"""
    a = np.array(Image.open(ann_path))
    if a.ndim == 3:
        a = a[..., 0]
    out = {}
    for lab in np.unique(a):
        if lab == 255:
            continue
        ys, xs = np.nonzero(a == lab)
        if len(xs) < 5:
            continue
        out[int(lab)] = np.stack([xs, ys], axis=1).astype(np.float64)
    return out


def order_trace(pts):
    """把一条环的像素按沿弧方向排序（PCA 主轴投影；对弧/直线都适用）。

    注：不使用矩阵乘法/BLAS（本机 numpy 的 BLAS 会硬崩），全部用逐元素求和。
    """
    c = pts.mean(axis=0)
    qx, qy = pts[:, 0] - c[0], pts[:, 1] - c[1]
    n = max(len(pts) - 1, 1)
    a = float((qx * qx).sum()) / n
    b = float((qx * qy).sum()) / n
    d = float((qy * qy).sum()) / n
    tr, det = a + d, a * d - b * b
    disc = max(tr * tr / 4.0 - det, 0.0) ** 0.5
    l1 = tr / 2.0 + disc            # 最大特征值
    if abs(b) > 1e-12:
        vx, vy = b, l1 - a
    else:
        vx, vy = (1.0, 0.0) if a >= d else (0.0, 1.0)
    nn = (vx * vx + vy * vy) ** 0.5 + 1e-12
    vx, vy = vx / nn, vy / nn
    proj = qx * vx + qy * vy
    return pts[np.argsort(proj)]


def sample_points(pts, n):
    """沿弧长均布取 n 个点（pts 已排序）。"""
    if len(pts) <= n:
        return pts
    idx = np.linspace(0, len(pts) - 1, n).round().astype(int)
    return pts[idx]


def scale_gt(gt, ann_shape, work_shape):
    """标注空间 (x,y) -> 工作分辨率 (x,y)。"""
    ah, aw = ann_shape
    wh, ww = work_shape
    sx, sy = ww / float(aw), wh / float(ah)
    return {k: np.stack([(v[:, 0] + 0.5) * sx - 0.5,
                         (v[:, 1] + 0.5) * sy - 0.5], axis=1) for k, v in gt.items()}


# ------------------------------------------------------------------- detection
def detect_for_face(npz_path, level=None, sigma=None, conf=None):
    """跑与 detect_init 交付链完全一致的检测（deliver_rings_rescue 唯一事实来源），
    返回 (curves, mask, H, W)。curve_xy 与 mask 逐位一致（曲线从闭后掩码重提取）。"""
    d = np.load(npz_path)
    phi = d["J_phi"].astype(np.float64)
    if "phase_def" not in d.files:                    # 旧 npz：相位定义不同
        print(f"[WARN] {os.path.basename(npz_path)} 缺少 phase_def 标记："
              f"该 npz 早于 2026-11-03 的相位定义修正（J_phi 带 PHASE_OFFSET），"
              f"其环边界层级与当前 target=+π/2 相差 π/2 —— 请重跑 detect_init")
    mag = d["J_mag"].astype(np.float64)
    valid = d.get("valid", None)
    H, W = phi.shape
    if valid is None:
        valid = np.ones((H, W), dtype=bool)
    valid = valid.astype(bool)
    cos_f, sin_f = di.resolve_sign(*di.st_orientation(phi))
    _px = d.get("pith_x", None)
    _py = d.get("pith_y", None)
    pith_hint = (float(_px), float(_py)) if (_px is not None and _py is not None) else None
    rings, mask, method = di.deliver_rings_rescue(
        phi, mag, di.TRACE_TARGET, valid=valid, cos_t=cos_f, sin_t=sin_f,
        method="auto", sigma=sigma, level=level, conf_pctl=conf,
        pith_hint=pith_hint)
    return rings, mask, H, W, method


# ------------------------------------------------------------------ evaluation
def sample_dist(dt, pts):
    """dt: 距离变换（到检出掩码的距离）；pts: Nx2 工作空间坐标 -> 采样距离。"""
    h, w = dt.shape
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return dt[yi, xi]


def evaluate_mask(det, ann_path, tol=3.0, space="work"):
    """按论文 Table 1 口径，对一个【已有】检出掩码打分。

    det: 工作分辨率的 bool 掩码（检出年轮像素）。
    返回 dict: n_gt, n_comp, sens1, sens8, sensall, sens_pix, prec_comp, prec_pix, per_ring, shape
    """
    det = np.asarray(det, dtype=bool)
    H, W = det.shape
    gt_ann = load_gt(ann_path)
    ann_shape = np.array(Image.open(ann_path)).shape[:2]

    if space == "ann":
        # 把检出掩码块或降采样到标注空间（最大池化保留细线），再在标注空间比
        Hd, Wd = ann_shape
        ys = np.floor(np.linspace(0, H, Hd + 1)).astype(int)
        xs = np.floor(np.linspace(0, W, Wd + 1)).astype(int)
        det_s = np.zeros((Hd, Wd), dtype=bool)
        for i in range(Hd):
            for j in range(Wd):
                blk = det[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
                if blk.size and blk.any():
                    det_s[i, j] = True
        gt = gt_ann
        dt_det = ndi.distance_transform_edt(~det_s)
        gt_mask = np.zeros((Hd, Wd), dtype=bool)
        for v in gt.values():
            gt_mask[np.clip(v[:, 1].astype(int), 0, Hd - 1),
                    np.clip(v[:, 0].astype(int), 0, Wd - 1)] = True
        dshape = (Hd, Wd)
    else:
        det_s = det
        gt = scale_gt(gt_ann, ann_shape, (H, W))
        dt_det = ndi.distance_transform_edt(~det_s)
        gt_mask = np.zeros((H, W), dtype=bool)
        for v in gt.values():
            gt_mask[np.clip(np.round(v[:, 1]).astype(int), 0, H - 1),
                    np.clip(np.round(v[:, 0]).astype(int), 0, W - 1)] = True
        dshape = (H, W)

    # ---- sensitivity 三个口径 ----
    n_gt = len(gt)
    hit1 = hit8 = hitall = 0
    per_ring = []
    for lab, pts in gt.items():
        o = order_trace(pts)
        d1 = float(sample_dist(dt_det, o[len(o) // 2:len(o) // 2 + 1]).min())
        d8 = float(sample_dist(dt_det, sample_points(o, 8)).min())
        dall = float(sample_dist(dt_det, o).min())
        f1, f8, fa = d1 < tol, d8 < tol, dall < tol
        hit1 += int(f1)
        hit8 += int(f8)
        hitall += int(fa)
        per_ring.append((lab, d1, d8, dall, f1, f8, fa))

    # ---- precision ----
    lab_det, n_comp = ndi.label(det_s, structure=np.ones((3, 3)))
    dt_gt = ndi.distance_transform_edt(~gt_mask)
    tp_comp = 0
    for i in range(1, n_comp + 1):
        ys_i, xs_i = np.nonzero(lab_det == i)
        if ys_i.size and float(dt_gt[ys_i, xs_i].min()) < tol:
            tp_comp += 1
    prec_comp = tp_comp / max(n_comp, 1)
    prec_pix = float(np.mean(dt_gt[det_s] < tol)) if det_s.any() else 0.0
    sens_pix = float(np.mean(dt_det[gt_mask] < tol))

    return dict(n_gt=n_gt, n_comp=n_comp,
                sens1=hit1 / max(n_gt, 1), sens8=hit8 / max(n_gt, 1),
                sensall=hitall / max(n_gt, 1), sens_pix=sens_pix,
                prec_comp=prec_comp, prec_pix=prec_pix,
                per_ring=per_ring, shape=dshape)


def eval_face(npz_path, ann_path, tol=3.0, space="work", level=None,
              sigma=None, conf=None):
    rings, det, H, W, method = detect_for_face(npz_path, level, sigma, conf)
    r = evaluate_mask(det, ann_path, tol=tol, space=space)
    r.update(n_curves=len(rings), method=method, det_shape=(H, W))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="含 <face>_col.png / <face>_ann.png")
    ap.add_argument("--init-dir", required=True, help="含 <face>_init.npz")
    ap.add_argument("--faces", nargs="+", required=True)
    ap.add_argument("--init-prefix", default="",
                    help="npz 前缀，如 H18 -> H18D_init.npz（默认空前缀，即 D_init.npz）")
    ap.add_argument("--tol", type=float, default=3.0, help="论文口径 3px")
    ap.add_argument("--space", choices=["work", "ann"], default="work",
                    help="work=检测工作分辨率下评测(与论文同量纲, 默认)；ann=标注 256 空间")
    ap.add_argument("--ring-sigma", type=float, default=None)
    ap.add_argument("--ring-level", type=float, default=None)
    ap.add_argument("--ring-conf", type=float, default=None)
    ap.add_argument("--detail", action="store_true", help="打印每环距离")
    a = ap.parse_args()

    print(f"# Table 1 口径评测 (tol={a.tol}px, space={a.space})\n")
    hdr = ("| face | GT rings | 检出弧 | 检出连通块 | "
           "sen@1pt | sen@8pts | sen@all | sen@pix | pre@comp | pre@pix |")
    print(hdr)
    print("|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for f in a.faces:
        npz = os.path.join(a.init_dir, f"{a.init_prefix}{f}_init.npz")
        ann = os.path.join(a.data_dir, f"{f}_ann.png")
        if not (os.path.exists(npz) and os.path.exists(ann)):
            print(f"| {f} | — | — | — | — | — | — | — | — | — |  (缺文件) |")
            continue
        try:
            r = eval_face(npz, ann, tol=a.tol, space=a.space,
                          level=a.ring_level, sigma=a.ring_sigma, conf=a.ring_conf)
        except Exception as e:                        # 单个面失败不拖垮整张表
            import traceback
            traceback.print_exc()
            print(f"| {f} | ERR {type(e).__name__}: {e} |")
            continue
        print(f"| {f} | {r['n_gt']} | {r['n_curves']} | {r['n_comp']} | "
              f"**{r['sens1']:.2f}** | {r['sens8']:.2f} | {r['sensall']:.2f} | "
              f"{r['sens_pix']:.2f} | **{r['prec_comp']:.2f}** | {r['prec_pix']:.2f} |")
        rows.append((f, r))
        if a.detail:
            for lab, d1, d8, dall, f1, f8, fa in r["per_ring"]:
                print(f"    ring {lab:2d}: d(1pt)={d1:6.2f}  d(8pts)={d8:6.2f}  "
                      f"d(all)={dall:6.2f}  -> {f1}/{f8}/{fa}")
    if rows:
        print("\n## 汇总（每面等权）")
        for key, name in (("sens1", "sen@1pt(论文口径)"), ("sens8", "sen@8pts"),
                          ("sensall", "sen@all"), ("prec_comp", "pre@comp"),
                          ("prec_pix", "pre@pix")):
            v = np.array([r[key] for _, r in rows])
            print(f"  {name:18s}: mean={v.mean():.3f}")


if __name__ == "__main__":
    main()
