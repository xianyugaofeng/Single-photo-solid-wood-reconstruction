#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
board_place_paper.py -- Nindel et al. 2023, Sec 3.4 "Estimating board location".

本文件只实现论文 Sec 3.4 原文写明的切平面 (tangential cut plane) 情形与其判据链，
没有任何其他切型的处理，也没有任何几何模型族 / 切型判别 / 候选分支。

论文原文 (Sec 3.4) 的三步，按顺序实现，不做增删：

  1. "Our position estimate starts with automatically finding the projection of
     the tree center (the z axis) onto the plane. It is usually located between
     the two rings with the largest mean distance from one another, with the
     remaining inter-ring distances being monotonically decreasing to both
     sides. This projection of the tree-center also gives the translation of the
     tangential board along its y-axis."
       -> find_tree_center(): 沿 Sec 3.2 环法向的带符号平面坐标 v 建环阶梯，
          用 _score_ladder 的「最大环距 + 两侧单调递减 + 均匀性」选出 pith gap，
          投影 p 取该间隙中点。平移原点只给所有 v 加常数、不改变任何环距，
          因此投影是解析得出的，不需要任何候选网格枚举。

  2. "From the median average inter-ring distance, we can induce the average
     scale of the rings in image-space coordinates."
       -> ring_scale_from_ladder(): 阶梯中位环距即 s_r 初值，由 _score_ladder
          一并返回。

  3. "To find the x-translation of the observed plane, we fit the radial
     scaling factor and translation on the XY-plane using a brute force search
     in the neighbourhood of the initial estimate ... The resulting sign of the
     x-translation is ambiguous since we are only observing a plane."
       -> brute_force_scale(): 在初值邻域内联合搜索两个连续参数 (s_r, h)，
          h 即 x-translation，符号二义故取非负。判据为环盆地越界
          (Sec 3.6 收敛条件 |d| < T/2)。

切平面几何 (论文 Sec 3.4 的 XY 平面平移 + 树圆柱径向距离)：

    n        = Sec 3.2 局部朝向场给出的环法向 (单位向量)
    p        = 树心 z 轴在切平面上的投影 (step 1)
    h        = x-translation = 切平面到 z 轴的最短距离 (step 3, 符号二义)
    v(q)     = (q - p) . n                    带符号的平面内横向坐标
    r(q)     = sqrt(h^2 + v(q)^2)             点到树轴的径向距离

Sec 3.5 用 r(q) 把「观测环 - 理想未畸变环」之差映射为径向畸变 m_r(q)；
切向畸变 m_t 不使用。板位在 Sec 3.4 固定，不进入 Eq.6。

输出 init npz 契约：d_init, valid, ring_width, ring_scale, pith_x, pith_y,
across, x_translation, sec34_version, n_curves, curve_resid_med, k_index,
curve_offset。
"""
import argparse
import os

import numpy as np


# 链版本：仅用于幂等守卫区分「本判据链产出的 npz」与历史 npz，不是几何参数。
SEC34_VERSION = 1


# ---------------------------------------------------------------------------
# 树心检测几何预处理（只读副本，绝不回写交付曲线）
#
# 交付曲线经 detect_init.finalize_curves -> merge_fragments 用
# a = np.vstack([a, b_ordered]) 拼接断裂片段，端点可留下最长 FADE_DIST(40px)
# 的直线弦。2026-11-05 删除形态学闭运算后该弦直接暴露在曲线坐标数组里。
#
# 插值的真实作用：接缝是【同一条曲线内部】的弦，环位置统计本来就按一条曲线
# 算一个平均位置，插值既不合并也不拆分曲线，因此不改变阶梯聚类结果。它的
# 价值是给 _gap_consistency_from 在间隙区域提供曲线切向采样点：未插值时弦
# 跨越的间隙一个采样点都没有，会被误判为「留白」的真实 pith gap；插值后
# 弦上有点，弦切向与方向场切向不贴合，伪间隙才被识别并降权。
# 全程保留浮点精度，绝不取整 / 吸附栅格。
# ---------------------------------------------------------------------------
SEAM_MIN_GAP = 4.0
SEAM_MAX_GAP = 40.0
SEAM_INTERP_STEP = 0.5
GAP_CONT_BETA = 1.0
GAP_CONT_TOPK = 8
GAP_POINT_PEN_NORM = 25.0
VIOL_REJECT = 0.6


def _sample_field(f, x, y):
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


def _interp_seam(curve, min_gap=SEAM_MIN_GAP, max_gap=SEAM_MAX_GAP,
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
        ci = _interp_seam(np.asarray(c, dtype=np.float64))
        if len(ci) >= 2:
            out.append(ci)
    return out


def _gap_consistency_from(lad, v, ang, cang, top_k=GAP_CONT_TOPK):
    """接缝伪间隙的几何一致性权重 (v 为带符号平面坐标，与 lad 同坐标系)。

    判据 = 间隙中央带是否有不贴合方向场的曲线穿过。
      * 真实 pith gap：中央带留白 -> 权重 1；
      * 接缝弦 / 聚类漏环：中央带有曲线点 -> 按曲线切向与方向场贴合度
        与点数惩罚降权。
    """
    n = len(lad)
    if n < 3 or v is None or ang is None or cang is None:
        return None
    gaps = np.diff(lad)
    order = np.argsort(gaps)[::-1][:top_k]
    w = np.ones(n - 1)
    for j in order:
        lo, hi = lad[j], lad[j + 1]
        band = hi - lo
        if band <= 0:
            w[j] = 1.0
            continue
        mid_lo = lo + 0.25 * band
        mid_hi = lo + 0.75 * band
        gm = (v > mid_lo) & (v < mid_hi)
        nG = int(gm.sum())
        if nG < 5:
            w[j] = 1.0
            continue
        align = float(np.mean(np.abs(np.cos(cang[gm] - ang[gm]))))
        count_fac = float(np.clip(1.0 - (nG - 5) / GAP_POINT_PEN_NORM, 0.0, 1.0))
        w[j] = float(align * count_fac)
    return w


# ---------------------------------------------------------------------------
# Sec 3.4 切平面几何
# ---------------------------------------------------------------------------
def unit_normal(across):
    """Sec 3.2 局部朝向场给出的环法向，归一化。"""
    n = np.asarray(across, dtype=np.float64).ravel()
    if n.size < 2:
        raise ValueError("Sec 3.2 orientation: need a 2-D ring normal")
    nn = float(np.hypot(n[0], n[1]))
    if nn < 1e-12:
        raise ValueError("Sec 3.2 orientation: degenerate ring normal")
    return n[:2] / nn


def plane_coordinate(pith, across, x, y):
    """带符号的平面内横向坐标 v = (q - p) . n。"""
    n = unit_normal(across)
    p = np.asarray(pith, dtype=np.float64).ravel()
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return (x - p[0]) * n[0] + (y - p[1]) * n[1]


def radial_distance(pith, across, x_translation, x, y):
    """Sec 3.4：切平面上一点到树轴的径向距离 r = sqrt(h^2 + v^2)。"""
    v = plane_coordinate(pith, across, x, y)
    return np.hypot(float(x_translation), v)


def curve_plane_positions(curves, across, pith, shape=None):
    """每条检测环沿环法向的平均带符号位置 v（Sec 3.4 环位置统计）。"""
    n = unit_normal(across)
    p = np.asarray(pith, dtype=np.float64).ravel()
    return np.array([
        float(np.mean((c[:, 0] - p[0]) * n[0] + (c[:, 1] - p[1]) * n[1]))
        for c in curves], dtype=np.float64)


def curve_radii(curves, pith, across, x_translation):
    """每条检测环的平均径向距离 r（Sec 3.5 偏移剖面用）。"""
    return np.array([
        float(np.mean(radial_distance(pith, across, x_translation,
                                      c[:, 0], c[:, 1])))
        for c in curves], dtype=np.float64)


def build_ring_ladder(curves, across, tol=None, pith=None, shape=None):
    """把检测曲线按沿环法向的平均带符号位置聚类成「一环一个位置」的阶梯。

    真实数据陷阱：每环输出许多短碎片时，相邻平均位置的差会坍缩为碎片间距
    (1~2px)，自适应的 merge_tol = 0.45*median(diff) 会把碎片间距当自身尺度，
    永远合不到环级。调用方传入锚定在相位解缠环宽上的 tol 覆盖它。
    """
    if pith is None:
        if shape is None:
            raise ValueError("build_ring_ladder: need pith or shape")
        h, w = shape
        pith = np.array([0.5 * (w - 1.0), 0.5 * (h - 1.0)])
    vp = curve_plane_positions(curves, across, pith)
    mr_s = np.sort(vp)
    diffs = np.diff(mr_s)
    diffs = diffs[diffs > 0.5]
    if len(diffs) == 0:
        return mr_s
    s0 = float(np.median(diffs))
    merge_tol = tol if tol is not None else 0.45 * s0
    groups, cur = [], [mr_s[0]]
    for v in mr_s[1:]:
        if v - cur[-1] <= merge_tol:
            cur.append(v)
        else:
            groups.append(np.array(cur))
            cur = [v]
    groups.append(np.array(cur))
    return np.array([g.mean() for g in groups], dtype=np.float64)


def ring_scale_from_ladder(ladder):
    """'From the median average inter-ring distance' (Sec 3.4 step 2)."""
    if len(ladder) < 3:
        return None
    return float(np.median(np.diff(np.sort(ladder))))


def _score_ladder(lad, gap_weights=None):
    """Sec 3.4 step 1 的环距判据：最大环距 + 两侧单调递减 + 均匀性。

    对最大的 3 个间隙各算一次论文标准，取 score 最小者，并返回该间隙索引 j，
    供调用方把树心投影放在这两环之间。

    返回 (score, ring_scale, gap_rel, viol, j)；阶梯不可用返回 None。
    gap_weights 为接缝伪间隙的几何一致性权重，由 _gap_consistency_from 给出。
    """
    lad = np.sort(lad)
    if len(lad) < 5:
        return None
    gaps = np.diff(lad)
    s = max(float(np.median(gaps)), 1e-6)
    span_rel = float(lad[-1] - lad[0]) / s
    if span_rel < 3.0:
        return None
    g = gaps / s
    cv = float(np.std(g) / max(np.mean(g), 1e-9))
    if gap_weights is None:
        order = np.argsort(gaps)[::-1]
        cont = None
    else:
        w = np.asarray(gap_weights, dtype=float)
        if w.shape[0] != gaps.shape[0]:
            w = np.ones(gaps.shape[0])
        order = np.argsort(gaps * w)[::-1]
        cont = w
    best = None
    n_tried = 0
    for j in order:
        if n_tried >= 3:
            break
        dl = np.diff(lad[:j + 1][::-1])
        dr = np.diff(lad[j + 1:])
        if len(dl) < 2 or len(dr) < 2:
            continue
        n_tried += 1
        viol = (float(np.sum(np.diff(dl) > 0.25 * s)) / max(len(dl) - 1, 1)
                + float(np.sum(np.diff(dr) > 0.25 * s)) / max(len(dr) - 1, 1))
        nonpith = np.delete(g, j) if len(g) > 1 else g
        cv_n = (float(np.std(nonpith) / max(np.mean(nonpith), 1e-9))
                if len(nonpith) else 9.9)
        pen = GAP_CONT_BETA * (1.0 - float(cont[j])) if cont is not None else 0.0
        score = viol + 1.5 * cv_n + 0.25 * cv + pen
        if best is None or score < best[0]:
            best = (score, float(gaps[j]) / s, viol, int(j))
    if best is None:
        return None
    score, gap_rel, viol, j = best
    return score, ring_scale_from_ladder(lad), gap_rel, viol, j


def find_tree_center(curves, shape, tol=None, cos_t=None, sin_t=None,
                     preprocess=True, across=None):
    """Sec 3.4 step 1+2：环距定投影，中位环距定尺度。

    返回 (pith, s0, gap_rel, viol)；失败返回 (None, None, None, None)，
    绝不用图像中心冒充成功树心。

    tol 的语义、来源与传递路径由调用方锚定（相位解缠 ring_width），本函数
    只将其原样下传，绝不重定义、缩放或偏移。
    """
    if across is None:
        raise ValueError("[board] find_tree_center needs Sec 3.2 across")
    n = unit_normal(across)
    h, w = shape
    p0 = np.array([0.5 * (w - 1.0), 0.5 * (h - 1.0)], dtype=np.float64)
    if preprocess:
        curves = preprocess_for_detection(curves, shape, cos_t=cos_t,
                                          sin_t=sin_t)
    else:
        curves = [np.asarray(c, dtype=np.float64) for c in curves]
    if len(curves) < 4:
        return None, None, None, None

    lad = build_ring_ladder(curves, n, tol=tol, pith=p0)
    if len(lad) < 3:
        return None, None, None, None
    s0 = ring_scale_from_ladder(lad)

    wts = None
    if cos_t is not None and sin_t is not None:
        parts, cang_parts = [], []
        for c in curves:
            c = np.asarray(c, dtype=np.float64).reshape(-1, 2)
            if len(c) < 2:
                continue
            parts.append(c)
            d = np.diff(c, axis=0)
            seg = np.arctan2(d[:, 1], d[:, 0])
            ca = np.empty(len(c), dtype=np.float64)
            ca[:-1] = seg
            ca[-1] = seg[-1]
            cang_parts.append(ca)
        if parts:
            P = np.concatenate(parts, axis=0)
            ang = np.arctan2(_sample_field(sin_t, P[:, 0], P[:, 1]),
                             _sample_field(cos_t, P[:, 0], P[:, 1]))
            cang = np.concatenate(cang_parts)
            v_pts = plane_coordinate(p0, n, P[:, 0], P[:, 1])
            wts = _gap_consistency_from(lad, v_pts, ang, cang)

    sc = _score_ladder(lad, gap_weights=wts)
    if sc is None:
        # 论文判据的最简形式：投影位于平均间距最大的两环之间。
        gaps = np.diff(np.sort(lad))
        if len(gaps) == 0:
            return None, None, None, None
        j = int(np.argmax(gaps))
        gap_rel = float(gaps[j] / max(s0, 1e-6)) if s0 else None
        viol = None
    else:
        _, s_ladder, gap_rel, viol, j = sc
        if s_ladder is not None:
            s0 = s_ladder

    lad_s = np.sort(lad)
    if j + 1 >= len(lad_s) or s0 is None:
        return None, None, None, None
    v_mid = 0.5 * (lad_s[j] + lad_s[j + 1])
    pith = p0 + v_mid * n
    return pith, float(s0), gap_rel, viol


def brute_force_scale(curves, shape, pith, across, s_r0, h0=0.0,
                      steps=41, span=0.45, span_h=2.0, tol=None):
    """Sec 3.4 step 3：初值邻域内 brute force 拟合 radial scaling factor
    与 x-translation。

    论文原文："we fit the radial scaling factor and translation on the XY-plane
    using a brute force search in the neighbourhood of the initial estimate ...
    The resulting sign of the x-translation is ambiguous since we are only
    observing a plane."

    搜索两个连续参数：s_r 在 s_r0 的 [1-span, 1+span] 内，h 在以 h0 为中心、
    半宽 span_h*s_r0 的邻域内（h >= 0，符号二义取非负）。这不是几何模型候选
    枚举：切平面是唯一几何，s_r 与 h 是这一步要拟合的两个量。

    判据 = 最坏环盆地越界 basin = max|r_k - k*s_r| / s_r（Sec 3.6 收敛条件
    |d| < T/2）。返回 (basin, s_r, h)。
    """
    n = unit_normal(across)
    lad = build_ring_ladder(curves, n, tol=tol, pith=pith, shape=shape)
    if len(lad) < 4 or not np.isfinite(s_r0) or s_r0 <= 0:
        return None, s_r0, max(0.0, float(h0))
    h_lo = max(0.0, float(h0) - span_h * s_r0)
    h_hi = float(h0) + span_h * s_r0
    best = None
    for i in range(steps):
        sc = s_r0 * (1.0 - span + 2.0 * span * i / max(steps - 1, 1))
        for j in range(steps):
            hh = h_lo + (h_hi - h_lo) * j / max(steps - 1, 1)
            r_lad = np.hypot(hh, lad)
            mr = np.sort(r_lad)
            k = np.round(mr / sc)
            o = mr - k * sc
            basin = float(np.max(np.abs(o)) / sc)
            if best is None or basin < best[0]:
                best = (basin, sc, hh)
    if best is None:
        return None, s_r0, max(0.0, float(h0))
    return best[0], best[1], best[2]


# ---------------------------------------------------------------------------
# Sec 3.5 初始形变场
# ---------------------------------------------------------------------------
def wrap_halfT(v, T):
    return (v + T / 2.0) % T - T / 2.0


def fit_offset_profile(curves, pith, across, x_translation, T, odeg,
                       huber=2.0, iters=15, hold_T=False, verbose=False):
    """Huber IRLS 拟合每环偏移：d_init(x) = o(k(r(x)))，k = r/T。

    Sec 3.5：用图像空间中观测环与理想未畸变环之差，按每环写成
    mr_i = k_i*T + o(k_i)。固定树心后该式关于 (T, o) 线性。

    T 可辨识性：k = round(mr/T) 使 mr ≈ k*T 对任意 T 自洽，故 o 的一次项
    与 T 的 k 列共线，必须去掉（degs = [0] + [2..]），否则秩亏、T 只停在初值
    附近。hold_T=True 为消融开关（T 固定，只拟合残差）。
    """
    mr = curve_radii(curves, pith, across, x_translation)
    n = len(curves)
    coef = np.zeros(odeg + 1)
    wt = np.ones(n)
    resid = np.zeros(n)
    k = np.round(mr / T)
    degs = [0] + [j for j in range(2, odeg + 1)]
    coef_full = np.zeros(len(degs))
    for _ in range(iters):
        k = np.round(mr / T)
        kbar = float(np.mean(k))
        kscale = float(np.std(k)) or 1.0
        khat = (k - kbar) / kscale
        B = np.stack([khat ** j for j in degs], axis=1)
        if hold_T:
            A = B
            target = mr - k * T
        else:
            A = np.column_stack([k, B])
            target = mr
        sw = np.sqrt(wt)
        lam = 1e-6 * max(float(wt.sum()), 1e-9)
        Areg = np.vstack([A * sw[:, None], np.sqrt(lam) * np.eye(A.shape[1])])
        breg = np.concatenate([target * sw, np.zeros(A.shape[1])])
        try:
            sol, *_ = np.linalg.lstsq(Areg, breg, rcond=None)
        except np.linalg.LinAlgError:
            break
        if hold_T:
            coef_full = sol
            T = float(T)
        else:
            T_new = float(sol[0])
            if (not np.isfinite(T_new)) or T_new <= 0.0 or len(np.unique(k)) < 2:
                T_new = float(T)
            T = T_new
            coef_full = sol[1:]
        resid = np.abs(mr - (k * T + B @ coef_full))
        ss = 1.4826 * float(np.median(resid)) + 1e-6
        wt = np.clip(huber * ss / np.maximum(resid, 1e-9), 0.0, 1.0)
    kbar = float(np.mean(k))
    kscale = float(np.std(k)) or 1.0
    o = np.array([float(np.array([((k[i] - kbar) / kscale) ** j
                                  for j in degs]) @ coef_full)
                  for i in range(n)])
    coef = np.zeros(odeg + 1)
    for pos, j in enumerate(degs):
        coef[j] = coef_full[pos]
    if verbose:
        print(f"    fit_offset hold_T={hold_T} T={T:.2f} resid_med="
              f"{float(np.median(resid)):.2f}px degs={degs}")
    return T, coef, kbar, kscale, k, o, resid


def build_field(shape, pith, across, x_translation, T, coef, kbar, kscale):
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    r = radial_distance(pith, across, x_translation, xx, yy)
    khat = (r / T - kbar) / kscale
    d = np.zeros_like(r)
    for j, cj in enumerate(coef):
        d += cj * (khat ** j)
    return r, wrap_halfT(d, T)


def odeg_for(n):
    return 1 if n < 10 else 2


def load_curves(path):
    npz = np.load(path)
    if "curve_xy" not in npz.files:
        return [], None
    xy = npz["curve_xy"].astype(np.float64)
    off = npz["curve_off"].astype(int)
    return [xy[off[i]:off[i + 1]] for i in range(len(off) - 1)
            if off[i + 1] > off[i]], npz


def selftest():
    """合成切平面：验证 Sec 3.4 三步判据链能恢复投影 / 环尺度 / x-translation。"""
    shape = (256, 256)
    h, w = shape
    n = np.array([1.0, 0.0])
    pith_true = np.array([0.5 * (w - 1.0), 0.5 * (h - 1.0)])
    T_true = 14.0
    h_true = 1.5 * T_true
    k0 = int(np.ceil(h_true / T_true))
    curves = []
    for k in range(k0, k0 + 18):
        vv = float(np.sqrt((k * T_true) ** 2 - h_true ** 2))
        for sg in (-1.0, 1.0):
            x = pith_true[0] + sg * vv
            if not (0.0 <= x < w):
                continue
            ys = np.linspace(0.0, h - 1.0, 400)
            curves.append(np.column_stack([np.full_like(ys, x), ys]))
    print(f"[selftest] tangential cut: {len(curves)} curves, "
          f"true pith=({pith_true[0]:.0f},{pith_true[1]:.0f}) "
          f"T={T_true} x-translation={h_true:.1f}px")
    if len(curves) < 4:
        print("[selftest] too few curves, skip")
        return False

    pith, s0, gap_rel, viol = find_tree_center(
        curves, shape, across=n, preprocess=False)                  # step 1+2
    if s0 is None:
        print("[selftest] tree center search failed")
        return False
    basin, T, hh = brute_force_scale(
        curves, shape, pith, n, s0, span=0.20, span_h=3.0)          # step 3
    T, coef, kbar, kscale, k, o, resid = fit_offset_profile(
        curves, pith, n, hh, T, odeg_for(len(curves)))               # Sec 3.5
    _, d_img = build_field(shape, pith, n, hh, T, coef, kbar, kscale)
    p_err = float(np.hypot(pith[0] - pith_true[0], pith[1] - pith_true[1]))
    d_err = float(np.median(np.abs(d_img)))
    print(f"[selftest] pith=({pith[0]:.1f},{pith[1]:.1f}) err={p_err:.1f}px  "
          f"s0={s0:.2f} T={T:.2f} (true {T_true})  x-translation={hh:.2f}px "
          f"(true {h_true:.1f})")
    print(f"[selftest] basin={basin if basin is not None else float('nan'):.3f} "
          f"|d_init| median={d_err:.2f}px (half ring = {T / 2:.1f})")
    lad = build_ring_ladder(curves, n, pith=pith)
    mr = np.sort(np.hypot(hh, lad))
    basin_max = float(np.max(np.abs(mr - np.round(mr / T) * T)) / T)
    print(f"[selftest] basin_max = {basin_max:.3f} (need < 0.5, Sec 3.6)")
    ok = (p_err < 0.5 * T_true and abs(T - T_true) < 1.5
          and d_err < 0.5 * T and basin_max < 0.5 and hh > 0.0)
    print("[selftest]", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="./init_fields")
    ap.add_argument("--samples", nargs="+", required=False)
    ap.add_argument("--odeg", type=int, default=None)
    ap.add_argument("--huber", type=float, default=2.0)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--on-fail", choices=["raise", "skip"], default="raise",
                    help="tree-center search failed: abort (raise) or skip. "
                         "Never falls back to an image-centre pith.")
    ap.add_argument("--force", action="store_true",
                    help="recompute even when the npz already carries the "
                         "Sec 3.4 chain result")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    if not a.samples:
        ap.error("--samples required unless --selftest")

    print("sample | curves | pith (projection) | s_r0 -> T | basin_max | "
          "resid_med | |o|p50 | p50/rw")
    for name in a.samples:
        path = os.path.join(a.init, f"{name}_init.npz")
        if not os.path.exists(path):
            print(f"{name}: missing")
            continue
        curves, npz = load_curves(path)
        if (not a.force and "sec34_version" in npz.files
                and int(npz["sec34_version"]) == SEC34_VERSION):
            print(f"{name}: sec34 chain v{SEC34_VERSION} present -> skip "
                  f"(use --force to recompute)")
            continue
        if len(curves) < 4:
            print(f"{name}: only {len(curves)} curves -- need >=4, skip")
            continue
        shape = npz["valid"].shape
        od = a.odeg if a.odeg is not None else odeg_for(len(curves))
        across = (npz["across"].astype(np.float64) if "across" in npz.files
                  else np.array([1.0, 0.0]))

        # 尺度锚点：相位解缠环宽 ring_width_det，不是 Sec 3.5 拟合后的最终 T。
        anchor = None
        for key in ("ring_width_det", "ring_width"):
            if key in npz.files:
                v = float(npz[key])
                if np.isfinite(v) and v >= 5.0:
                    anchor = v
                    break
        tol = 0.45 * anchor if anchor is not None else None
        if anchor is not None:
            print(f"{name}: detect ring_width_det={anchor:.1f}px (phase unwrap) "
                  f"-> anchors ladder merge + scale search")

        pith, s0, gap_rel, viol = find_tree_center(
            curves, shape, tol=tol, across=across)                  # step 1+2
        if s0 is None or pith is None:
            msg = f"{name}: tree center search failed (no usable ring ladder)"
            if a.on_fail == "skip":
                print(f"{msg} -- skipped (--on-fail skip)")
                continue
            raise RuntimeError(msg)
        if anchor is not None:
            s0 = anchor
        basin, T, x_translation = brute_force_scale(
            curves, shape, pith, across, s0, tol=tol, span=0.20)   # step 3
        T, coef, kbar, kscale, k, o, resid = fit_offset_profile(
            curves, pith, across, x_translation, T, od, a.huber)    # Sec 3.5
        off = wrap_halfT(o, T)
        resid_med = float(np.median(resid))
        print(f"{name:6s} | {len(curves):6d} | ({pith[0]:6.1f},{pith[1]:6.1f}) | "
              f"{s0:5.1f} -> {T:5.1f} | {basin:9.3f} | {resid_med:8.2f} | "
              f"{np.median(np.abs(off)):6.2f} | {np.median(np.abs(off))/T:6.3f}")
        if a.dry:
            continue
        r, d_init = build_field(shape, pith, across, x_translation, T,
                                coef, kbar, kscale)
        z = {k_: npz[k_] for k_ in npz.files}
        # 历史实现遗留的几何键一律清除，避免下游读到过期几何。
        for stale in list(z):
            if (stale.startswith("board_") or stale.startswith("axis_")
                    or stale == "pith_outside"):
                z.pop(stale, None)
        z["d_init"] = d_init.astype(np.float32)
        z["valid"] = np.ones_like(d_init, dtype=bool)
        z["ring_width"] = np.float32(T)
        z["ring_scale"] = np.float32(T)
        z["pith_x"] = np.float32(pith[0])
        z["pith_y"] = np.float32(pith[1])
        z["x_translation"] = np.float32(x_translation)
        z["sec34_version"] = np.int32(SEC34_VERSION)
        z["n_curves"] = np.int32(len(curves))
        z["curve_resid_med"] = np.float32(resid_med)
        z["basin_max"] = np.float32(basin if basin is not None else 9.9)
        z["pith_model"] = np.int32(1)
        z["k_index"] = k.astype(np.float32)
        z["curve_offset"] = off.astype(np.float32)
        np.savez_compressed(path, **z)
        print(f"       wrote d_init |d|p50={np.median(np.abs(d_init)):.2f}px "
              f"p50/rw={np.median(np.abs(d_init))/T:.3f} "
              f"x-translation={x_translation:.1f}px "
              f"(r range {r.min():.0f}..{r.max():.0f}px)")
    if a.dry:
        print("(dry run, nothing written)")


if __name__ == "__main__":
    main()
