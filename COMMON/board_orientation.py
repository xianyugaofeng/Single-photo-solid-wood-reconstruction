"""Sec 3.4/3.5：树心、环阶梯、平移与初始形变场 d_init。"""
import math
import numpy as np

from data_utils.curves import (preprocess_for_detection,
                               sample_field_bilinear as _sample_field)
from .params import BoardParams
from .ring_detection import legal_curves_for_board, unpack_curves

SEC34_VERSION = 1
GAP_CONT_BETA = 1.0
GAP_CONT_TOPK = 8
GAP_POINT_PEN_NORM = 25.0
VIOL_REJECT = 0.6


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


class BoardEstimator:
    """Sec 3.4/3.5：树心、环阶梯、平移与初始形变场。"""

    def __init__(self, params=None):
        self.params = params or BoardParams()

    def estimate(self, inst):
        p = self.params
        H, W = inst.shape
        curves = unpack_curves(inst.fields["curve_xy"], inst.fields["curve_off"])
        cos_t = np.asarray(inst.fields["cos_t"], dtype=np.float64)
        sin_t = np.asarray(inst.fields["sin_t"], dtype=np.float64)
        across = np.asarray(inst.fields["across"], dtype=np.float64)
        rw = float(inst.fields.get("ring_width", 0.0))
        T_det = rw if (np.isfinite(rw) and rw >= p.min_ring_width) else None
        tol = p.tol_scale * T_det if T_det is not None else None

        curves = legal_curves_for_board(curves, (W, H))
        pith, s0, _gap_rel, _viol = find_tree_center(
            curves, (H, W), tol=tol, cos_t=cos_t, sin_t=sin_t, across=across)
        if pith is None or s0 is None:
            raise RuntimeError("[board] tree-center search failed")

        scale_seed = T_det if T_det is not None else s0
        _basin, T, x_translation = brute_force_scale(
            curves, (H, W), pith, across, scale_seed, tol=tol, span=0.20)
        if x_translation is None:
            x_translation = 0.0
        T, coef, kbar, kscale, k, o, _resid = fit_offset_profile(
            curves, pith, across, x_translation, T, odeg_for(len(curves)))
        _r, d_init = build_field((H, W), pith, across, x_translation, T,
                                 coef, kbar, kscale)
        inst.fields.update(
            pith=np.asarray(pith, dtype=np.float32),
            pith_x=np.float32(pith[0]), pith_y=np.float32(pith[1]),
            across=across.astype(np.float32),
            x_translation=np.float32(x_translation),
            ring_width=np.float32(T), d_init=d_init.astype(np.float32),
            sec34_version=np.int32(SEC34_VERSION),
            curve_off_prof=wrap_halfT(o, T).astype(np.float32))
        return inst
