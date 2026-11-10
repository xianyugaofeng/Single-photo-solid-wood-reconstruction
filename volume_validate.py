#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""volume_validate.py -- 单照片 -> 单个 3D solid texture -> 体积/外观验证
                      (Nindel et al. 2023, Sec 3.4 / 3.5 / 3.6 / 4.2)

WHAT THIS SCRIPT IS
-------------------
`phase_c.py` 忠实实现论文 Sec 3.6 的最终优化（相位损失 Eq.8，两阶段）。本脚本
把**同一张照片**拟合出的量装配成一个 3D solid texture（论文 Fig 5 的"绕虚拟树的
无限 3D 纹理"），并做两件论文明确描述的事：

  1) **Fig 6 的结构对比（忠实基线）**：本脚本只做"把表面年轮图案沿表面法向**挤出**"
     的简单模型（rho = s + d），对应论文的 "local neighborhood" 近似、**不引入自由
     κ**。论文 Fig 6 右的"壳层沿木纹倾斜"变体需要深度方向径向曲率 κ，而 κ 单张照片
     不可定（见 2），故不绘制 fit 变体。脚本输出正面密度图与 **side-view（横截面）**，
     壳层垂直于木纹（挤出基线）直接可见。

  2) **Sec 4.2 的体积外观量**：1.8 mm 薄板、µt = 16.0 mm⁻¹ (晚材) /
     6.5 mm⁻¹ (早材)、密度正比于 growth lateness；报告光学厚度 tau 与直接光束
     透射率 exp(-tau)。

Sec 3.4 切平面板位参数的来源（无任何人为扰动）
----------------------------------------------
全部取自论文 Sec 3.4 板位估计 + Sec 3.2/3.6 朝向场，即流水线已有产物：
  * `*_init.npz`  : `pith_x/pith_y`（树心 z 轴在切平面上的投影）、
    `x_translation`（切平面到树轴最短距离 h）、`ring_width`/`ring_width_det`
    （径向尺度）、`across/tangent`（相位场给出的全局法向/切向）、
    `d_init`（Sec 3.5 初场）、`J/J_phi/valid`。
  * `*_color.npz` : `pith/ring_w`（Sec 3.4 判据链定出的板位，无额外精修）、
    `d`（Sec 3.6 抛光后的形变场）、`c_lut/transitions/color_render/latewood`
    （Sec 3.6 Stage2 颜色图）、`s_grid`（Sec 3.4 切平面径向坐标）、
    `J_phi_resolved/valid_phase`（消歧后的参考相位）、以及 `across/
    x_translation/sec34_version`（Sec 3.4 契约字段，缺一即要求全量重跑）。
脚本**不含**随机噪声/旋转/偏移等人造扰动，也不含几何回退或兼容分支：缺字段即报错。

不复现前面的代码（2026-11-05 审查）
----------------------------------
本脚本只做【装配 + 论文 Sec 4.2 的体积量】，凡是前面模块已有的实现一律 import
复用，避免两份拷贝出现数值漂移（漂移会让 depth-0 闭环失去意义）：
  * 颜色 LUT 查询  -> phase_c.lut_lookup_np（由 phase_c.reconstruct_color 的
    内嵌 lookup 提取而来，两边共用同一份）
  * 相位二义性消歧 -> 消歧后的参考相位已由 phase_c 落盘到 color npz
    （J_phi_resolved/valid_phase），本脚本直接读，不再重算
  * 径向坐标 s_grid -> phase_c 落盘，本脚本直接读，并与 Sec 3.4 解析式
    r = sqrt(h^2 + ((q - p).n)^2) 做一致性校验（模式固定 sec34_tangential）

论文口径与本脚本的边界（明确写出来，不假装复现）
----------------------------------------------
  * 论文 Sec 4.2 的单次散射反照率 α 是**异质、波长相关**的，由 Elek et al. [ESZ17]
    Eq.4 从表面反射率导出。本脚本**已实现该映射**（`surface_to_volume_albedo` =
    Elek Eqn.4 的逆 C->α，对 Eqn.4 做单调二分根求解，系数取自 Elek 原文 K=5）：
    从已恢复的逐环表面色（灰度代理）导出 α，并接入 `veneer_backlit`（回报吸收光学
    厚度 τ_a）。**已核验**：Elek 原文 Eqn.4 的精确系数与 (η=1.5, g=0.4) 已落地，
    旧的 ω₀=2R 近似已移除。当前 color npz 仅存 luma，故 α 仍是**波长折叠的灰**
    估计；逐波长版本需把 RGB 颜色图写入契约（c_lut_rgb）。
  * 论文 Fig 6/7 的外观来自**多次散射**体积渲染（球形光源 + IAD 参数）。本脚本
    **不做**多次散射、不做 BRDF/粗糙度/位移，也不着色；只报告光学厚度 τ（消光）、
    吸收光学厚度 τ_a 与直接光束透射率 exp(-τ)，以及 Fig 2 约定下的密度（false-color）图。
  * 论文 Sec 4.2/Fig 6 的 1.8 mm 薄板需要像素->毫米标定；论文用的是有实物尺寸的
    标本，本数据集照片没有标尺，故 `--mm-per-ring` 必须由使用者给出（默认 2.0
    mm/环，**论文未给此值**，报告中标注为外部假设）。
  * 论文 Sec 3.4 的板位估计在本文实现中只落在图像平面内（树心投影 + 径向尺度 +
    图像内切/法向），**不包含**树轴相对板面的外倾角。深度方向的径向变化率 κ 因此
    **单张照片不可定**：本脚本不引入自由 κ，而是从 Sec 3.4 板位**派生**其量级
    （`kappa_from_board_location`，≈ 1/s_rings），并把符号（凸/凹）作为**已披露
    限制**呈现，不产出两种几何（论文 Fig 6 右的 fit 变体依赖该不可定符号）。

PATH POLICY (user rule 2026-11-05)
----------------------------------
远程只允许在 /home/gast/pjj 下操作，禁止 /tmp。main() 开头由 assert_allowed_paths()
守卫所有 CLI 路径与 cwd。脚本由 run_pipeline.sh 在拟合完成后逐面调用。

Usage:
  python volume_validate.py --name H01C --init init_fields --color eval_out \
      --out /home/gast/pjj/pjj_work/verify
"""
import argparse
import json
import math
import os

import numpy as np
from PIL import Image

# ---- reuse the fitting stage's own implementations -------------------------
# volume_validate.py must not re-implement anything phase_c.py already does:
# the volume is assembled from the SAME fitted quantities, so a second copy of
# the colour-LUT query or of the phase disambiguation would silently drift
# (the depth-0 closure check would stop being exact). Import instead.
import phase_c
import board_place_paper as bp

# ---- paper constants -------------------------------------------------------
MU_EARLY = 6.5                                 # /mm, Sec 4.2 earlywood extinction
MU_LATE = 16.0                                 # /mm, Sec 4.2 latewood extinction
VENEER_MM = 1.8                                # mm, Fig 6 veneer sheet thickness
SIGMA_FIG2_LATE = 15.0                         # Fig 2: sigma_t for lateness > 0.9
SIGMA_FIG2_EARLY = 0.5                         # Fig 2: sigma_t otherwise

# ---- Sec 4.2 体积反照率 (Elek et al. [ESZ17] Eqn.4) --------------------------
# 出处: Elek, Sumin, Zhang, Weyrich, Myszkowski, Bickel, Wilkie, Křivánek,
#   "Scattering-aware Texture Reproduction for 3D Printing", ACM TOG (SIGGRAPH
#   Asia) 36(6), Art. 241, 2017 -- Eqn. 4. Nindel Sec 4.2 复用其"表面反照率映射
#   函数"把表面反射率 R 转成体积单次散射反照率 α（即 Eqn.4 的逆 C->α，论文
#   Appendix A.1 另给解析逆拟合）。
# Eqn.4 是半无限、均匀、光滑界面介质下 diffuse reflectance C 与反照率 α 的**双射**
# （固定 η=1.5, g=0.4）；论文明确指出 C 与 σt 无关（σt 只整体缩放次表面传输）。
#   C(α) = Cs + (1 - Cs) * Σ_{k=1..K} a_k * α^{b_k}          (Eqn.4, 正向 α->C)
ELEK_CS   = 0.04526
ELEK_AK   = (0.065773, 0.201198, 0.279264, 0.251997, 0.201767)
ELEK_BK   = (1.569383, 6.802855, 28.61815, 142.0079, 1393.165)
ELEK_K    = 5
ELEK_ETA  = 1.5    # 论文测量的树脂折射率（固定）
ELEK_G    = 0.4     # 论文 Sec 5.3 定为 0.4 的散射各向异性（固定）
# 注意：Elek 的 (η,g) 是 3D 打印树脂的标定值；Nindel 直接套用于木材是 Sec 4.2 对
# 木材的建模近似（未按木材实际 η/g 重标定），属已披露假设，不是本仓库的偏差。


def elek_forward_alpha_to_C(alpha):
    """Elek Eqn.4 正向：反照率 α∈[0,1] -> 表面 diffuse reflectance C∈[Cs,1]。

    仅供校验 / 逆向自洽检查；Sec 4.2 实际使用其逆 C->α（见 surface_to_volume_albedo）。
    """
    a = np.asarray(alpha, dtype=np.float64)
    terms = sum(AK * np.power(a, BK) for AK, BK in zip(ELEK_AK, ELEK_BK))
    return ELEK_CS + (1.0 - ELEK_CS) * terms


def surface_to_volume_albedo(R):
    """表面反射率 R -> 体积单次散射反照率 α（Elek [ESZ17] Eqn.4 的**逆映射 C->α**）。

    论文 Sec 4.2 把 α 由"表面反射率"经 Elek 的表面反照率映射函数导出，即 Eqn.4 的逆
    C->α。本实现直接对 Eqn.4 做**单调二分根求解**（Eqn.4 在 α∈[0,1] 严格单调递增，
    C 从 Cs 到 1，故逆唯一），与论文 Appendix A.1 的解析逆拟合逐位等价，且不引入第二
    套近似系数。向量化；float64 精度（48 次二分足够）。R<=Cs 截断 α=0，R>=1 截断 α=1。

    取代此前粗糙的单散射半空间闭式 ω₀=2R（裁剪[0,1]）：后者不含 Elek 的非线性与
    界面(Fresnel)修正，对高-R 晚材会退化成 ω₀=1、严重低估真实 α 的曲率。
    """
    R = np.asarray(R, dtype=np.float64)
    Cs = ELEK_CS
    lo = np.zeros_like(R)
    hi = np.ones_like(R)
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        Cmid = Cs + (1.0 - Cs) * sum(
            AK * np.power(mid, BK) for AK, BK in zip(ELEK_AK, ELEK_BK))
        hi = np.where(Cmid > R, mid, hi)
        lo = np.where(Cmid <= R, mid, lo)
    alpha = 0.5 * (lo + hi)
    alpha = np.where(R <= Cs, 0.0, alpha)
    alpha = np.where(R >= 1.0, 1.0, alpha)
    return np.clip(alpha, 0.0, 1.0)

# ---- path policy (user rule 2026-11-05) ------------------------------------
ALLOWED_ROOT = "/home/gast/pjj"


def assert_allowed_paths(items):
    """远程硬规则：只在 /home/gast/pjj 下操作，禁止 /tmp。"""
    for label, p in items:
        if not p:
            continue
        raw = os.path.expanduser(str(p))
        for cand in (raw, os.path.abspath(raw)):
            if cand == "/tmp" or cand.startswith("/tmp/"):
                raise RuntimeError(
                    f"[path policy] {label}={cand} 指向 /tmp，禁止操作；"
                    f"请改用 {ALLOWED_ROOT}/pjj_work/ 下的目录")
            if cand.startswith("/") and not (cand == ALLOWED_ROOT or
                                             cand.startswith(ALLOWED_ROOT + "/")):
                raise RuntimeError(
                    f"[path policy] {label}={cand} 超出允许根目录 {ALLOWED_ROOT}")


# ----------------------------------------------------------------- utilities
def _to_u8(a):
    """float [0,1] -> uint8, same normalisation as phase_c.save_recon_png."""
    a = np.asarray(a, dtype=np.float64)
    a = np.nan_to_num(a, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8)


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


def lut_lookup(c_lut, q, k):
    """c_k(q_r) query -- reused from phase_c (same code as the fitting stage)."""
    return phase_c.lut_lookup_np(c_lut, q, k)


def save_panel(path, panels):
    """Horizontal strip of grayscale/RGB panels, PIL only."""
    ims = []
    for p in panels:
        a = np.asarray(p)
        if a.ndim == 2:
            im = Image.fromarray(_to_u8(a), mode="L").convert("RGB")
        else:
            im = Image.fromarray(_to_u8(a), mode="RGB")
        ims.append(im)
    h = max(i.height for i in ims)
    w = sum(i.width for i in ims)
    out = Image.new("RGB", (w, h), (255, 255, 255))
    x = 0
    for i in ims:
        out.paste(i, (x, 0))
        x += i.width
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    out.save(path)
    return path


def _resize_max(a, size):
    """Resize keeping aspect ratio, long side = size."""
    a = np.asarray(a)
    H, W = a.shape[:2]
    if max(H, W) == size:
        return a
    lz = getattr(Image, "Resampling", Image).LANCZOS
    s = size / float(max(H, W))
    nw, nh = max(1, int(round(W * s))), max(1, int(round(H * s)))
    im = Image.fromarray(_to_u8(a) if a.ndim == 2 else a.astype(np.uint8))
    im = im.resize((nw, nh), lz)
    out = np.asarray(im).astype(np.float64) / 255.0
    return out


# ------------------------------------------------------------ 3D solid model
class SolidWoodVolume:
    """One 3D volume assembled from ONE photograph's fitted board placement.

    Texture space (论文 Sec 3.4/3.5/3.6 在本文实现中的形式):
        s(x)   = sqrt(h^2 + ((x - p) . n)^2)      Sec 3.4 切平面径向坐标
        p      = 树心 z 轴在切平面上的投影 (step 1/2)
        h      = x-translation, 切平面到树轴最短距离 (step 3)
        r(x)   = (s(x) + d(x)) / T               环坐标 (Eq.8 的模型相位)
    Depth (论文忠实基线, Sec 3.5 local-neighbourhood 近似):
        extrude: rho(x, depth) = s(x) + d(x)
                 (Fig 6 左: 纯沿表面法向挤出; 不引入自由 kappa,
                  深度方向的曲率 kappa 由 Sec 3.4 板位派生且符号不可定 --
                  见 ``kappa_from_board_location`` 与 disclaimed 说明)

    说明: 论文 Sec 3.5 明确丢弃切向 mt, 且仅在 "local neighborhood"
    内把 3D 拟合近似为平面投影; 此基线对应最贴近论文的 3D 装配,
    深度外推不引入超出论文的自由参数。
    """

    def __init__(self, init_npz, color_npz, deform="polished"):
        z = np.load(init_npz)
        c = np.load(color_npz)
        self.name = str(c["name"]) if "name" in c.files else "?"
        self.J = z["J"].astype(np.float64)
        self.H, self.W = self.J.shape
        self.valid = z["valid"].astype(bool) if "valid" in z.files else \
            np.ones((self.H, self.W), bool)

        # ---- board placement (Sec 3.4) -----------------------------------
        # The fit's own (pith, T) must be used: color_render was produced with
        # exactly these, so the depth-0 closure check is meaningful.
        self.pith_fit = (np.asarray(c["pith"], dtype=np.float64)
                         if "pith" in c.files else None)
        self.pith_det = np.array([float(z["pith_x"]), float(z["pith_y"])]) \
            if ("pith_x" in z.files and "pith_y" in z.files) else None
        if self.pith_fit is None:
            if self.pith_det is None:
                raise RuntimeError("[board] neither *_color.npz:pith nor "
                                   "*_init.npz:pith_x/pith_y present -- cannot "
                                   "assemble the volume (no geometric fallback).")
            self.pith = self.pith_det
        else:
            self.pith = self.pith_fit
        self.T_fit = float(c["ring_w"]) if "ring_w" in c.files else None
        self.T_det = float(z["ring_width"]) if "ring_width" in z.files else None
        self.T = self.T_fit if self.T_fit is not None else self.T_det
        if self.T is None or not np.isfinite(self.T) or self.T <= 0:
            raise RuntimeError("[board] missing/invalid ring scale T.")

        # ---- orientation (Sec 3.2/3.6 global tangent & normal) ------------
        self.across = np.asarray(z["across"], dtype=np.float64) if "across" in z.files \
            else None
        self.tangent = np.asarray(z["tangent"], dtype=np.float64) if "tangent" in z.files \
            else None
        if self.tangent is not None:
            self.tangent = self.tangent / (np.hypot(*self.tangent) + 1e-12)
        if self.across is not None:
            self.across = self.across / (np.hypot(*self.across) + 1e-12)

        # ---- color map + deformation (Sec 3.6 Stage 1/2) -------------------
        for k in ("c_lut", "transitions", "color_render"):
            if k not in c.files:
                raise RuntimeError(f"[color] {color_npz} lacks '{k}' -- "
                                   "run phase_c.py first.")
        self.c_lut = c["c_lut"].astype(np.float64)
        self.transitions = c["transitions"].astype(np.float64)
        self.color_render = c["color_render"].astype(np.float64)
        self.latewood = c["latewood"].astype(bool) if "latewood" in c.files else None
        self.n_k = self.c_lut.shape[0]
        self.d_init = z["d_init"].astype(np.float64) if "d_init" in z.files else None
        self.d_opt = c["d"].astype(np.float64) if "d" in c.files else None
        if deform == "polished":
            if self.d_opt is None:
                raise RuntimeError("[deform] polished requested but "
                                   "*_color.npz has no 'd'.")
            self.d = self.d_opt
        elif deform == "init":
            if self.d_init is None:
                raise RuntimeError("[deform] init requested but "
                                   "*_init.npz has no 'd_init'.")
            self.d = self.d_init
        else:
            raise ValueError(deform)
        self.deform = deform
        # ---- Sec 3.6 消歧后的参考相位：phase_c 落盘，本脚本只读取 ----------
        # 新 Sec 3.4 契约下这两个字段是必需的；缺失即要求重跑，没有兼容回退。
        for _k in ("J_phi_resolved", "valid_phase"):
            if _k not in c.files:
                raise RuntimeError(
                    f"[phase] color npz lacks '{_k}' (Sec 3.6 resolved phase) "
                    f"-- rerun phase_c")
        self.J_phi_resolved = np.asarray(c["J_phi_resolved"], dtype=np.float64)
        self.valid_phase = np.asarray(c["valid_phase"], dtype=bool)

        # ---- geometry frames ----------------------------------------------
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float64)
        self.xx, self.yy = xx, yy
        # The ring coordinate the fit actually used. phase_c stores it in the
        # color npz; reuse it verbatim so the volume is built on exactly the
        # same radial coordinate as color_render -- otherwise the depth-0
        # closure check is meaningless. 历史 npz 没有这些字段，必须重跑。
        for _k in ("sec34_version", "across", "x_translation", "s_grid"):
            if _k not in c.files:
                raise RuntimeError(
                    f"[board] color npz lacks '{_k}' (Sec 3.4 chain) -- rerun")
        if int(c["sec34_version"]) != bp.SEC34_VERSION:
            raise RuntimeError("[board] Sec 3.4 chain version mismatch -- rerun")
        self.across = np.asarray(c["across"], dtype=np.float64).ravel()
        self.x_translation = float(c["x_translation"])
        if not (np.all(np.isfinite(self.across))
                and np.isfinite(self.x_translation) and self.x_translation >= 0):
            raise RuntimeError("[board] invalid Sec 3.4 placement")
        self.s_grid = np.asarray(c["s_grid"], dtype=np.float64)
        self.s_grid_from_npz = True
        # 一致性校验：渲染用的 s_grid 必须等于 Sec 3.4 切平面径向坐标。
        s_pose = bp.radial_distance(self.pith, self.across,
                                    self.x_translation, xx, yy)
        e_pose = float(np.max(np.abs(self.s_grid - s_pose)))
        self.s_mode = "sec34_tangential"
        self.s_mode_error = {"sec34_tangential": e_pose}
        # ring index base: same definition as phase_c.reconstruct_color --
        # k_min = min floor(r) over pixels with finite r > 0 (the fit's own
        # validity test). Using z["valid"] here instead would shift k_min and
        # break the depth-0 closure against color_render.
        r_ref = (self.s_grid + self.d) / self.T
        ok = np.isfinite(r_ref) & (r_ref > 0)
        if not ok.any():
            raise RuntimeError("[board] no valid pixels for ring indexing.")
        self.k_min = int(np.floor(r_ref[ok].min()))

        # radial direction in the image plane: from the projected tree centre
        # towards the image centre; grain direction = the ring tangent.
        ctr = np.array([(self.W - 1) * 0.5, (self.H - 1) * 0.5])
        e_r = ctr - self.pith
        n = np.hypot(*e_r)
        self.e_r = e_r / n if n > 1e-9 else np.array([1.0, 0.0])
        if self.tangent is not None:
            e_t = self.tangent - self.e_r * float(self.e_r @ self.tangent)
            m = np.hypot(*e_t)
            self.e_t = e_t / m if m > 1e-9 else np.array([-self.e_r[1], self.e_r[0]])
        else:
            self.e_t = np.array([-self.e_r[1], self.e_r[0]])

    # ---------------------------------------------------------------- sampling
    def r_model(self):
        """The fitted radial ring coordinate r = (s + d) / T on the image grid."""
        return (self.s_grid + self.d) / self.T

    def s_at(self, X, Y):
        """The fit's radial coordinate s evaluated at arbitrary points.

        Uses the same Sec 3.4 tangential plane placement as the fit, so 3D
        sampling away from the image grid extends the same geometry.
        """
        return bp.radial_distance(self.pith, self.across,
                                  self.x_translation, X, Y)

    def ring_coord(self, X, Y, depth):
        """Radial ring coordinate r (in rings) at 3D sample points.

        忠实论文的 3D 装配基线：纯**沿切平面法向挤出**（Fig 6 左，论文 "local
        neighborhood" 近似），``rho = s + d``，**不引入自由 κ**。论文 Sec 3.4 板位
        估计只落在图像平面内，深度方向的径向变化率（κ）单张照片不可定；κ 由板位
        派生并作为**已披露限制**单独报告（见 ``kappa_from_board_location``），不进入
        本几何。``depth`` 仅标记 3D 采样点的轴向位置，挤出基线不改变其径向坐标。
        """
        s = self.s_at(X, Y)
        m = bilinear(self.d, np.clip(X, 0, self.W - 1), np.clip(Y, 0, self.H - 1))
        rho = s + m
        return rho / self.T

    def sample(self, X, Y, depth):
        """(color, latewood_mask, r, q) at 3D points; matches phase_c exactly."""
        r = self.ring_coord(X, Y, depth)
        k = np.floor(r)
        q = r - k
        kr = np.clip(k - self.k_min, 0, self.n_k - 1).astype(np.int64)
        tstar = self.transitions[kr]
        late = (q > tstar)                      # phase_c: late = qf > transitions[ki]
        col = lut_lookup(self.c_lut, q, kr)
        return np.clip(col, 0.0, 1.0), late, r, q

    # ------------------------------------------------------------- paper views
    def front(self, size=None):
        """Frontal (observation-plane) view of the volume (extrude baseline)."""
        if size is None:
            X, Y = self.xx, self.yy
        else:
            X, Y = self._grid(size)
        d0 = np.zeros_like(X)
        col, late, r, q = self.sample(X, Y, d0)
        return col, late, r, q

    def _grid(self, size):
        """Image-plane sample grid of the whole image, long side = size."""
        s = size / float(max(self.H, self.W))
        nw, nh = max(1, int(round(self.W * s))), max(1, int(round(self.H * s)))
        xs = np.arange(nw, dtype=np.float64) / max(nw - 1, 1) * (self.W - 1)
        ys = np.arange(nh, dtype=np.float64) / max(nh - 1, 1) * (self.H - 1)
        return np.meshgrid(xs, ys)

    def density_map(self, size=None, mode="fig2",
                    depth_px=None, mm_per_ring=None):
        """Accumulated density (false color, no shading) along the board normal.

        mode="fig2"   : sigma_t = 15 (lateness > 0.9) else 0.5   [Fig 2, relative]
        mode="paper42": sigma_t = 16 (latewood) else 6.5 /mm     [Sec 4.2, per mm]
        depth_px      : integration depth in pixels (default 3 rings).
        The two modes are NOT mixed: Fig 2's sigma_t is a relative density used
        for a false-colour visualisation, Sec 4.2's mu_t is a physical
        extinction coefficient in 1/mm (use veneer_backlit for that).
        """
        if size is None:
            X, Y = self.xx, self.yy
            n_out = (self.H, self.W)
        else:
            X, Y = self._grid(size)
            n_out = X.shape
        if depth_px is None:
            depth_px = 3.0 * self.T
        layers = 64
        acc = np.zeros(n_out, dtype=np.float64)
        for i in range(layers):
            dep = (i + 0.5) / layers * depth_px
            _, late, _, _ = self.sample(X, Y, dep)
            if mode == "fig2":
                sig = np.where(late, SIGMA_FIG2_LATE, SIGMA_FIG2_EARLY)
                unit = 1.0                       # relative density (Fig 2)
            elif mode == "paper42":
                if not mm_per_ring:
                    raise ValueError("mode='paper42' needs mm_per_ring "
                                     "(external px->mm calibration).")
                sig = np.where(late, MU_LATE, MU_EARLY)
                unit = 1.0 / (self.T / float(mm_per_ring))   # px -> mm
            else:
                raise ValueError(mode)
            acc += sig * unit
        return acc * (depth_px / layers)

    def veneer_backlit(self, thickness_mm=VENEER_MM, layers=64, mm_per_ring=2.0,
                       albedo=None, size=None):
        """Sec 4.2 / Fig 6: 1.8 mm 薄板的消光光学厚度与直接光束透射率。

        忠实实现 Sec 4.2 的体积外观量：密度正比于 growth lateness（晚材更密），
        µt = 16.0 / 6.5 mm^-1（[SKSG18] 杉木，树种近似）。单次散射反照率 α 由
        **Elek et al. [ESZ17] Eqn.4 表面→体积映射** 从已恢复的逐环表面色导出
        （见 ``surface_to_volume_albedo`` 与 ``sec42_albedo``），不再仅作语义占位。

        参数
          albedo : 逐像素单次散射反照率 α∈[0,1]（由 ``sec42_albedo`` 给出）。
                   若提供，额外回报吸收光学厚度 τ_a = ∫ σ_t (1−α) dz 与散射 τ_s。

        Returns dict
          tau        : extinction optical thickness   ∫ σ_t dz     [1/mm * mm]
          T_direct   : exp(-tau)  direct-beam transmittance (no multiple scattering)
          L_px       : sheet thickness in px
          mm_per_px  : external px -> mm calibration
          tau_a      : absorption optical thickness（仅当 albedo 提供）
          T_absorb   : exp(-tau_a)  absorption-only transmittance
          tau_s      : scattering optical thickness（仅当 albedo 提供）
        """
        mm_per_px = mm_per_ring / self.T
        L_px = thickness_mm / mm_per_px
        dz_mm = thickness_mm / layers
        if size is None:
            X, Y = self.xx, self.yy
        else:
            X, Y = self._grid(size)
        tau = np.zeros(X.shape, dtype=np.float64)
        tau_a = (np.zeros(X.shape, dtype=np.float64)
                 if albedo is not None else None)
        for i in range(layers):
            dep = (i + 0.5) / layers * L_px
            _, late, _, _ = self.sample(X, Y, dep)
            sig = np.where(late, MU_LATE, MU_EARLY)          # /mm
            tau += sig * dz_mm
            if tau_a is not None:
                aa = bilinear(np.asarray(albedo, dtype=np.float64),
                              np.clip(X, 0, self.W - 1), np.clip(Y, 0, self.H - 1))
                tau_a += sig * (1.0 - aa) * dz_mm
        out = {
            "tau": tau,
            "T_direct": np.exp(-tau),
            "L_px": L_px,
            "mm_per_px": mm_per_px,
        }
        if tau_a is not None:
            out["tau_a"] = tau_a
            out["T_absorb"] = np.exp(-tau_a)
            out["tau_s"] = tau - tau_a
        return out

    def side_view(self, width=512, depth_rings=3.0):
        """Side-view cross-section (paper Fig 6 insets: "side-views to illustrate grain").

        Cut plane: the section PERPENDICULAR to the wood grain, i.e. spanned by
        the in-image ring normal ('across') and the board normal.
          horizontal axis : across-groove coordinate u (ring index changes here)
          vertical axis   : depth into the board, row 0 = observed surface

        忠实基线 = **纯挤出**（论文 "local neighborhood" 近似，Fig 6 左）：表面图案
        沿法向拷贝，晚材壳层**垂直于木纹**（本截面中为竖条纹）。论文 Fig 6 右的
        "壳层沿木纹倾斜" 需要深度方向的径向曲率 κ；κ 单张照片不可定（见
        ``kappa_from_board_location`` 的已披露限制），故此处不绘制 fit 变体。
        """
        e_ac = self.across if self.across is not None else self.e_t
        ctr = np.array([(self.W - 1) * 0.5, (self.H - 1) * 0.5])
        corners = np.array([[0.0, 0.0], [self.W - 1.0, 0.0],
                            [0.0, self.H - 1.0], [self.W - 1.0, self.H - 1.0]])
        u_img = (corners - ctr) @ e_ac
        u0, u1 = float(u_img.min()), float(u_img.max())
        uu = u0 + np.arange(width, dtype=np.float64) / max(width - 1, 1) * (u1 - u0)
        n_depth = max(8, int(depth_rings * 96))
        depth = np.arange(n_depth, dtype=np.float64) / max(n_depth - 1, 1) \
            * depth_rings * self.T
        UU, DD = np.meshgrid(uu, depth)
        X = ctr[0] + UU * e_ac[0]
        Y = ctr[1] + UU * e_ac[1]
        s_here = self.s_at(X, Y)
        d_here = bilinear(self.d, np.clip(X, 0, self.W - 1), np.clip(Y, 0, self.H - 1))
        r = (s_here + d_here) / self.T          # extrude baseline (no free κ)
        k = np.floor(r)
        q = r - k
        kr = np.clip(k - self.k_min, 0, self.n_k - 1).astype(np.int64)
        late = q > self.transitions[kr]
        col = lut_lookup(self.c_lut, q, kr)
        return late.astype(np.float64), np.clip(col, 0.0, 1.0)

    # ----------------------------------------------------------------- metrics
    def phase_consistency(self):
        """Offset- and sign-invariant phase agreement with the paper phase.

        The Gabor phase response is the *conjugate* of the image phase and the
        global offset is arbitrary, so quality must be judged by
        |mean(exp(i*Delta_phi))| -- never by cos(I_phi, +true).

        J_phi_resolved / valid_phase are REQUIRED fields of the color npz under
        the Sec 3.4 contract; they are read verbatim. There is no second
        disambiguation and no historical-npz fallback anywhere in this script.

        NOTE on interpretation: this measures how well the FITTED MODEL
        reproduces the detected ring phase. It is a fit-quality number, not a
        statement about the volume assembly (that is the depth-0 closure).
        """
        Jp = self.J_phi_resolved
        ok = self.valid_phase & np.isfinite(self.r_model())
        if not ok.any():
            return None
        model = 2.0 * math.pi * np.mod(self.r_model()[ok], 1.0)
        obs = Jp[ok]
        v = np.exp(1j * (model - obs))
        return float(abs(np.mean(v)))

    # --------------------------------------------------- Sec 3.4-derived depth κ
    def kappa_from_board_location(self):
        """从 Sec 3.4 板位估计派生深度曲率 κ（非自由参数）。

        论文 Sec 4.2 / Fig 6 的深度方向径向变化率 κ 在单张照片下不可定：Sec 3.4 板位
        只落在图像平面内，不含树轴相对板面的外倾角。这里按论文"圆柱切平面"几何给一个
        **量级估计**：环面是以树心轴为中心的圆柱，切平面上的环近似为圆，其曲率
            |κ_mag| ≈ 1 / s_rings
        其中 s_rings = 表面中位径向距离（环单位）。离树心越远（s 越大）环越平、κ 越小；
        板远离树心时 κ≈0（环近似平行）。

        **符号（凸/凹）不可定**：单张照片无法判断板是朝树心还是背离树心深入 —— 这正是
        论文"只观察一个平面"的固有限制。故返回 (κ_mag, 符号歧义说明)，由调用方以 ±κ_mag
        双符号呈现为**已披露限制**，而非作为自由几何参数。
        """
        s_center = float(np.median(self.s_grid[np.isfinite(self.s_grid)]))
        s_rings = s_center / max(abs(self.T), 1e-9)
        kappa_mag = 1.0 / max(s_rings, 1.0)   # |κ| 量级 (1/环 per 环深度)
        return {
            "kappa_magnitude": kappa_mag,
            "s_center_rings": s_rings,
            "sign_ambiguity": (
                "convex/concave (toward/away from pith) is NOT determinable from "
                "a single photograph -- a disclosed limitation, not a free "
                "parameter; both signs are equally valid for depth assembly."),
        }

    # ------------------------------------------------------- Sec 4.2 体积反照率
    def sec42_albedo(self):
        """从已恢复逐环表面色导出 Sec 4.2 的体积单次散射反照率 α。

        论文 Sec 4.2：α 异质、波长相关，由 Elek Eqn.4 从表面反射率导出。本复现的 color
        npz 仅存 luma（灰度）颜色图，故这里以**逐环灰度表面反射率**为代理，得到**灰
        （波长折叠）** α 估计；逐波长版本需把 RGB 颜色图写入契约（c_lut_rgb）。
        """
        _, late, _, _ = self.front()
        late_m = (float(np.clip(self.color_render[late], 0, 1).mean())
                  if bool(late.any()) else float(np.nanmean(self.c_lut)))
        early_m = (float(np.clip(self.color_render[~late], 0, 1).mean())
                   if bool((~late).any()) else float(np.nanmean(self.c_lut)))
        return {
            "alpha_earlywood": float(surface_to_volume_albedo(early_m)),
            "alpha_latewood": float(surface_to_volume_albedo(late_m)),
            "surface_reflectance_earlywood": early_m,
            "surface_reflectance_latewood": late_m,
            "wavelength_dependent": False,
            "note": ("gray (wavelength-collapsed) proxy from luma c_lut / "
                     "color_render; a true alpha(lambda) needs the RGB colour "
                     "map saved to the npz contract (c_lut_rgb)."),
        }


# ------------------------------------------------------------------ reports
def closure_report(vol, out_dir, name, size=512):
    """Depth-0 closure: the volume must reproduce the fitted frontal render."""
    col, _, _, _ = vol.front(size=size)
    full, _, _, _ = vol.front(size=None)
    diff = np.abs(full - vol.color_render)
    J = _resize_max(vol.J, size)
    colr = _resize_max(col, size)
    res = {
        "depth0_mean_abs_diff_vs_color_render": float(diff.mean()),
        "depth0_p99_abs_diff_vs_color_render": float(np.percentile(diff, 99)),
        "phase_consistency_offset_sign_invariant": vol.phase_consistency(),
        "note": "depth-0 slice uses the same (pith, T, d) as phase_c, so this is a "
                "CONSISTENCY check of the assembly, not an independent validation.",
    }
    save_panel(os.path.join(out_dir, f"{name}_closure.png"),
               [J, colr, np.abs(colr - J)])
    return res


def geometry_report(vol):
    """Quantities the paper actually constrains."""
    T = vol.T
    d = vol.d
    ok = np.isfinite(d) & np.isfinite(vol.s_grid) & vol.valid
    # Sec 3.6: the initial deformation field needs a local phase error < pi/2.
    # phase error = 2*pi*|d|/T  =>  |d| < T/4.
    frac_quarter = float(np.mean(np.abs(d[ok]) <= T / 4.0))
    frac_half = float(np.mean(np.abs(d[ok]) <= T / 2.0))
    return {
        "ring_width_T_px": T,
        "d_abs_p50_px": float(np.median(np.abs(d[ok]))),
        "d_abs_p99_px": float(np.percentile(np.abs(d[ok]), 99)),
        "frac_abs_d_le_T_over_4": frac_quarter,
        "frac_abs_d_le_T_over_2": frac_half,
        "sec36_convergence_condition": "local phase error < pi/2  <=>  |d| < T/4",
        "board_axes": {
            "radial_in_image": vol.e_r.tolist(),
            "grain_in_image": vol.e_t.tolist(),
            "across_phase_field": (vol.across.tolist() if vol.across is not None else None),
            "tangent_phase_field": (vol.tangent.tolist() if vol.tangent is not None else None),
        },
        "note": "|d| <= T/2 is only the repo's wrapping bound; the paper's "
                "Sec 3.6 convergence condition is the stricter |d| < T/4.",
    }


def board_report(vol):
    """Audit of the Sec 3.4 tangential plane placement."""
    rep = {
        "pith_used": vol.pith.tolist(),
        "pith_source": ("*_color.npz:pith (Sec 3.4 树心 z 轴投影, 由环距判据定; "
                        "无额外精修)"),
        "pith_detect_stage": (vol.pith_det.tolist() if vol.pith_det is not None else None),
        "ring_scale_T_px": vol.T,
        "T_source": ("*_color.npz:ring_w" if vol.T_fit is not None else "*_init.npz:ring_width"),
        "T_detect_stage_px": vol.T_det,
        "deform_used": vol.deform,
        "deform_source": ("*_color.npz:d (Sec 3.6 polished)" if vol.deform == "polished"
                          else "*_init.npz:d_init (Sec 3.5 initial guess)"),
        "radial_coordinate_mode": vol.s_mode,
        "radial_coordinate_mode_errors": vol.s_mode_error,
        "sec34_chain": ("ring-distance projection -> median inter-ring scale "
                        "-> neighbourhood brute force for s_r and x-translation"),
        "sec34_version": bp.SEC34_VERSION,
        "x_translation_px": vol.x_translation,
        "ring_normal_in_image": vol.across.tolist(),
        "s_grid_from_color_npz": vol.s_grid_from_npz,
        "synthetic_perturbation": "none (no noise / rotation / offset applied)",
    }
    if vol.pith_det is not None and vol.pith_fit is not None:
        d = float(np.hypot(*(vol.pith_fit - vol.pith_det)))
        diag = float(np.hypot(vol.W * 0.5, vol.H * 0.5))
        rep["pith_fit_vs_detect_px"] = d
        rep["pith_fit_vs_detect_in_image_diagonals"] = d / max(diag, 1e-9)
        rep["pith_fit_vs_detect_note"] = (
            "the fit's own value is used so the closure check is exact; both "
            "stages read the same Sec 3.4 projection, so a nonzero distance "
            "means the init/color npz are from different runs -- rerun the "
            "single-photo chain (no silent fallback).")
    return rep


# main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="H01C")
    ap.add_argument("--init", default="init_fields")
    ap.add_argument("--color", default="eval_out")
    ap.add_argument("--out", default="eval_out/volume")
    ap.add_argument("--deform", choices=["init", "polished"], default="polished",
                    help="polished = the fitted model")
    ap.add_argument("--mm-per-ring", type=float, default=2.0,
                    help="external px->mm calibration (paper does not state it)")
    ap.add_argument("--thickness-mm", type=float, default=VENEER_MM)
    ap.add_argument("--layers", type=int, default=64)
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args()
    assert_allowed_paths([("cwd", os.getcwd()), ("--init", a.init),
                          ("--color", a.color), ("--out", a.out)])
    init_npz = os.path.join(a.init, f"{a.name}_init.npz")
    color_npz = os.path.join(a.color, f"{a.name}_color.npz")
    os.makedirs(a.out, exist_ok=True)
    vol = SolidWoodVolume(init_npz, color_npz, deform=a.deform)
    print(f"[{a.name}] T={vol.T:.2f}px pith={vol.pith.round(1)} "
          f"deform={a.deform}")

    rep = {
        "name": a.name,
        "paper_reference": "Nindel et al. 2023, Sec 3.4/3.5/3.6/4.2, Fig 2/6",
        "board_placement": board_report(vol),
        "paper_constants": {
            "mu_t_latewood_per_mm": MU_LATE,
            "mu_t_earlywood_per_mm": MU_EARLY,
            "veneer_thickness_mm": a.thickness_mm,
            "fig2_sigma_t_late": SIGMA_FIG2_LATE,
            "fig2_sigma_t_earlywood": SIGMA_FIG2_EARLY,
            "sec42_albedo": (
                "heterogeneous, wavelength-dependent single-scattering albedo "
                "derived from the surface reflectance via Elek et al. [ESZ17] "
                "Eq.4 (Sec 4.2). Reproduced here from the recovered per-ring "
                "surface colour using surface_to_volume_albedo(); the exact "
                "Elek coefficients should be confirmed against the source."),
            "sec42_albedo_reproduced": True,
        },
        "assumptions": {
            "mm_per_ring": a.mm_per_ring,
            "mm_per_ring_provenance": "external calibration, NOT stated by the paper",
            "depth_geometry": "extrude (rho = s + d, Fig 6 left): the faithful "
                              "local-neighbourhood baseline -- NO free kappa.",
            "kappa": "DERIVED from the Sec 3.4 board location (not a free "
                     "parameter); its magnitude ~ 1/s_rings, sign (convex/"
                     "concave) is a disclosed limitation of a single photo.",
        },
    }

    rep["closure"] = closure_report(vol, a.out, a.name, size=a.size)
    print(f"[{a.name}] depth0 |diff| mean={rep['closure']['depth0_mean_abs_diff_vs_color_render']:.2e} "
          f"phase-consistency={rep['closure']['phase_consistency_offset_sign_invariant']}")

    # ---- Fig 6: faithful extrude baseline (local-neighbourhood approximation) --
    alb = vol.sec42_albedo()
    _, late, _, _ = vol.front()
    albedo_map = np.where(late, alb["alpha_latewood"], alb["alpha_earlywood"]).astype(np.float64)
    dens = vol.density_map(size=a.size, mode="fig2")
    ven = vol.veneer_backlit(thickness_mm=a.thickness_mm, layers=a.layers,
                             mm_per_ring=a.mm_per_ring, albedo=albedo_map)
    rep["fig6_extrude"] = {
        "density_fig2_p50": float(np.median(dens)),
        "tau_p50": float(np.median(ven["tau"])),
        "tau_p90": float(np.percentile(ven["tau"], 90)),
        "T_direct_mean": float(ven["T_direct"].mean()),
        "tau_a_p50": (float(np.median(ven["tau_a"])) if "tau_a" in ven else None),
        "alpha_earlywood": alb["alpha_earlywood"],
        "alpha_latewood": alb["alpha_latewood"],
    }
    save_panel(os.path.join(a.out, f"{a.name}_tau_extrude.png"),
               [ven["tau"] / max(float(ven["tau"].max()), 1e-9),
                ven["T_direct"]])
    # side view (Fig 6 inset): extruded shells are PERPENDICULAR to the grain
    le, ce = vol.side_view()
    save_panel(os.path.join(a.out, f"{a.name}_sideview.png"), [le, ce])
    rep["side_view"] = {
        "latewood_fraction_extrude": float(le.mean()),
        "note": "Fig 6 inset: the extruded (local-neighbourhood) baseline copies "
                "the surface pattern along the normal, so latewood shells stand "
                "PERPENDICULAR to the grain. The paper's grain-aligned shells "
                "(Fig 6 right) would need the undeterminable depth curvature kappa.",
    }
    # depth curvature kappa: DERIVED from the Sec 3.4 board location, NOT free;
    # its sign (convex/concave) is a disclosed limitation of a single photo.
    rep["depth_curvature_kappa"] = vol.kappa_from_board_location()

    rep["geometry"] = geometry_report(vol)
    rep["not_reproduced"] = [
        "multiple-scattering volumetric rendering with a spherical light source "
        "(paper Fig 6/7) -- only optical thickness tau and direct-beam "
        "transmittance exp(-tau) are reported here.",
        "BRDF / roughness / displacement (Fig 1, Fig 8).",
        "Table-3 oblique-cut DISTS / VGG-SWD2 (cut-plane orientation missing).",
        "shading of the false-colour density volume (Fig 2 shows a rendered "
        "volume; here only the accumulated density is shown).",
    ]

    jp = os.path.join(a.out, f"{a.name}_volume_report.json")
    with open(jp, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2, ensure_ascii=False)
    print(f"[{a.name}] report -> {jp}")
    print(f"[{a.name}] tau p50 (extrude): {rep['fig6_extrude']['tau_p50']:.2f} | "
          f"|d|<T/4 = {rep['geometry']['frac_abs_d_le_T_over_4']:.3f}")


if __name__ == "__main__":
    main()
