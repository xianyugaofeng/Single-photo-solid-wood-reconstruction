#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
detect_init.py -- Nindel 等人 2023 年的年轮检测与初始化（第 3.2-3.5 节）
自包含（需要 GPU）严格遵循论文中确定性的曲变-Gabor 流水线 —— 
【无】机器学习，【无】U-Net（那是我们用来进行对比的基线方法）

对于一张观测到的木块面照片：
    1. 局部方向场：平滑 Scharr 梯度 -> 在矩形邻域内求平均 -> 旋转 90 度
       （论文第 3.2 节字面意义上的做法；采用结构张量）
    2. 弯曲区域（2p+1 条轮廓线 x 2q+1 个采样点），顺应上述方向场
    3. 根据图块（patch）的峰值计数得到局部环频率
    4. 完整的二维复数 Gabor K={K_re, K_im}（公式 2-4）
       与【每一个】弯曲图块进行卷积，然后对所有图块逐像素进行【累加】
       -> 得到复数滤波图像 I_f=(I_re, I_im)；转为极坐标 I_mag/I_phi
    5. 【最终】方向场 = 对相位图像 I_phi 本身应用相同的梯度平均过程
       （论文第 3.2 节最后一段）
    6. 年轮边界 = 论文中的负过零点 I_phi = +pi/2（**相位即论文原始相位，无任何偏移**）：
       I_phi=+pi/2 处亮度负向过零（晚材->早材的锐边）；暗线中心在 I_phi=pi、亮线中心在 0。
       （2026-11-03 删除了 PHASE_OFFSET=-π/2：它把"暗线中心 π"平移成 π/2，等于把环边界
       钉在晚材带中心，与论文的过零定义差半个晚材带。）
    7. 年轮提取 = 【论文 3.3 行走法】：在 I_phi≈π/2 处播种，沿局部朝向场双向
       行走（可跨过相位被压平的缺口），把走过的点栅格化为年轮掩码。
       （等相位等值线 iso 主检测已于 2026-11-03 删除，只保留 walk。）
    8. 板材估计 (Sec 3.4) 与初始径向形变场 (Sec 3.5)：现统一委托给同目录的
       board_place_paper.py 完成（树心投影 + 环阶梯 + 暴力搜索 + Huber IRLS
       偏移剖面），本文件不再内联 build_init_field 的逐剖面解缠构造
    9. 可选评估：将追踪出的年轮与手动标注掩码（ann mask）对比 （3px 协议）

Output npz: d_init, valid, ring_width, ring_width_det, across, tangent, J,
            J_phi, J_mag, I_re, I_im, rings (bool mask), curve_xy, curve_off,
            pith_x, pith_y, ring_scale, n_curves, curve_resid_med, basin_max,
            pith_model, k_index, curve_offset, phase_scale, ann_sens,
            ann_prec, p, q, target, stride, saved_utc
Usage:
  python detect_init.py --img data/H18/A_col.png --out init_fields/H18A_init \
        [--ann data/H18/A_ann.png] [--p 80] [--q 80] \
        [--on-fail raise|skip]
  # 板材估计与 d_init 现已内联完成（等价于 board_place_paper.py）；
  # 若只想对已存在的 *_init.npz 重做板材定位，仍可直接运行 board_place_paper.py
"""
import argparse
import os

# 限制每个进程的 BLAS 线程数：本文件在检测阶段会把 ~55 万条剖面扇出到多核
# （_period_from_radial_profiles 的 multiprocessing），且通常 3 个面并发运行；
# 若每个 worker 再各起一整套 OpenBLAS/MKL 线程，会发生严重超订与内存争抢
# （实测本地直接 OOM/分配失败、多核反而比串行慢）。并行交给 multiprocessing，
# BLAS 单线程即可；下游 GPU 阶段的 torch FFT 不走 BLAS，不受影响。
# 用 setdefault 以尊重用户在启动前显式设置的环境变量。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("GOTO_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time as _time

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.signal import find_peaks
import time
import sys
import multiprocessing as _mp

# 板材估计 (Sec 3.4) + 初始形变场构建 (Sec 3.5) 现统一委托给 board_place_paper.py
# （单一事实来源），替换原先 detect_init 内联的 build_init_field 逐剖面解缠构造。
# board_place_paper.py 与本文件同目录，这里把脚本目录加入 sys.path 以保证无论从
# 哪个工作目录调用都能 import 到它（与 main.py 的做法一致）。
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import board_place_paper as bp

# 年轮提取只保留论文 3.3 的行走法（walk_rings），不再依赖 skimage.find_contours。
# （等相位等值线 iso 主检测已于 2026-11-03 删除。）

try:
    import torch
    import torch.nn.functional as tF
    _HAS_TORCH = True
except Exception:                                    # torch missing -> CPU only
    torch = None
    tF = None
    _HAS_TORCH = False

# ---- tuned constants (see HANDOFF.md; paper uses p=q=80 on 750x735) ----
SIGMA_ALONG = 12.0     # Gabor滤波器沿环方向的宽度（适应/容忍曲率）
# 跨环宽度 σ_x 没有常量：它由局部环周期唯一决定（σ_x = 0.25/f，见 curved_gabor_kernel），
# 只受下面这对物理边界约束。旧的固定 SIGMA_ACROSS=2.5 在细环上会退化成中心-环绕核
# （实测 27px 环上 |I_im|/|I_re| 仅 0.078 vs 0.362），已于 2026-11-02 彻底移除。
SIGMA_X_MIN = 3.0      # 自适应跨环宽度的下限 (px)
SIGMA_X_MAX = 15.0     # 自适应跨环宽度的上限 (px)
BORDER = 8             # border excluded (convolve padding artifacts)
HP_SIGMA = 15.0        # highpass sigma for orientation (removes low-freq shading)
# 论文目标分辨率（Sec 4；p=q=80 的 161×161 patch 尺度基准）。输入先在 detect_init
# 降采样到此尺寸，下游 phase_c 直接复用写进 npz 的 J，全链一致。
PAPER_W = 750
PAPER_H = 735
MAG_PCTL = 5           # 种子幅度门限分位（20→5：让低幅度/淡年轮也能播种，避免整条环被漏检）
TRACE_TOL = 0.6        # 相位容差(rad)：现在【仅用于种子选择/带宽】，不再用作行走中断条件
# 环边界（相位层级）——论文 Sec 3.2 原话（2026-11-03 修正后【不再有任何相位偏移】）：
#   "we can estimate the location of tree ring boundaries at where I_phi(x,y) = pi/2,
#    the location of the signal's negative zero crossing."
# 本实现的相位就是论文式(2)-(4) 的原始相位：K_re=cos（偶）、K_im=sin（奇），
# P'=P*K（式 1 的卷积；2026-11-03 由"相关"改回"卷积"，否则响应共轭）。对 I(x)=cos(2πfx+φ0) 有 I_phi=+φ0，
# 故 I_phi=+π/2 ⇔ cos(2πfx+π/2)=-sin(2πfx) ⇔ 亮度负向过零 ⇔ 环边界（晚材->早材的锐边）。
# 曾经存在的 PHASE_OFFSET=-π/2 把"暗线中心(φ=π)"平移成 π/2，等于把环边界钉在晚材带
# 中心，与上面这条物理定义差半个晚材带；2026-11-03 已删除该偏移（同时删除 npz 的
# phase_offset 字段，改为 phase_def 标记）。
TRACE_TARGET = np.pi / 2.0   # = I_phi=+π/2，论文的负零交叉（真环边界）
TRACE_MAX_STEPS = 3000       # 动量平滑后单条弧可走很长（原 300 会把长弧截断）
TRACE_STEP = 1.2             # 行走步长(px)。逐像素(1px)在低梯度区易抖动、易自交断线
TRACE_MAX_CORR = 0.5         # 每步把点投影回等相位线的最大位移(px)，限制低梯度区爆跳
PHASE_SMOOTH_SIGMA = 2.0     # 缠绕安全相位平滑(对 e^{iφ} 高斯)：抹掉木材纤维纹理产生的相位"辐条"，
                             # 使等相位线恢复为干净同心弧（H18D/F 对比：2.0 兼顾去噪与环覆盖率）
MIN_RING_LEN = 35           # px; below this a "curve" is noise/short spoke, not a ring（50→35：保留近髓心短环）
MERGE_DIST_BASE = 8.0       # 基础拼接端点间距上限(px)：同环被噪声断开的紧邻长弧直接接起来；
                             # 仅用于区分"基础门内紧邻"与"(基础门, fade_dist] 大间距"两类桥接
FADE_DIST = 40.0            # 渐灭端（大间距）桥接命中上限(px)：同环被噪声断开的长弧 / 渐灭端接起来
BRIDGE_CONT_COS = 0.80      # 方向场连续性门：接缝切向 |cos|>=0.80（约 ±37°）即视为同环续接
CORRIDOR_BAND = 8.0         # 桥接走廊半宽(px)，大间距桥接时其他曲线落入则拒绝（防跨环）
CORRIDOR_FULL_DIST = 20.0   # 走廊守卫的"远距"分界(px)：d<=20 只查端点(提速)；d>20 遍历全点
                            # 并启用"曲线穿过"检测（最强跨环信号，防横向穿过的跨环曲线）
# 桥接策略已收敛为唯一方案：论文 §3.3 方向场判据 + 放宽距离(fade_dist) + 走廊守卫，
# 去掉 relax/baseline 冗余分支（消融对比结论见 CHANGELOG 2026-11-04 桥接修复条目）。
MAX_FREQ = 0.30
# Ring-scale band-pass window for orientation estimation (px periods).
# Keeps only spatial periods in [RING_PERIOD_LO, RING_PERIOD_HI]; this removes
# fine machining texture (saw/sanding marks, <~12px, often ~45 deg) AND low-freq
# shading, so the orientation field responds to rings, not to processing marks.
# 注意：带通默认不接入主链，将其删除；其下限 12px 仅用于"开启时"。
# 真正约束逐 patch 周期裁剪下限的是 RING_PERIOD_LO（下方 np.clip 同此值）——近髓心
# 15–20px 环靠此下限放行，不被当成 22px 截掉（2026-11-03 由 22 下调）
RING_PERIOD_LO = 12.0       # 逐 patch 周期裁剪下限(px)：截止 <12px 机加工纹理；放行近髓心 15–20px 环
                          # （2026-11-03 由 22 下调；论文带通下限，见 argparse period_lo=12–120px）
RING_PERIOD_HI = 120.0      # 逐 patch 周期裁剪上限(px)：滤除低频光照，与带通上限一致

# ---- [legacy] iso 等值线相关常量（iso 主检测已删除，仅作 --ring-* 兼容默认值）----
# 年轮提取现只走论文 3.3 的 walk_rings

# ---- 置信门（单级：valid 占比 + |I| 分位）----
# 2026-11-03 精简：移除"长弧松（RING_CONF_PCTL）/短段严（RING_CONF_PCTL_SHORT）"
# 两级置信门（统一用单一 RING_CONF_PCTL）；一并移除已废弃的 RING_COS_LEVELS
# 多层级拼接残留、per-ray 救援及其 RAY_*/RING_RESCUE_NEAR/FRAC 常量、弧长平滑
# 窗口 POLY_SMOOTH_WIN。
# 交付链仍保留"掩码闭运算 + 从闭后掩码重提取曲线"（与 per-ray 无关）。
RING_RESCUE = True          # 交付链开关（--ring-rescue 1/0）：1=base+掩码闭运算+重提取
RING_CLOSE_ITERS = 1        # [deprecated 2026-11-05] 形态学闭运算已删除；仅保留 CLI 兼容


# orientation
_SCHARR_X = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float64) / 16.0
_SCHARR_Y = _SCHARR_X.T.copy()


def st_orientation(img, sigma_smooth=2.0, box=15, box_sigma=None,
                   bandpass=False, return_coh=False):
    """Structure-tensor orientation (paper Sec 3.2's GOAL, not its literal form).
    论文第 3.2 节字面意义上的方向场：平滑 Scharr（算子） -> 在矩形邻域内
    对梯度求平均 -> 旋转 90 度 -> 归一化

    在追踪该场的任何地方build_curved_patches中,每一步都与前一步的切线对齐，符号是通过局部连续性来解决的
    这使得该场完全保持了论文中“平均梯度、旋转90度、归一化”的做法

    为什么在实时流水线中不能用字面梯度平均法（对应实现已删除）：
    字面意义上的方向场是对梯度向量求平均，而环状梯度每半个环就会翻转+-180 度。
    在细密（高频）的环上，平均窗口会跨越多个半环，导致向量相互“抵消”，平均后的方向全是噪声
    （直接测量结果：在真实的 750 像素 H11 图像上，字面方法和暴力法
    的错误率均约为 50%）
    结构张量是对梯度的“平方”求和，因此其最小特征向量就是环的“切线”方向，并且符号稳定
    它不会相互抵消，box=15（大于实际的环间距）使得积分跨越多个环，从而使张量具备良好的条件数

    其最小特征向量是一个符号稳定的变体

    论文 3.2 末段："The final local orientation field is obtained from the phase image
    using the same procedure that calculated the initial local orientation estimate."
    那个 procedure 里**没有**频段选通 —— 只有"平滑 → Scharr → 张量平均 → 旋转90° → 归一化"。
    因此本函数的默认路径就是它；bandpass 参数只作为消融开关保留。

    参数
    ----
    bandpass : False（默认，忠于论文）-> 纯 procedure
               True（消融用）-> 先 bandpass_ring(img) 只留 22–120px 周期。
               实测在人工标注真值上两者打平（|cos| 0.973 vs 0.974，弱区 A 反而略高），
               即"相位图做带通"没有换来更准的方向，只是让场偏离了等值线
               （与 ∇φ 的一致性 0.996→0.955），反而拖慢行走法。故不作为默认。
    return_coh : True -> 额外返回结构张量相干度 (lam1-lam2)/(lam1+lam2)，
                ∈[0,1]，1=各向异性极强（方向可信），0=各向同性（方向无意义）。
                仅用于诊断/行走的种子门，不影响 (cos, sin) 的数值。
    """

    # 高斯抑噪 → Scharr求gx gy
    # Scharr产生梯度，结构张量把梯度升级成邻域主方向
    # 得到逐像素的梯度向量
    g = ndi.gaussian_filter(img, sigma=sigma_smooth)
    gx = ndi.convolve(g, _SCHARR_X, mode="reflect")
    gy = ndi.convolve(g, _SCHARR_Y, mode="reflect")
    # 把每个像素自己的梯度方向升级成这个邻域里纹理主要朝哪个方向

    # 高斯加权平均：sigma 由 box 推导，使有效支撑 ≈ 原 box 窗口
    if box_sigma is None:
        box_sigma = box / 6.0

    # 结构张量的定义就是梯度外积的邻域加权平均
    # 平方梯度消除半环相消，得到空间连续稳定的切向场
    a11 = ndi.gaussian_filter(gx * gx, sigma=box_sigma, mode="reflect")
    a12 = ndi.gaussian_filter(gx * gy, sigma=box_sigma, mode="reflect")
    a22 = ndi.gaussian_filter(gy * gy, sigma=box_sigma, mode="reflect")
    tr = a11 + a22
    disc = np.sqrt(np.maximum(tr * tr / 4 - (a11 * a22 - a12 * a12), 0.0))
    # 对应切向（年轮方向） λ_min 对应的特征向量 = 梯度次方向 = 年轮切向
    lam2 = tr / 2 - disc                       # minor eigenvalue
    ex, ey = a12, lam2 - a11
    nrm = np.hypot(ex, ey) + 1e-12  # 向量长度；+1e-12 防除零
    if return_coh:
        lam1 = tr / 2 + disc
        coh = (lam1 - lam2) / (lam1 + lam2 + 1e-12)
        return ex / nrm, ey / nrm, coh
    return ex / nrm, ey / nrm       # 每个像素处年轮切向的单位向量的x、y分量


def resolve_sign(cos_t, sin_t, border=10):
    """将切线场残余的+-180度符号歧义，展平为一个全局唯一的一致选择

    结构张量给出的是一个符号稳定的切线，但其最小特征向量仍然带有
    +-180度的符号（ex, -ex），这可能导致逐像素的翻转
    对于切向切割（环近乎平行，视野中没有髓心）而言，环法向场是平滑的且不会发生缠绕，
    因此采用从粗到细的邻域对齐方法，将每个像素翻转至与高斯模糊后的
    邻域场一致，直到达成全局一致性。这取代了resolve_across_seeds方法：
    后者基于光栅行的累乘翻转在真实的ST场上引入了逐行的符号翻转，
    并抵消了相邻的Gabor响应（实测相邻反向比例为19.7%，经过resolve_sign处理后降至 0.52%）

    对于真正的同心图案（视野中有髓心），环法向场会发生缠绕且无法全局展平
    build_curved_patches 在推进时仍然通过局部连续性来解决符号问题，因此
    这里只留下全局种子GLOBAL seed是任意的下游步骤会吸收这一个全局符号.
    """
    # (cos_t, sin_t)是切向 旋转 90°得到法向
    # 对平滑无缠绕的法向做全局符号统一
    # 处理完再转回切向返回
    ax_, ay_ = -sin_t.copy(), cos_t.copy()      # across = rotate90(tangent)

    # 把距边border像素的外框清零
    # 边界处的方向估计不可靠Scharr/张量在边界受reflect填充影响，窗口不完整
    # 若让边界参与邻域一致的投票，可能把边界噪声传播到内部
    # 清零后，gaussian_filter在边界附近看到的是0，相当于不投符号票，内部平滑区自己决定方向

    ax_[:border] = 0; ax_[-border:] = 0; ax_[:, :border] = 0; ax_[:, -border:] = 0
    ay_[:border] = 0; ay_[-border:] = 0; ay_[:, :border] = 0; ay_[:, -border:] = 0
    # 从粗到细的邻域对齐
    for sg in (32, 16, 8, 4, 2):
        # 外循环控制"对齐尺度"
        for _ in range(30):
            # 把当前场在σ=sg尺度上模糊，得到每个像素的局部参考方向（邻域平均）模糊核中心对该像素自身也有贡献
            sax = ndi.gaussian_filter(ax_, sg)
            say = ndi.gaussian_filter(ay_, sg)
            # 点积判据
            # 向量v=(ax,ay)与参考r=(sax,say)的点积为负 → 两者夹角>90° → v与邻域"背道而驰" → 需要翻转
            flip = (ax_ * sax + ay_ * say) < 0
            # 全体都已与邻域同向 → 该尺度收敛，跳出内层，进入更细的尺度
            if not flip.any():
                break
            # 对需要翻的像素原地取反。下一次迭代的模糊参考会随之更新，逐步把翻转像素"拉齐"
            ax_ = np.where(flip, -ax_, ax_)
            ay_ = np.where(flip, -ay_, ay_)
    return ay_, -ax_                            # back to tangent


# ---- 论文 3.2 的逐 patch 频率（数峰）----
# 论文原意："Because the patch is rotated so that it follows the local orientation,
# growth rings will always be aligned horizontally when sampled isometrically. This
# allows estimating the local ring-frequency of a patch from the number of peaks it
# contains." -> 每个 patch 独立估计自己的 f，再用该 f 生成该 patch 的 Gabor 核
# （σx=0.25/f 随之自适应）。
#
# 论文的 patch 是 (2p+1)×(2q+1)（p=q=80 -> 161×161，见 Sec 3.2 / Fig.4）。
# 本实现【严格】按此复现：
#   1) 逐像素一个 (2p+1)×(2q+1) 弯曲 patch，用与 Gabor 累积【同一个】
#      build_curved_patches_t 行走采样（2p+1 条法向轮廓 × 2q+1 个沿环采样点），
#      真实贴合局部曲率；
#   2) 沿环方向 2q+1 条线【全部】参与平均（旧实现只取 5 条、切向仅覆盖 ±40px，
#      远小于 2q+1=161 的全覆盖，已删除）；
#   3) 平均后得到一条 2p+1 长的法向剖面，在剖面上数峰 -> 该 patch 的周期；
#   4) 每个像素独立估计（逐 patch 独立 f），【不做粗网格、不做空间平滑】。
# 偏离全局 f0 / 粗网格平滑的后果（实测）：某区域真实周期 ≠ 全局谱峰时，核包络与
# 振荡失配 -> 正交分量塌陷（|I_im|/|I_re| 低）-> 相位退化成二值锯齿/闭合细胞块
# （H11A、H01D 弱区）。
PATCH_FREQ_PROM = 0.25          # 峰突出度阈值（相对剖面 std）：低于此的起伏不算峰
PATCH_FREQ_MIN_PEAKS = 2        # 至少 2 个峰才能定周期
PATCH_FREQ_PROFILE_SIGMA = 1.5  # 数峰前的 1D 剖面去噪 sigma（仅沿法向，非空间场平滑）
PATCH_FREQ_CHUNK = 256          # 每次送上 GPU 的 anchor 数（显存/固定开销平衡）
# 数峰并行化控制（2026-11-03）：_period_from_radial_profiles 把剖面切块扇出到多核，
# 仅加速、不改任何 find_peaks 调用/阈值/阀门。以下为进程池规模与串行回退阈值。
PERIOD_MP_MIN_ROWS = 4096       # 行数低于此（单测/调试小批量）直接串行，省进程池开销
PERIOD_MP_MAX_PROCS = 16        # 单进程允许起的 worker 上限（避免与同机其他面并行时 CPU 过度超订）


def _period_one_row(row, sd_i, L):
    """单条法向剖面的数峰（与旧版逐行逻辑【逐位一致】）。供多进程 worker 调用。

    只把旧循环体抽成独立函数：find_peaks 的 prominence/distance、端点剔除、
    MIN_PEAKS、峰间距中位都与旧实现完全相同，不引入任何新阈值或阀门。
    返回该 patch 的周期（px）；不满足条件时返回 -1.0（由调用方常数兜底）。
    """
    pk, _ = find_peaks(row, prominence=PATCH_FREQ_PROM * sd_i, distance=6)
    pk = pk[(pk > 2) & (pk < L - 3)]              # 去掉端点（边界截断的假峰）
    if len(pk) < PATCH_FREQ_MIN_PEAKS:
        return -1.0
    # 峰间距中位 = patch 内环间距（"数峰"得到的周期的稳健形式，避免
    # 1/(2p+1) 的粗量化：161px 窗里 3 个峰 -> 53.7px 分辨率太差）
    return float(np.median(np.diff(pk)))


def _period_block_worker(task):
    """处理一个行块：返回 (lo, hi, out)，out 为该块每行的周期。"""
    lo, hi, block, sblock = task
    out = np.empty(block.shape[0], dtype=np.float64)
    for j in range(block.shape[0]):
        out[j] = _period_one_row(block[j], sblock[j], block.shape[1])
    return lo, hi, out


def _period_from_radial_profiles(prof):
    """对一批法向剖面 (n, 2p+1) 逐条数峰 -> 年轮周期（px）。论文 3.2 "number of peaks"。

    与旧逻辑【逐位一致】：先沿法向去均值并做 1.5px 高斯去噪（仅 1D 剖面，
    不是对频率场做空间平滑），再 find_peaks(prominence=0.25*std, distance=6)，
    去掉端点假峰，取相邻峰间距的中位数作为该 patch 的周期。
    峰数 < 2 或标准差≈0（平坦区）的 patch 返回 -1，由调用方用常数兜底。
    —— 2026-11-03 性能优化：原实现串行跑 ~55 万次 find_peaks（单线程极慢，卡检测）。
    现把剖面切块扇出到多核并行数峰，【不改动任何 find_peaks 调用/阈值/阀门】，
    结果逐位一致。仅在小批量（单测/调试）或单核环境退化为串行，省进程池开销；
    若本函数已运行在子进程内（嵌套调用）也退回串行，避免进程池死锁。
    """
    prof = np.asarray(prof, dtype=np.float64)
    n, L = prof.shape
    prof = prof - prof.mean(axis=1, keepdims=True)
    prof = ndi.gaussian_filter1d(prof, PATCH_FREQ_PROFILE_SIGMA, axis=1)
    sd = prof.std(axis=1)
    per = np.full(n, -1.0)
    good = np.nonzero(sd > 1e-9)[0]
    if good.size == 0:
        return per
    sub = prof[good]
    subsd = sd[good]

    # 小批量 / 单核 / 嵌套调用：直接串行（与多核路径共用同一 _period_one_row，结果一致）。
    if (sub.shape[0] < PERIOD_MP_MIN_ROWS or _mp.cpu_count() <= 1
            or _mp.current_process().name != "MainProcess"):
        for j in range(sub.shape[0]):
            per[good[j]] = _period_one_row(sub[j], subsd[j], L)
        return per

    nprocs = min(_mp.cpu_count(), PERIOD_MP_MAX_PROCS)
    nblocks = max(nprocs * 2, 1)
    edges = np.linspace(0, sub.shape[0], nblocks + 1).astype(np.int64)
    tasks = []
    for b in range(nblocks):
        lo, hi = int(edges[b]), int(edges[b + 1])
        if hi <= lo:
            continue
        tasks.append((lo, hi, sub[lo:hi], subsd[lo:hi]))
    with _mp.Pool(nprocs) as pool:
        for lo, hi, out in pool.map(_period_block_worker, tasks):
            per[good[lo:hi]] = out
    return per


def _radial_profiles_gpu(img_t, field_t, anchors, p, q, dev, chunk):
    """GPU：逐 anchor 构造 (2p+1)×(2q+1) 弯曲 patch，沿切向全 2q+1 条线平均成法向剖面。

    复用 build_curved_patches_t（与 Gabor 累积完全相同的行走采样），保证"频率估计
    用的 patch"与"Gabor 卷积用的 patch"是同一个 patch。返回 (n, 2p+1) numpy。
    切向平均只在 inside（图内可观测）样本上做，避免边界补 0 拉低剖面。
    """
    n = int(anchors.shape[0])
    L = 2 * p + 1
    out = np.empty((n, L), dtype=np.float32)
    for s0 in range(0, n, chunk):
        batch = torch.as_tensor(anchors[s0:s0 + chunk], dtype=torch.float32, device=dev)
        vals, _pts, inside = build_curved_patches_t(img_t, field_t, batch, p, q)
        vm = inside.to(torch.float32)                  # (b, 2p+1, 2q+1)
        vs = vm.sum(dim=2).clamp_min(1.0)              # (b, 2p+1) 每个法向位置的可见点数
        rad = (vals * vm).sum(dim=2) / vs              # 切向 2q+1 条全采后平均
        out[s0:s0 + chunk] = rad.detach().to("cpu").numpy()
    return out


def estimate_patch_freq_field(img, cos_t, sin_t, p=80, q=80, device=None):
    """论文 3.2：在【对齐到局部朝向】的 (2p+1)×(2q+1) 弯曲 patch 内数峰，逐像素
    估计该 patch 自己的环频率（f = 1/周期）。

    严格对应论文（Sec 3.2 / Fig.4）：
      - patch 尺寸 (2p+1)×(2q+1)，p=q=80 -> 161×161；
      - patch 用与 Gabor 累积同一个弯曲行走 build_curved_patches_t 采样，
        2p+1 条法向轮廓 × 2q+1 个沿环点，真实贴合局部曲率；
      - 沿环方向 2q+1 条线【全部】平均（旧实现只 5 条、±40px，已删除）；
      - 逐像素独立估计，无粗网格、无空间平滑。
    返回 (H,W) 的逐像素周期场（px），供 f=1/period 生成逐 patch Gabor 核。
    """
    img = np.asarray(img, dtype=np.float64)
    H, W = img.shape
    gy, gx = np.mgrid[0:H, 0:W]
    anchors = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)

    use_gpu = bool(_HAS_TORCH and device not in (None, "cpu")
                   and torch.cuda.is_available())
    if use_gpu:
        dev = torch.device("cuda" if device in (None, "auto") else device)
        img_t = torch.as_tensor(img, dtype=torch.float32, device=dev).view(1, 1, H, W)
        field_t = torch.stack([
            torch.as_tensor(cos_t, dtype=torch.float32, device=dev),
            torch.as_tensor(sin_t, dtype=torch.float32, device=dev),
        ]).view(2, 1, H, W)
        profiles = _radial_profiles_gpu(img_t, field_t, anchors, p, q, dev,
                                        PATCH_FREQ_CHUNK)
    else:
        # 逐 patch 频率场也只在 GPU 上采样（与 Gabor 累积共用 build_curved_patches_t）。
        # 原 CPU 参考实现 _radial_profiles_cpu 已于 2026-11-03 删除：它只服务本地单测，
        # 与 GPU 路径的结果差在 float32 舍入内，留着反而让"跑的是哪条路径"变得含糊。
        raise NotImplementedError(
            "estimate_patch_freq_field is GPU-only (build_curved_patches_t + "
            "grid_sample); use --device auto/cuda. The CPU reference path was "
            "removed on 2026-11-03.")

    per = _period_from_radial_profiles(profiles)
    good = (per >= RING_PERIOD_LO) & (per <= RING_PERIOD_HI)
    # 兜底：数峰失败/越界的像素（边界、极弱区）用全体有效周期的中位数填充。
    # 这是【常量兜底】，不是空间平滑——有效像素保持逐 patch 原始估计，不做任何邻域平滑。
    med = float(np.median(per[good])) if good.any() else float(
        np.sqrt(RING_PERIOD_LO * RING_PERIOD_HI))
    per = np.where(good, per, med)
    return per.reshape(H, W)


def curved_gabor_kernel(p, q, f, sig_y=SIGMA_ALONG):
    """
    在图块局部坐标系下的完整2D复数Gabor核（论文公式 2-4）
    给定一个局部频率f，生成一个实部Kre和虚部Kim组成的复Gabor核，用于和图像做相关运算

    图块已经过采样，使得生长环呈水平方向：
    第一轴（u，长度 2p+1）为跨环方向（振荡轴），第二轴（v，长度 2q+1）为沿环方向（宽高斯包络）
    因此，该核沿 u 轴振荡，并由一个各向异性的 2D 高斯包络进行局域化
    这是真正字面意义上的2D Gabor K={K_re, K_im}，而不是1D近似。
    去除了直流分量DC，因此响应编码的是相位，而不是亮度

    自适应跨环宽度：高斯包络必须包含至少约2个振荡周期，否则该核会退化为
    一个中心-环绕centre-surround滤波器，其响应将是纯实数（没有正交/虚部成分）
    此时累积相位会坍缩为二值的0/π锯齿波，环结构就会丢失
    （孤立测试：对于真实的 27 像素环，当sig_x=2.5 时|I_im|/|I_re| = 0.078，而当sig_x=6.0 时为0.362）
    因此，sig_x会根据环周期1/f进行缩放，而不是固定的）

    在已对齐到环结构的局部坐标系下，构造一个沿跨环方向振荡、沿环方向受宽高斯约束、并去除DC分量的2D复数Gabor核
    其中跨环尺度σ_u必须随局部频率f自适应缩放，以保证虚部响应和相位编码不退化

    ---- 对称性契约（论文式 2-4，2026-11-03 固定，勿改成 sin 实部/奇对称）----
    K_re(u) = env(u,v)·cos(2πf u)   关于 u 甚至关于 (u,v) 中心 **偶对称**
    K_im(u) = env(u,v)·sin(2πf u)   关于 u **奇对称**（K_im(-u) = -K_im(u)）
    这正是论文式(2)(3)：cos 给实部、sin 给虚部；配合式(1) 的卷积 P'=P*K
    （**核不翻转**；翻转成互相关会让 K_im 取负→响应共轭），对 I(u)=cos(2πfu+φ0)
    有 I_phi = atan2(I_im, I_re) = +φ0，
    于是 I_phi=+π/2 落在亮度负向过零处 = 论文的环边界。若把 sin 放到实部（奇对称），
    响应相位会整体偏移 π/2，正是旧 PHASE_OFFSET 想掩盖的那个错误。
    DC 去除对本实现是**空操作**：调用方已先减去 patch 均值（P←P-μ），
    故 K_re 加任意常数都不改变 Σ P*·K_re；K_im 的均值按奇对称本就 ≈0。
    """
    # 高斯包络在条纹方向（x 方向）的宽度与频率成反比
    sx = float(np.clip(0.25 / max(f, 1e-6), SIGMA_X_MIN, SIGMA_X_MAX))
    # 生成一个 (2p+1) x (2q+1) 的坐标网格
    u = np.arange(-p, p + 1)
    v = np.arange(-q, q + 1)
    UU, VV = np.meshgrid(u, v, indexing="ij")           # (2p+1, 2q+1)
    # 包络：跨环方向标准差 sx（由频率决定）、沿环方向 sig_y（较宽，弱约束）
    env = np.exp(-0.5 * ((UU / sx) ** 2 + (VV / sig_y) ** 2))
    # 论文式(2)：实部 = 偶对称余弦 × 包络
    Kre = env * np.cos(2 * np.pi * f * UU)
    # 论文式(3)：虚部 = 奇对称正弦 × 包络（与实部正交，使 |I_im|/|I_re|>0）
    Kim = env * np.sin(2 * np.pi * f * UU)
    Kre -= Kre.mean()
    Kim -= Kim.mean()
    return Kre, Kim


def _sample_field_t(pts, field_t):
    """在任意 (x,y) 处对方向场做双线性采样（唯一实现，CPU/GPU 统一走 grid_sample）。

    pts：(N,2) 张量，图像坐标 (x,y)；field_t：(2,1,H,W) 张量，含 (cos_t, sin_t)。
    返回 (ct, st)，均为 (N,)。

    历史上这里有一份 numpy/scipy 的 CPU 复刻（_sample_field，map_coordinates），
    只因为调用方在 CPU 上持有方向场。现在方向场反正要上 GPU（累积本身就是 GPU-only），
    在锚点处直接采样即可，两份实现的边界钳制（1.001px）与双线性权重本来就一致，
    合并后数值只差 float32 舍入。2026-11-02 删除 CPU 版本。

    坐标钳制用 W-1.001 而不是 W-1：grid_sample 的双线性会读右/下邻像素，
    钳到 W-1 会在最后一列/行读到 padding 值，与 CPU 参考实现产生偏差；
    这种偏差会被 marching 累加放大，足以让跨环种子的符号解歧翻转。
    """
    H, W = field_t.shape[-2], field_t.shape[-1]
    # 标准的[0, W-1] → [-1, 1]线性映射
    # grid_sample在双线性插值时会尝试读取右邻像素，但右边已经出界了，只能靠padding_mode="border"填充
    xn = pts[..., 0].clamp(0.0, float(W - 1.001)) / (W - 1) * 2.0 - 1.0
    yn = pts[..., 1].clamp(0.0, float(H - 1.001)) / (H - 1) * 2.0 - 1.0
    
    # 拼成(N, 2)的(x, y)坐标
    # .view(1, -1, 1, 2)：把(N,2)重排为(1, N, 1, 2) = (B=1, H=N, W=1, 2)
    #  grid_sample的grid必须是(B, H_out, W_out, 2)；这里令输出网格为『1行×N列』
    #   (H=N, W=1)，即把全部N个采样点排成一行——这是用grid_sample抽取任意散点的标准做法
    # .expand(2, -1, -1, -1)：扩成(2, 1, N, 2) = (B=2, H=N, W=1, 2)
    #  使batch维=2与field_t的B=2（cos_t / sin_t 两个场分量）对齐，从而一次grid_sample同时采样两个分量。
    # 维度语义始终是(B, H, W, 2)
    grid = torch.stack([xn, yn], dim=-1).view(1, -1, 1, 2).expand(2, -1, -1, -1)
    # (通道数, 批大小, 输出高度, 输出宽度) 出界时取边界值 双线性插值 让角点对齐，保证归一化坐标和像素中心精确对应
    out = tF.grid_sample(field_t, grid, mode="bilinear",
                         padding_mode="border", align_corners=True)
    # view(-1)就是把多维张量展平成一维张量
    return out[0].view(-1), out[1].view(-1)


def build_curved_patches_t(img_t, field_t, anchors_t, p, q):
    """
    垂直于方向的2p+1条轮廓线，每条轮廓线上沿该方向有2q+1个采样点
    给定图像、方向场、anchor点，为每个anchor构造一个(2p+1)x(2q+1)的弯曲采样网格
    跨环方向（法向）：从anchor出发，垂直年轮向正、负各走p步，得到2p+1条平行轮廓的起点
    沿环方向（切向）：从每条轮廓起点出发，沿年轮向正、负各走q步，得到每条轮廓的2q+1个采样点

    方向场存在符号歧义±180度，并且对于同心图案而言，它是一个涡旋，无法在全局范围内被展平
    因此，我们在推进时通过局部连续性LOCAL CONTINUITY来解决符号问题：
    在每一步，我们翻转采样的切线方向，使其与运行参考基准（上一步解析出的切线）对齐（正点积）

    对于相干累加coherent accumulation至关重要：跨环（法向）方向在每个图块中必须指向相同方向
    否则，从相反两侧观察同一个环的两个图块会产生复共轭的Gabor响应，在求和时会相互抵消。
    仅靠运行连续性是不够的（它只能修复图块内部的符号，而种子——锚点的原始切线——在每个锚点上都有任意的符号。

    种子seeding：种子的符号取「切向 (ct0, st0)」，由锚点处直接采样方向场得到。
    该切向种子在 Phase-1 跨环（法向）march 中只用作「切向符号连续性参考」，并非行进方向。
    （旧版有两条分支：调用方传 seeds / 传 None 时用「背离图像中心」的 away 测试兜底。
    前者的 seeds 正是 _sample_field(anchors) 的同一结果，后者只为单锚点诊断存在；
    2026-11-02 合并为唯一实现——在锚点处采样一次，见下方 rct/rst。）
    沿环ALONG推进是按每条轮廓线分别播种的；其符号无关紧要，因为二维Gabor核沿其长轴是偶对称的宽高斯包络，所以翻转沿环方向不会改变相关响应

    边界截断BORDER TRUNCATION：靠近图像边界的点周围的弯曲区域只有部分可观测。
    当采样的弯曲区域跑到图像边缘以外时，常规做法是复制边缘像素Clamp，这会无中生有地制造出假纹理。
    正确的做法是填0并打上标记掩码，让后续的算法知道：这些点没拍到，统计频率或累加时别算它们，免得把边框的假信号算进去

    build_curved_patches的PyTorch对应版本

    img_t：(1,1,H,W)的图像张量；field_t：(2,1,H,W)的张量，包含(cos_t, sin_t)；
    anchors_t：(n,2) 的锚点张量。返回 (vals, pts, inside) 张量；
    vals在图像外部的值为0（padding_mode="zeros"），而inside标记了可观测的样本
    """
    n = anchors_t.shape[0]
    H, W = img_t.shape[-2], img_t.shape[-1]
    # 从anchor出发向正、负两个方向推进的当前位置
    pos = anchors_t.clone()
    neg = anchors_t.clone()
    # (n, 2p+1, 2)存放2p+1条轮廓的起点 从锚点出发的双向轮廓追踪初始化
    starts = torch.empty((n, 2 * p + 1, 2), dtype=anchors_t.dtype,
                         device=anchors_t.device)
    starts[:, p] = anchors_t
    # 在anchor处采样切向(cos, sin) —— 同时就是跨环 march 的「切向符号连续性参考」种子。
    # 这是唯一的一份采样实现（GPU grid_sample）：方向场已经在 GPU 上，直接在这一步取，
    # 不再像旧版那样先由 _sample_field 在 CPU 上用 numpy 插值一遍、再把结果搬回 GPU
    # （两份实现在边界钳制（1.001px）与双线性权重上完全一致，合并后数值只差 float32 舍入）。
    # 种子必须取【切向】(ct0, st0)：若取法向 (-st0, ct0)，Phase-1 的「切向·种子」点积≈0，
    # 首步符号解歧会退化成随机翻转。
    rct, rst = _sample_field_t(anchors_t, field_t)
    nct, nst = rct, rst
    # 跨环推进--法向
    for k in range(1, p + 1):
        ct, st = _sample_field_t(pos, field_t)
        f = (ct * rct + st * rst) < 0
        ct = torch.where(f, -ct, ct)
        st = torch.where(f, -st, st)
        rct, rst = ct, st
        pos = pos + torch.stack([-st, ct], dim=-1)

        ct, st = _sample_field_t(neg, field_t)
        f = (ct * nct + st * nst) < 0
        ct = torch.where(f, -ct, ct)
        st = torch.where(f, -st, st)
        nct, nst = ct, st
        neg = neg - torch.stack([-st, ct], dim=-1)
        
        starts[:, p + k] = pos
        starts[:, p - k] = neg

    # 展平起点，准备沿环推进
    s = starts.reshape(-1, 2)       # [n*(2p+1), 2]
    m = s.shape[0]  # 所有轮廓起点
    pts = torch.empty((m, 2 * q + 1, 2), dtype=anchors_t.dtype,
                      device=anchors_t.device)
    
    pts[:, q] = s
    pos = s.clone()
    neg = s.clone()
    # 沿环方向的参考切向从起点处采样初始化
    rct, rst = _sample_field_t(pos, field_t)
    nct, nst = _sample_field_t(neg, field_t)

    # 跨环推进--切向
    for k in range(1, q + 1):
        ct, st = _sample_field_t(pos, field_t)
        f = (ct * rct + st * rst) < 0
        ct = torch.where(f, -ct, ct)
        st = torch.where(f, -st, st)
        rct, rst = ct, st
        pos = pos + torch.stack([ct, st], dim=-1)

        ct, st = _sample_field_t(neg, field_t)
        f = (ct * nct + st * nst) < 0
        ct = torch.where(f, -ct, ct)
        st = torch.where(f, -st, st)
        nct, nst = ct, st
        neg = neg - torch.stack([ct, st], dim=-1)

        pts[:, q + k] = pos
        pts[:, q - k] = neg

    # n个anchor×轮廓×沿环点×坐标
    pts = pts.reshape(n, 2 * p + 1, 2 * q + 1, 2)
    inside = ((pts[..., 0] >= 0.0) & (pts[..., 0] <= W - 1.0) &
              (pts[..., 1] >= 0.0) & (pts[..., 1] <= H - 1.0))
    # 注意：此处不进行钳制clamp—— 图像外部的采样必须读取为0
    # 如果钳制到边界像素，就会把边缘值混入频率轮廓frequency profile中，从而导致峰值计数发生偏移
    # 而inside掩码已经在所有下游统计中将这些图像外的点排除了
    xn = pts[..., 0] / (W - 1) * 2.0 - 1.0
    yn = pts[..., 1] / (H - 1) * 2.0 - 1.0  # (n, 2p+1, 2q+1)归一化坐标图
    grid = torch.stack([xn, yn], dim=-1).reshape(1, -1, 1, 2)   # 总采样点数N_pts(1, N_pts, 1, 2)
    vals = tF.grid_sample(img_t, grid, mode="bilinear",
                          padding_mode="zeros",
                          align_corners=True).view(n, 2 * p + 1, 2 * q + 1)     # 恢复每个anchor的弯曲块形状
    return vals, pts, inside


def _batched_conv_t(P, K, device, kfft=None):
    """批量 2D **卷积** P' = P * K（论文式 1），same 模式（同尺寸、中心对齐）。

    P：device 上的 (B,R,C) 张量；K：(R,C) 的 numpy 核；kfft 可选传入 K 的预计算
    rfft2（调用方跨数据块缓存）。

    ---- 为什么必须是卷积而不是相关（2026-11-03 修正）----
    旧实现把核翻转 180° 做**互相关**（`np.flip(K)`）。对 Gabor 核，K_re=cos 偶对称
    不受翻转影响，但 K_im=sin 是**奇**函数 → 翻转等于取负 → 复数响应变成共轭：
        corr: I_phi = atan2(-sinφ0, cosφ0) = -φ0      （实测 test_phase_definition B）
        conv: I_phi = atan2(+sinφ0, cosφ0) = +φ0      （论文式 1-4）
    共轭会让"I_phi=+π/2 是负向零交叉"不再成立（共轭下 +π/2 对应正向零交叉），
    这正是历史上不得不引入 PHASE_OFFSET 的原因之一。改用卷积后，相位就字面等于
    论文的 I_phi = arctan2(I_im, I_re)，不需要任何偏移。
    """
    R, C = K.shape
    # 线性卷积的 full 尺寸（避免循环卷积的边界混叠）
    fh, fw = 2 * R - 1, 2 * C - 1
    if kfft is None:
        # 卷积：核**不翻转**（翻转就变成互相关了，见 docstring）
        K_t = torch.as_tensor(np.asarray(K, dtype=np.float32), device=device)
        kfft = torch.fft.rfft2(K_t, s=(fh, fw))
    P_fft = torch.fft.rfft2(P, s=(fh, fw))
    full = torch.fft.irfft2(P_fft * kfft, s=(fh, fw))    # (B, 2R-1, 2C-1)
    # 居中裁剪回 (R,C) = same 模式：输出与输入图块同尺寸且中心对齐
    sh, sw = (fh - R) // 2, (fw - C) // 2
    return full[..., sh:sh + R, sw:sw + C]


def curved_gabor_accumulate(img, cos_t, sin_t, anchors, p, q, chunk=512,
                            sig_y=SIGMA_ALONG, device=None,
                            freqs_field=None):
    """
    对于图像中的每一个像素（锚点），我们构建弯曲区域（大小为 2p+1 x 2q+1）
    将其与完整的二维复数 Gabor 核 K={K_re, K_im}（公式 2-4，使用其检测到的环频率）
    进行卷积 -> 得到滤波后的图块P'，然后将P'散射累加SCATTER-ADD回图像中
    该图块对应的像素位置。对所有重叠图块求平均，得到复数滤波后的图像
    I_f = (I_re, I_im) 转换为极坐标 -> I_mag（幅值）, I_phi（相位）
    这完全就是论文中所描述的“围绕每个点计算一个弯曲区域……将所有图块产生的信号P'累加

    速度：当 stride=1 时，锚点集就是整幅图像，因此我们将逐图块的 FFT 卷积
    向量化为批处理 FFT（BATCHED FFTs，按取整后的环频率进行分组）
    并对每个频带执行一次bincount，而不是为每个图块写一个Python循环

    设备（device）：
    "auto"/"cuda" = GPU 路径：图块采样grid_sample、批处理FFT相关计算以及散射累加都在GPU上运行
    这是实测的三大性能热点（在 750px 图像上分别占运行时间的 79% / 18% / 1%）
    方向场保留在 CPU（scipy/numpy）；逐 patch 频率的 patch 采样复用同一套 GPU 行走
    （见 estimate_patch_freq_field），仅数峰在 CPU；
    GPU 路径与 CPU 路径的结果在 float32 的舍入误差范围内一致

    Gabor 频率 f：**必须**由逐 patch 频率场 freqs_field（2D，论文 3.2 数峰法：
    estimate_patch_freq_field）提供，在锚点坐标处采样，核的 f 与 σ_x=0.25/f
    随空间连续自适应。全局单频（方位平均谱峰）与局部 ACF 两条旧路径已于
    2026-11-02 删除——两者都会在宽谱/弱区样本上给出错误周期，使核包络与信号
    失配、正交分量塌陷，相位退化成二值锯齿/闭合细胞块（实测 H11A、H01D）。
    精确的整板周期仍由下游 ring_width_from_phase（相位解缠）与追踪环中位间距
    （论文 3.4）校正。

    SCATTER-ADD: 散射累加 / 散点相加
    指由于相邻的图块（patches）相互重叠，计算出的值需要根据坐标位置“散布”并累加到原图的对应位置

    BATCHED FFTs: 批处理快速傅里叶变换。将多个独立的 FFT 任务打包成一个批次同时计算，极大提升了 GPU/CPU 的并行效率
    """
    H, W = img.shape
    n = len(anchors)
    """
    切向种子（符号参考）: 调用方（main）预先将 cos_t/sin_t 解析为单一的全局一致符号（对结构张量场执行 resolve_sign），
    因此每个锚点的种子 = (cos_t, sin_t)，即「切向」，而非「跨环/法向 (-sin, cos)」，在各锚点之间已经保持一致。
    （注意：旧注释写成 (-sin, cos) 是错的——若种子取为法向，则 Phase-1 的「切向·种子」点积≈0，首步符号解歧会退化为随机翻转。）
    这防止了旧的光栅式 resolve_across_seeds 方法在真实的 ST 场上引入的共轭抵消（实测有 19.7% 的相邻反向）。
    因此种子的唯一来源就是方向场本身，在 build_curved_patches_t 内按锚点采样一次（不再在这里预算一遍）。
    """
    # 频率 → Gabor核的实部/虚部 (Kre, Kim)
    kcache = {}                       # (rounded f) -> (Kre, Kim)
    # 频率 → 核的 rfft2（卷积用；核**不翻转**，见 _batched_conv_t）
    # 仅GPU 路径使用 用FFT做卷积时，核的频域表示也可缓存
    kfft_cache = {}                   # GPU only: (rounded f) -> rfft2(flipped K)
    # 频率（量化后）作为缓存键：逐 patch 频率场经 2 位量化后键数 ≤4/chunk，
    # kcache/kfft_cache 有界 → 内存可控（见下方量化说明）。
    # 把 n个anchor按每块chunk个分组
    nchunk = (n + chunk - 1) // chunk
    log_every = max(1, nchunk // 20)          # ~20 progress lines
    # 记录起始时刻，供主循环算已用时间/ETA/总耗时
    t_start = _time.time()

    dev = None
    if device is not None and device != "cpu":
        if not _HAS_TORCH:
            raise RuntimeError("GPU path requested but torch is unavailable")
        want = "cuda" if device == "auto" else device
        if not torch.cuda.is_available():
            raise RuntimeError(f"GPU path requested ({device}) but "
                               f"torch.cuda.is_available() is False")
        dev = torch.device(want)
    if dev is not None:
        # 块太小则固定开销重复太多、块太大则显存吃紧  1024在24GB卡上把FFT工作区压在~1GB（约 4% 显存）
        # 同时把每块固定开销摊到1024个anchor上，是开销与显存的平衡点
        # ~1 GB on a 24 GB card (1024 x 321 x 321 complex64, x2 for re/im).
        # FFT 卷积需要为每个 anchor 的 curved region 分配频域工作区
        # 设分块参数 → 把图像与方向场搬上GPU → 初始化三个全图累加器
        # 多频率模式（per-patch freqs_field）：每个 chunk 会按多个频率键分组，
        # 各组 FFT 暂存叠加（实测 rfft2 单次分配可达 ~9.5GB），禁用 1024 抬升、
        # 限 512，否则 24GB 卡 OOM（2026-11-02 wg3 首跑实测）
        if freqs_field is not None:
            chunk = max(min(chunk, 512), 256)
        else:
            raise RuntimeError("curved_gabor_accumulate requires per-patch freqs_field")
        nchunk = (n + chunk - 1) // chunk
        log_every = max(1, nchunk // 20)
        # 把numpy(H,W)转成torch张量
        # GPU显存和算力对float32友好，FFT也用float32
        # 第 0 维 batch=1（单张图） 第 1 维 channel=1（灰度单通道）后两维H,W 
        # PyTorch卷积/FFT的标准4D布局(1, 1, H, W)
        img_t = torch.as_tensor(img, dtype=torch.float32, device=dev).view(1, 1, H, W)
        # 方向场上GPU（cos/sin 堆成 2 通道）
        # 把cos场和sin场当作两个独立单通道场，用batch维并行处理
        field_t = torch.stack([
            torch.as_tensor(cos_t, dtype=torch.float32, device=dev),
            torch.as_tensor(sin_t, dtype=torch.float32, device=dev),
        ]).view(2, 1, H, W)
        # 每个anchor的Gabor响应会被散射累加回全图对应像素而非每个anchor单独输出一个小块
        # Gabor 复响应的实部/虚部分别累加
        # 覆盖计数 记录每个像素被多少个anchor的curved region覆盖
        # 相邻anchor的覆盖区会大量重叠。若直接累加，重叠区响应会被叠加N次、亮度偏大；除以覆盖次数后才是平均，得到一致的响应图
        acc_re = torch.zeros((H, W), dtype=torch.float32, device=dev)
        acc_im = torch.zeros((H, W), dtype=torch.float32, device=dev)
        cnt = torch.zeros((H, W), dtype=torch.float32, device=dev)
    else:
        # The curved-Gabor accumulation has only a torch/GPU implementation
        # (build_curved_patches_t + _batched_conv_t). A CPU reference for this
        # hotspot was never written, so fail fast and honestly instead of
        # allocating dead numpy accumulators and later raising a misleading
        # "torch unavailable" message inside the chunk loop.
        raise NotImplementedError(
            "curved_gabor_accumulate is GPU-only: the batched FFT correlation and "
            "scatter-add run on torch. Use --device auto/cuda (the paper and the "
            "remote nodes use an RTX 4090/3090). The orientation field is CPU "
            "(numpy/scipy); the per-patch frequency field samples its patches on "
            "the GPU and only peak-counts on the CPU.")

    # si生成每块的起始 anchor 索引 c0块编号
    for ci, s0 in enumerate(range(0, n, chunk)):
        if ci % log_every == 0 or ci == nchunk - 1:
            el = _time.time() - t_start
            eta = el / max(ci, 1) * (nchunk - ci) if ci else float("nan")
            print(f"  [accumulate] chunk {ci + 1}/{nchunk} "
                  f"({100.0 * (ci + 1) / nchunk:.0f}%) anchors {s0}:"
                  f"{min(s0 + chunk, n)}/{n} elapsed {el:.0f}s eta {eta:.0f}s",
                  flush=True)

        # 负责对当前块的chunk个anchor构造弯曲区域
        batch = anchors[s0:s0 + chunk]
        if dev is not None:
            # vals_t：每个anchor的采样值
            # pts_t：采样点的坐标 用于后续把响应散射回全图时定位
            # inside_t：有效性掩码 标记每个采样点是否落在图像内 越界点被reflect/nearest兜底，但需标记以便下游不计入或降权
            vals_t, pts_t, inside_t = build_curved_patches_t(
                img_t, field_t,
                torch.as_tensor(batch, dtype=torch.float32, device=dev),
                p, q)
            # detach()：断开自动求导图。推理/累积阶段不需要梯度，释放计算图可省大量显存
            # 搬到CPU并转float32
            patches = vals_t.detach().to("cpu", torch.float32).numpy()
            inside = inside_t.detach().to("cpu").numpy()
        else:
            raise RuntimeError("GPU path requested but torch is unavailable")
        # 论文 3.2 per-patch 频率（单次累积）：freqs_field 是 2D (H,W) 局部频率场，
        # 在锚点坐标处采样（与 cos_t/sin_t 同法，对任意 stride 都对齐）。
        # 勿用 freqs_field[s0:s0+chunk] 切片——那是 2D 场的行切片，得到的 (B,W) 数组
        # 会被下游当 1D 展平，fr 长度暴涨 -> vals_t[sub_t] 申请数十 GB（2026-11-02
        # 实测 17.43GiB OOM，勿回退）。核参数（f 及其 σ_x=0.25/f）随空间连续自适应，
        # 单核族、单遍生成，保相位场几何一致性（勿回退"两遍不同核宽混拼"：已两次证伪）。
        if freqs_field is None:
            raise RuntimeError(
                "curved_gabor_accumulate: freqs_field is required — the global "
                "single-frequency and ACF paths were removed (2026-11-02) because "
                "both degrade the phase field; provide the paper-3.2 per-patch "
                "frequency field (estimate_patch_freq_field).")
        freqs = ndi.map_coordinates(freqs_field, [batch[:, 1], batch[:, 0]],
                                    order=1, mode="nearest")
        """
        对当前chunk里频率有效的anchor，按量化频率分组，每组生成/复用一次Gabor核，做批量相关
        再把每个采样点的复响应散射累加回全图对应像素，最后除以覆盖次数得到平均复响应，输出(I_re, I_im, mag, phi)
        """
        good = (freqs > 0.0) & (freqs <= MAX_FREQ)
        if not good.any():
            continue
        # 多频率模式量化到 2 位小数：局部周期场连续 -> 3 位量化会产生 ~38-256 个
        # 唯一键/chunk，FFT 临时显存随键数爆炸（2026-11-02 实测 10.8GB OOM）；
        # 2 位量化把键数封顶 ≤4，核频率误差 ≤±0.005（周期误差 ≤~3%）远低于场平滑噪声。
        fr = np.round(freqs[good], 2)     # 量化让相近频率归为同一组，共享同一个Gabor核
        # 遍历本块出现的唯一频率
        for key in np.unique(fr):
            m = fr == key
            # 该频率对应的布尔子掩码
            K = kcache.get(key) # 按 key 查核缓存；未命中则生成一次并存入
            if K is None:
                # 按频率key生成(2p+1)×(2q+1)的Gabor核，返回实部Kre、虚部Kim
                # 缓存跨chunk共享，所以同一频率在整个累积过程中只生成一次
                K = curved_gabor_kernel(p, q, key, sig_y)
                kcache[key] = K
            Kre, Kim = K
            if dev is not None:
                # 找出good中为True的所有索引 从中再选出第m个频段对应的索引子集
                sub = np.nonzero(good)[0][m]                 # -> batch indices
                sub_t = torch.as_tensor(sub, dtype=torch.long, device=dev)
                # Bf: anchors的数量
                # R, C是每个图块在局部坐标系下的空间尺寸
                Psub = vals_t[sub_t]                         # (Bf, R, C)
                Vsub = inside_t[sub_t].to(torch.float32)     # observable mask
                # 对每个图块统计有效像素数，形状保持为(Bf, 1, 1)
                # 为了防止某个图块完全没有有效像素时除以0
                vs = Vsub.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
                # 只在可观测像素上计算均值 每个图块里所有(u, v)位置的像素加起来
                # 掩码加权均值
                mu = (Psub * Vsub).sum(dim=(1, 2), keepdim=True) / vs
                Psub = Psub - mu
                kf = kfft_cache.get(key)
                # Gabor核的FFT预计算并缓存
                # 存核的rfft2（卷积，不翻转）
                if kf is None:                    # rfft2 of the kernels (no flip)
                    # 频域卷积：核**保持原样**（翻转会变成互相关，导致响应共轭）
                    kf = tuple(
                        torch.fft.rfft2(
                            torch.as_tensor(np.asarray(Kx, dtype=np.float32), device=dev),
                            # FFT 尺寸参数，用于零填充到足够大的尺寸，避免循环卷积带来的边界混叠
                            # 核零填充到这个尺寸，再做rfft2，保证频域乘法等价于完整的线性相关
                            s=(2 * Kre.shape[0] - 1, 2 * Kre.shape[1] - 1)
                        )
                        # 对实部Kre和虚部Kim分别做一遍上述操作，得到两个FFT核，打包成元组
                        for Kx in (Kre, Kim)
                    )
                    kfft_cache[key] = kf
                
                # 用FFT做批量相关 kfft传入预计算的核频域，避免每组重复FFT核
                # 每个图块在该频率下的复数Gabor响应的实部和虚部
                Pre = _batched_conv_t(Psub, Kre, dev, kfft=kf[0])   # P' real (式 1)
                Pim = _batched_conv_t(Psub, Kim, dev, kfft=kf[1])   # P' imag (式 1)
                # 该组每个采样点的坐标(Bf, 2p+1, 2q+1, 2)
                ppts = pts_t[sub_t]
                # 坐标四舍五入到整数像素并clamp到[0, W-1]/[0, H-1]
                xi = torch.clamp(torch.round(ppts[..., 0]).long(), 0, W - 1)
                yi = torch.clamp(torch.round(ppts[..., 1]).long(), 0, H - 1)
                # 展平成全图一维索引
                flat = (yi * W + xi).reshape(-1)
                # 仅散射（累加）可观测的采样点：位于图像外部的采样点
                # 没有可以贡献的目标像素（如果将其钳制到边界像素上，会虚增该处的覆盖计数，并稀释其幅值）
                # 每个图块的Gabor响应散射回全图像素，也就是做反向累加：每个采样点贡献到它对应的图像像素位置上，最后再除以计数得到平均响应
                vm = (Vsub.reshape(-1) > 0.5)
                # 筛选出有效采样点的布尔向量 flatv只保留这些有效点对应的目标像素索引
                flatv = flat[vm]
                # 按flatv中的索引，把Pre中对应有效点的响应值累加到acc_re的对应像素位置上
                acc_re.view(-1).index_add_(0, flatv, Pre.reshape(-1)[vm])
                acc_im.view(-1).index_add_(0, flatv, Pim.reshape(-1)[vm])
                # 维护一个计数图cnt：每个有效采样点在对应像素位置上加1，记录该像素被多少个采样点覆盖过
                cnt.view(-1).index_add_(
                    0, flatv, torch.ones_like(Pre.reshape(-1)[vm]))
            else:
                raise RuntimeError("GPU path requested but torch is unavailable")
    if dev is not None:
        # 循环内GPU累加器是float32（省显存）
        # 回传时转float64——因为累加是大量数值叠加，float32误差会累积，归一化前升精度减少误差
        acc_re = acc_re.to("cpu", torch.float64).numpy()
        acc_im = acc_im.to("cpu", torch.float64).numpy()
        cnt = cnt.to("cpu", torch.float64).numpy()
    m = cnt > 0
    # acc/cnt：平均化——重叠区被多个anchor的多个采样点覆盖，除以覆盖次数得到平均复响应，避免重叠区幅度被叠加放大
    # 把前面散射累加得到的复数Gabor响应，按每个像素被覆盖的次数取平均，同时避免除零
    I_re = np.where(m, acc_re / np.where(m, cnt, 1.0), 0.0) 
    I_im = np.where(m, acc_im / np.where(m, cnt, 1.0), 0.0)
    mag = np.hypot(I_re, I_im)  # 幅值 = sqrt(I_re^2 + I_im^2) 复响应幅度——年轮强度（环处响应大）
    phi = np.arctan2(I_im, I_re)  # 相位 = arctan(I_im / I_re) 复响应相位——年轮相位（环处相位连续）
    return I_re, I_im, mag, phi


def wrap_angle(a):
    """把角度差折回 (-π, π]（对标量与数组同样适用，无函数调用开销）。"""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def walk_rings(phi, mag, cos_f, sin_f, target=None, valid=None, *,
               step=1.2, max_steps=4000, seed_tol=0.30, seed_grid=12,
               phase_sigma=1.0, proj_max=0.5, drift_steps=25,
               min_len=35.0, coh=None, coh_min=0.35, coh_stop=0.0, period_lo=None,
               mag_pctl=5.0, mag_rel=0.05, gate_tol=None):
    """论文 3.3 的行走法：种子在 I_phi≈π/2 处，沿【相位场朝向场】双向行走。

    论文原文（§3.3）：
        "To detect a growth ring, we seed the algorithm at any point p=(x,y) where
         I_phi(x,y) ≈ π/2, and walk along the local orientation field into both
         positive and negative directions."

    种子处要求 φ≈target；行走只沿朝向场前进（不看 |φ−target|），因此可跨过相位
    被压平的缺口。每步做一次限幅牛顿投影把点拉回 φ=target 等值线。

    2026-11-03 移除：物理尺度门（种子级/曲线级 T_local 门）、单调性门（mono_frac）、
    momentum（方向历史平滑）、gate_tol（|φ−target| 绝对门）、occ 占用走廊种子去重、
    末端去重。gate_tol 仅为向后兼容保留（忽略）。

    2026-11-04 重新引入"环级占用去重"（occupied 掩码）：与 11-03 删掉的"occ 走廊
    种子去重"不同，此处只为保证论文假设"每条环仅被任意种子单向遍历一次"成立——
    网格种子密集、同环会穿过多个单元，首条命中它的种子走完后占用其全部像素，落在
    已占用像素上的后续种子直接跳过，避免同环被多条种子重复计数/重复访问。不做任何
    曲线间形态学闭运算（方向场判据保持不变）。

    返回 (rings, mask)：rings = Nx2 折线列表；mask = 1px 栅格化。
    """
    H, W = phi.shape
    valid = np.asarray(valid, dtype=bool)
    if target is None:
        target = TRACE_TARGET

    # seed_grid 自适应：细环（最小环宽 T=period_lo 小）需更密种子，否则整条漏检。
    # period_lo 由上游给出（= 该图最小环宽，取 period_field 的 p05）；否则用默认 12。
    # 例：T=12 -> grid=6；仅当 T<24 时才会比默认 12 更密。
    if period_lo is not None and period_lo > 0:
        seed_grid = min(seed_grid, int(period_lo // 2))

    phi_s = _wrap_smooth(phi, phase_sigma) if phase_sigma and phase_sigma > 0 else phi

    # 缠绕感知梯度（np.gradient 在 ±π 跳变处会给出 ~2π 的假梯度）
    gx = np.zeros_like(phi_s)
    gy = np.zeros_like(phi_s)
    gx[:, 1:-1] = wrap_angle(phi_s[:, 2:] - phi_s[:, :-2]) * 0.5
    gx[:, 0] = wrap_angle(phi_s[:, 1] - phi_s[:, 0])
    gx[:, -1] = wrap_angle(phi_s[:, -1] - phi_s[:, -2])
    gy[1:-1, :] = wrap_angle(phi_s[2:, :] - phi_s[:-2, :]) * 0.5
    gy[0, :] = wrap_angle(phi_s[1, :] - phi_s[0, :])
    gy[-1, :] = wrap_angle(phi_s[-1, :] - phi_s[-2, :])

    def bil(f, x, y):
        x = min(max(x, 0.0), W - 1.001)
        y = min(max(y, 0.0), H - 1.001)
        x0, y0 = int(x), int(y)
        fx, fy = x - x0, y - y0
        x1, y1 = x0 + 1, y0 + 1
        return (f[y0, x0] * (1 - fx) * (1 - fy) + f[y0, x1] * fx * (1 - fy)
                + f[y1, x0] * (1 - fx) * fy + f[y1, x1] * fx * fy)

    def sd(x, y):
        return wrap_angle(bil(phi_s, x, y) - target)

    vmag = mag[valid]
    # 幅值双门（保留）：分位门 + 相对中位门，噪声区不产生假环的第一道门。
    mag_thr = 0.0
    if vmag.size:
        mag_thr = max(float(np.percentile(vmag, mag_pctl)),
                      float(mag_rel) * float(np.median(vmag)))

    # 相干度门（保留）：未显式给出就从相位场自身估一次；噪声区 coh 低 -> 不播种。
    if coh is None and coh_min > 0:
        try:
            _, _, coh = st_orientation(phi, bandpass=False, return_coh=True)
        except Exception:
            coh = None

    # 种子：网格化 + 相位匹配（论文 "any point where I_phi ≈ π/2"）。
    # 2026-11-03：移除 T_local 物理尺度门（tloc/gloc）。
    ok = ((np.abs(wrap_angle(phi_s - target)) < seed_tol) & valid
          & (mag > 0) & (mag >= mag_thr))
    if coh is not None and coh_min > 0:
        ok &= (coh >= coh_min)
    absdev = np.abs(wrap_angle(phi_s - target))
    seeds = []
    for gy0 in range(BORDER, H - BORDER, seed_grid):
        gy1 = min(gy0 + seed_grid, H - BORDER)
        for gx0 in range(BORDER, W - BORDER, seed_grid):
            gx1 = min(gx0 + seed_grid, W - BORDER)
            sub_ok = ok[gy0:gy1, gx0:gx1]
            if not sub_ok.any():
                continue
            sub = np.where(sub_ok, absdev[gy0:gy1, gx0:gx1], 9.0)
            k = int(np.argmin(sub))
            iy, ix = np.unravel_index(k, sub.shape)
            seeds.append((gx0 + ix, gy0 + iy))
    def trace(x0, y0, sgn):
        """从 (x0,y0) 沿 sgn 方向走；返回 (pts, closed)。"""
        u = bil(cos_f, x0, y0)
        v = bil(sin_f, x0, y0)
        n = float(np.hypot(u, v))
        if n < 1e-6:
            return [], False
        tx, ty = sgn * u / n, sgn * v / n
        pts = []
        x, y = float(x0), float(y0)
        sat = 0
        closed = False
        seen = {}                      # 本曲线已走过的像素 -> 首次到达的步号（自交检测）
        for _ in range(max_steps):
            u = bil(cos_f, x, y)
            v = bil(sin_f, x, y)
            n = float(np.hypot(u, v))
            if n < 1e-6:
                break
            u, v = u / n, v / n
            if u * tx + v * ty < 0.0:          # 无向场的 180° 一致化
                u, v = -u, -v
            dx, dy = u, v                      # 2026-11-03：移除 momentum 方向平滑
            xn, yn = x + step * dx, y + step * dy
            if not (1.0 <= xn < W - 1.0 and 1.0 <= yn < H - 1.0):
                break

            # ---- 等值线投影（限幅）----
            sat_here = False
            for _ in range(2):
                a = bil(gx, xn, yn)
                b = bil(gy, xn, yn)
                d2 = a * a + b * b
                if d2 < 1e-12:
                    break
                r = sd(xn, yn)
                corr = r / d2
                cm = abs(corr) * float(np.sqrt(d2))
                if cm > proj_max:
                    corr *= proj_max / cm
                    sat_here = True
                xn -= corr * a
                yn -= corr * b
                if not (1.0 <= xn < W - 1.0 and 1.0 <= yn < H - 1.0):
                    break
            if not (1.0 <= xn < W - 1.0 and 1.0 <= yn < H - 1.0):
                break

            # ---- 漂移门：连续饱和 = 已离开 target 等值线 ----
            if sat_here and abs(sd(xn, yn)) > 0.6:
                sat += 1
            else:
                sat = 0
            if sat >= drift_steps:
                break

            ix_, iy_ = int(round(xn)), int(round(yn))
            if not valid[iy_, ix_]:
                break
            # 行走中【不】用 coh 中断（弱区正是要跨过去的地方）；coh 只用于种子。
            if coh is not None and coh_stop > 0 and bil(coh, xn, yn) < coh_stop:
                break

            # ---- 闭环 / 自交 ----
            key = (iy_, ix_)
            j0 = seen.get(key)
            if j0 is not None and len(pts) - j0 > 6:
                closed = (xn - x0) ** 2 + (yn - y0) ** 2 <= (3.0 * step) ** 2
                break
            seen.setdefault(key, len(pts))
            pts.append((xn, yn))
            x, y = xn, yn
            tx, ty = dx, dy
        return pts, closed

    rings = []
    mask = np.zeros((H, W), dtype=bool)
    # 已走环占用掩码：保证论文假设"种子在任意点出发，每条环只被走一次"严格成立。
    # 网格种子密集，同一条环会穿过多个网格单元；首条命中它的种子把它走完后，
    # 其全部采样像素被标为 occupied，落在同环上的后续种子直接跳过，避免重复计数。
    occupied = np.zeros((H, W), dtype=bool)
    for x0, y0 in seeds:
        ix0, iy0 = int(round(x0)), int(round(y0))
        if occupied[iy0, ix0]:
            continue   # 本种子落在已走环上 -> 跳过（该环已由更早的种子走过）
        fwd, cf = trace(x0, y0, 1.0)
        if cf:
            pts = [(float(x0), float(y0))] + fwd
        else:
            bwd, _cb = trace(x0, y0, -1.0)
            pts = list(reversed(bwd)) + [(float(x0), float(y0))] + fwd
        if len(pts) * step < min_len:
            continue
        arr = np.asarray(pts, dtype=np.float64)
        # 2026-11-03：移除曲线级物理尺度门 / 单调性门 / 末端去重
        rings.append(arr)
        # 逐【线段】栅格化：step=1.2 时相邻采样点可能跳格，只打点会让掩码断成碎片。
        for k in range(len(arr) - 1):
            x0i = int(round(arr[k][0])); y0i = int(round(arr[k][1]))
            x1i = int(round(arr[k + 1][0])); y1i = int(round(arr[k + 1][1]))
            x0i = min(max(x0i, 0), W - 1); x1i = min(max(x1i, 0), W - 1)
            y0i = min(max(y0i, 0), H - 1); y1i = min(max(y1i, 0), H - 1)
            n = max(abs(x1i - x0i), abs(y1i - y0i))
            if n <= 1:
                mask[y0i, x0i] = True
            else:
                for j in range(n + 1):
                    t = j / float(n)
                    mask[int(round(y0i + (y1i - y0i) * t)),
                         int(round(x0i + (x1i - x0i) * t))] = True
        # 占用标记：把本环采样点（含 3x3 膨胀，闭合 1.2 步采样间隙）标为已走，
        # 防止同环另一处的网格种子再起一条重复曲线（每条环仅被任意种子遍历一次）。
        yy = np.clip(np.round(arr[:, 1]).astype(int), 0, H - 1)
        xx = np.clip(np.round(arr[:, 0]).astype(int), 0, W - 1)
        occupied[yy, xx] = True
        for _dx in (-1, 0, 1):
            for _dy in (-1, 0, 1):
                occupied[np.clip(yy + _dy, 0, H - 1),
                         np.clip(xx + _dx, 0, W - 1)] = True
    return rings, mask


def ring_width_from_phase(phi, across):
    """
    从相位场测量环间距
    中位环间距T像素，沿主导剖面轴测量

    沿主导剖面轴（水平或垂直）取9条相位剖面，
    用ring counter floor((unwrap(φ) - π/2)/2π) 找相位穿越固定水平π/2的位置，相邻穿越间隔即环间距
    汇总后取中位数并做投影校正，得到沿环法向的真实间距T
    ring counter每穿过一次level（mod 2π）递增1，恰好每环一次

    两次失败尝试：
    包裹相位在真穿越点和每次±π包裹处都触发→每环2次事件→得到T/2和T的混合值，中位数偏小
    解缠后up单调增长，穿过level后再也不返回→signbit只触发一次→间隔样本<4→兜底

    剖面是沿着图像的主导轴运行的，因此测得的间距是沿该轴的间距
    真实的环宽，等于测得的间距乘以跨环方向在该轴上的分量
    """
    h, w = phi.shape
    # 法向的x分量更大→法向更偏水平→沿水平方向取剖面测间距
    horiz = abs(across[0]) > abs(across[1])
    # 法向在采样轴上的分量|cos θ|
    comp = abs(across[0]) if horiz else abs(across[1])
    comp = max(comp, 1e-6)


    level = np.pi / 2.0
    steps = []
    # 剖面profile索引沿着采样轴遍历：当为水平方向时，遍历行，否则遍历列
    # 早期的版本在这里把h和w弄反了，导致在处理非正方形图像时发生崩溃，例如论文尺度下的738x750输入图像
    n_axis = h if horiz else w
    # 边距8像素取9条剖面，避开边界（边界相位/方向不可靠）
    for L in np.linspace(8, n_axis - 9, 9).astype(int):
        # horiz == True：取第L行，得到一条水平剖面，沿列方向x轴走
        # horiz == False：取第L列，得到一条垂直剖面，沿行方向y轴走
        prof = phi[L] if horiz else phi[:, L]
        # 把 (-π, π] 的包裹相位解缠成连续序列
        up = np.unwrap(prof)
        # ---- 稳健性修正：环计数器依赖 up 单调 ----
        # 若追踪区相位有局部反向（噪声把φ抖回/环弯曲使直剖面局部沿环走）
        # np.unwrap会忠实跟随真相位，up出现回落
        # ri=floor((up-level)/2π) 随之非单调，diff(ri) 仍非零
        # 于是一次伪前进(或伪回退)也被计成穿越
        # 真实环间距被错误拆分/多计
        # （现有 steps∈[5,120]+keep>0.6·med 过滤只能挡住 <5px 的窄脉冲，挡不住更宽的反向段
        # 在计数前对up做中值滤波：脉冲式回落(<3px)被抹平，而真实穿越是跨越
        # 数十像素的缓变斜坡，中值几乎不改变它，从而恢复ri的单调计数
        up = ndi.median_filter(up, size=7)
        # 固定水平的环穿越点。
        # 在包裹的相位上，符号位会在真实的穿越点以及每一次±π的包裹处触发（每圈发生2次事件）
        # 而在解缠（unwrapped）的相位上，signbit(up - level) 永远只会触发一次
        # 正确的检测器是环计数器 （up增长越过该水平后就不再返回）
        # floor((up - level) / 2pi)：它恰好在该水平level（模 2pi）
        # 每次穿越处递增即每圈递增一次
        ri = np.floor((up - level) / (2.0 * np.pi))
        zc = np.nonzero(np.diff(ri))[0] # ri变化的位置 = 穿越点索引
        if len(zc) >= 2:
            # 至少2次穿越才有1个间隔，否则跳过该剖面
            steps.extend(np.diff(zc).tolist())
    steps = np.asarray(steps, dtype=float)
    steps = steps[(steps >= 5) & (steps <= 120)]
    if len(steps) < 4:
        return 26.0
    med = float(np.median(steps))
    # 过滤掉明显小于中位数的间隔
    keep = steps[steps > 0.6 * med]
    # 投影校正
    return float(np.median(keep) if len(keep) else med) * comp


def _endpoint_field_tangent(cos_t, sin_t, p):
    """在像素 p=(x,y) 处取朝向场切向（自由向量 / 无符号）。越界或场缺失返回 None。"""
    if cos_t is None or sin_t is None:
        raise RuntimeError("方向场缺失，无法计算切向。请提供 cos_t/sin_t。")
    x, y = int(round(float(p[0]))), int(round(float(p[1])))
    H, W = cos_t.shape
    if 0 <= y < H and 0 <= x < W:
        return np.array([float(cos_t[y, x]), float(sin_t[y, x])], dtype=np.float64)
    return None


def _continuation_ok(ta, tb, cont_cos=BRIDGE_CONT_COS):
    """方向场判据（论文忠实，§3.3 方向场 + 几何连续性）：

    同一环上相邻点切向应连续；若两条曲线在接缝处方向近似【反向平行】
    （|cos|≈1），即为同一条年轮被截断的几何证据。

    用 |cos| 而非 sign(cos)：行走可能以相反 sense 经过同一环，故接缝处两端
    自由向量可能反向平行——论文明确把"近似反向平行"视为续接证据。
    返回 |cos(ta, tb)| >= cont_cos。ta/tb 为无符号切向（朝向场或曲线几何）。
    """
    na = np.hypot(ta[0], ta[1]) + 1e-12
    nb = np.hypot(tb[0], tb[1]) + 1e-12
    return abs(float(np.dot(ta, tb)) / (na * nb)) >= cont_cos


def _seg_point_dist(p, a, b):
    """点（或点集）到线段 [a,b] 的最短距离（投影参数夹在 [0,1] 内）。

    向量化实现：投影与距离一次性对全部点做数组运算，替代逐点 Python 循环。
    接口保持向后兼容——
      * p 形状 (2,)   -> 返回 float（标量入、标量出，与原实现完全一致）；
      * p 形状 (N,2) -> 返回 (N,) 数组（批量入、批量出），供走廊守卫一次算完整条曲线。
    """
    p = np.asarray(p, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ab = b - a
    L2 = float(ab[0] * ab[0] + ab[1] * ab[1]) + 1e-12
    scalar = (p.ndim == 1)
    pts = p.reshape(1, 2) if scalar else p
    # t = ((p-a)·ab)/|ab|^2，夹到 [0,1] 后投影点 = a + t*ab。
    # 注意：这里刻意用逐元素乘加而不用 `@`（矩阵乘走 BLAS，本机 numpy 2.5.2 在
    # (N,2)@(2,) 上会原生崩溃，无 traceback）；逐元素写法等价且更快。
    t = np.clip(((pts[:, 0] - a[0]) * ab[0] +
                 (pts[:, 1] - a[1]) * ab[1]) / L2, 0.0, 1.0)
    dx = pts[:, 0] - (a[0] + t * ab[0])
    dy = pts[:, 1] - (a[1] + t * ab[1])
    d = np.sqrt(dx * dx + dy * dy)
    return float(d[0]) if scalar else d


def _polyline_crosses_segment(curve, pa, pb):
    """曲线是否【穿过】线段 pa→pb（折线与线段真相交）。

    这是比"端点落入走廊"更强的跨环信号：跨环曲线常从接缝中间横向穿过，而它的
    两个端点都远在走廊之外，端点检查完全看不见（密采样曲线通常会被"全点带检查"
    兜住，但两点弦 / 抽稀后的粗折线必须靠本函数才能识别）。年轮同环续接的两半只会
    "对着接近"，不会有一条别的曲线横切过接缝，故相交即判为跨环。

    对曲线的每条边做线段-线段相交，全部向量化：
      p + t·r = q + u·s，r=pb-pa，s=q2-q1；
      t = cross(q-p, s)/cross(r, s)、u = cross(q-p, r)/cross(r, s)，
      0<=t,u<=1 即相交。两边平行(cross≈0)时跳过——共线/平行贴近由走廊带宽检查负责。
    """
    c = np.asarray(curve, dtype=np.float64)
    if len(c) < 2:
        return False
    q1 = c[:-1]
    q2 = c[1:]
    r = np.asarray(pb, dtype=np.float64) - np.asarray(pa, dtype=np.float64)
    s = q2 - q1
    denom = r[0] * s[:, 1] - r[1] * s[:, 0]
    ok = np.abs(denom) > 1e-9
    if not np.any(ok):
        return False
    qp = q1 - np.asarray(pa, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / denom
        u = (qp[:, 0] * r[1] - qp[:, 1] * r[0]) / denom
    hit = ok & (t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0)
    return bool(np.any(hit))


def _corridor_clear(pa, pb, others, band=CORRIDOR_BAND, d=None,
                    full_dist=CORRIDOR_FULL_DIST):
    """走廊守卫：连接 pa↔pb 的线段沿线若有【其他曲线】挡路，即为跨环候选，拒绝桥接。

    others 的显式语义（调用方必须保证，见 merge_fragments）：
      others 严格不包含 pa/pb 所在的曲线——即不含正在拼接的 a（及其所有已并入
      的片段）与 b 本身。否则自身端点必然落在走廊内，守卫会恒返回 False。

    距离判定策略（性能 ↔ 精度）：
      * 任何 d：只查所有 other 曲线的两个端点（一次批量点-线段距离，最快）；
      * d > full_dist(20px)：升级为遍历 other 曲线的【全部点】，并额外启用
        "曲线穿过"检测（_polyline_crosses_segment）——远距离桥接风险最高，
        必须保证接缝不被任何其他环横切，宁严勿松。

    返回 True 表示走廊干净（允许桥接）。
    """
    pa = np.asarray(pa, dtype=np.float64)
    pb = np.asarray(pb, dtype=np.float64)
    if not others:
        return True
    if d is None:
        d = float(np.hypot(*(pb - pa)))

    # --- 第一档：端点检查（所有 d 都做；批量成 (M,2) 一次算完）---
    ends = [np.asarray(c, dtype=np.float64)[[0, -1]] for c in others if len(c)]
    if ends:
        if float(np.min(_seg_point_dist(np.vstack(ends), pa, pb))) < band:
            return False

    if d <= full_dist:
        return True     # 近距离到此为止：端点即够，省掉全点扫描

    # --- 第二档：远距离遍历全点 + 曲线穿过检测 ---
    for c in others:
        c = np.asarray(c, dtype=np.float64)
        if len(c) == 0:
            continue
        if float(np.min(_seg_point_dist(c, pa, pb))) < band:
            return False
        if _polyline_crosses_segment(c, pa, pb):
            return False
    return True


def merge_fragments(curves, shape=None, cos_t=None, sin_t=None,
                   fade_dist=FADE_DIST, cont_cos=BRIDGE_CONT_COS,
                   corridor_band=CORRIDOR_BAND):
    """曲线级桥接（论文 §3.3 方向场判据，唯一桥接方案）：把同一环被截断的相邻
    片段拼接——忠实于论文，保留方向场判据，仅放宽距离限制，绝不以形态学闭运算
    整体替换方向场判据。

    桥接规则：
      * 命中上限 = fade_dist（40px）：接缝两端点距离 <= fade_dist 才考虑拼接。
      * 【任何】拼接都必须先过 _continuation_ok（切向连续性门，|cos|>=cont_cos）：
        同一环相邻点切向应连续，接缝处近似反向平行即"同环被截断"的几何证据
        （行走可能以相反 sense 经过同一环，故用 |cos| 而非 sign）。
      * 当 d 落在 (MERGE_DIST_BASE, fade_dist] 的大间距区间时，额外要求连接两点的
        线段走廊（半宽 corridor_band）内【没有其他曲线挡路】，防止把"恰好
        平行且靠近"的异环端点误接（同心环天然平行，纯距离门无法区分，走廊守卫
        专门堵这种跨环情形）。走廊守卫的距离策略见 _corridor_clear：d<=20px 只查
        端点（提速）；d>20px 遍历全点，并启用"曲线穿过"检测（其他曲线横切接缝是
        最强的跨环信号）。基础门内的紧邻对直接合。

    返回拼接后的曲线列表（顺序/形状可能与输入不同）。
    """
    if not curves:
        return []
    # 论文 §3.3 的方向场判据是【唯一】桥接依据；缺场直接报错，绝不用曲线几何
    # 切向回退（2026-11-05 用户明确要求：不允许几何回退）。
    if cos_t is None or sin_t is None:
        raise RuntimeError(
            "merge_fragments: cos_t/sin_t are required (paper Sec 3.3 direction-field "
            "criterion); geometric-tangent fallback is not allowed.")
    cur = [np.asarray(c, dtype=np.float64) for c in curves]
    # 命中上限：fade_dist（唯一方案）。基础门 MERGE_DIST_BASE 仅用于决定大间距桥接
    # 是否叠加走廊守卫。
    base_dist = float(fade_dist)
    changed = True
    while changed:
        changed = False
        out, used = [], set()
        for i, a0 in enumerate(cur):
            if i in used:
                continue
            a = a0.copy()
            used.add(i)
            grew = True
            while grew:
                grew = False
                for j, b in enumerate(cur):
                    if j in used:
                        continue
                    hit = None
                    for ia, end_a in ((0, a[0]), (-1, a[-1])):
                        for ib, end_b in ((0, b[0]), (-1, b[-1])):
                            d = float(np.hypot(*(end_a - end_b)))
                            if d <= base_dist:
                                hit = (ia, ib, d)
                                break
                        if hit:
                            break
                    if not hit:
                        continue
                    ia, ib, d = hit
                    # 方向场判据（论文，任何拼接都必须通过）
                    ta = _endpoint_field_tangent(cos_t, sin_t, a[ia])
                    if ta is None:
                        raise RuntimeError("方向场缺失，无法桥接。请提供 cos_t/sin_t 或使用曲线几何切向回退。")
                    tb = _endpoint_field_tangent(cos_t, sin_t, b[ib])
                    if tb is None:
                        raise RuntimeError("方向场缺失，无法桥接。请提供 cos_t/sin_t 或使用曲线几何切向回退。")
                    if not _continuation_ok(ta, tb, cont_cos):
                        continue
                    # 大间距桥接需走廊内无其他曲线挡路（防跨环）
                    if d > MERGE_DIST_BASE:
                        # others 的显式语义：严格不包含 pa/pb 所在的曲线。
                        #   used ⊇ {i} ∪ a 已并入的所有片段（a 的全部成员），再排除
                        #   j（即 b 本身），故 others 只会是"与本次拼接无关的其他环"。
                        others = [cur[k] for k in range(len(cur))
                                  if k != j and k not in used]
                        if not _corridor_clear(a[ia], b[ib], others, corridor_band,
                                               d=d):
                            continue
                    # 让 b 的匹配端贴到 a 的匹配端，保持曲线连续
                    b_ordered = b if ib == 0 else b[::-1]
                    if ia == 0:
                        a = np.vstack([b_ordered[::-1], a])
                    else:
                        a = np.vstack([a, b_ordered])
                    used.add(j)
                    grew = changed = True
                    break   # a 变了，重扫（走廊守卫用的 others 在下一轮重算）
            out.append(a)    # 生长结束，把累积好的曲线写进本轮结果
        cur = out
    return cur


def finalize_curves(curves, shape, cos_t=None, sin_t=None):
    """原始曲线 -> 交付曲线：拼接断裂片段 → 去短碎片。

    桥接采用唯一方案（见 merge_fragments）：论文 §3.3 方向场判据 + 放宽距离 +
    走廊守卫。cos_t/sin_t 为朝向场（缺省时回退到曲线几何切向，仍是同一方向信息）。
    """
    merged = merge_fragments(list(curves), shape, cos_t=cos_t, sin_t=sin_t)
    n_merged = len(merged)
    kept = [c for c in merged if len(c) >= MIN_RING_LEN]
    return filter_by_extent(kept, shape), n_merged


BOARD_BORDER_MARGIN = 1.0   # px：第 5 步合法曲线不得触及最外一圈像素


def _inside_curve_mask(c, W, H):
    """逐点判定是否落在画幅闭区间内（坐标必须有限）。"""
    x = c[:, 0]
    y = c[:, 1]
    return (np.isfinite(x) & np.isfinite(y) &
            (x >= 0.0) & (x <= W - 1.0) &
            (y >= 0.0) & (y <= H - 1.0))


def _split_inside_runs(c, ok):
    """按【连续界内段】切分曲线，不插值、不把出界点 clip 到边界（不造假点）。"""
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1) + 1
    return [c[s] for s in np.split(idx, cuts) if len(s) >= 2]


def filter_by_extent(curves, shape):
    """交付曲线过滤：去短碎片 + 边界/越界过滤（2026-11-05 补齐）。

    shape = (W, H)，与 finalize_curves / deliver_rings_rescue 的现有调用一致
    （注意 mask_from_curves 用的是 (H, W)，两者约定不同，勿混）。

    范围边界规则：合法范围为闭区间 [0, W-1] x [0, H-1]，且坐标必须有限。
      * 合法曲线（全部点在界内、>=2 点）  -> 原样保留（逐位不变，既有行为不变）；
      * 部分出界（含 NaN/Inf 点）        -> 按连续界内段切分，每段 >=2 点才保留；
      * 完全出界 / 全非有限 / <2 点      -> 丢弃；
      * 贴边（点恰在 x=0 / W-1 / y=0 / H-1）在本函数内算【界内】，仍然保留 ——
        它们是有效检测结果，要进掩码与评分；只是不得作为第 5 步输入，由
        legal_curves_for_board() 单独排除。

    返回格式不变：list[np.ndarray(float64, (N,2))]。
    """
    W, H = float(shape[0]), float(shape[1])
    out = []
    for c in curves:
        c = np.asarray(c, dtype=np.float64)
        if c.ndim != 2 or c.shape[1] != 2 or len(c) < 2:
            continue
        ok = _inside_curve_mask(c, W, H)
        if ok.all():
            out.append(c)                      # 全界内：原样，逐位不变
        elif ok.any():
            out.extend(_split_inside_runs(c, ok))   # 部分出界：只留界内连续段
        # 完全出界：丢弃
    return out


def legal_curves_for_board(curves, shape, margin=BOARD_BORDER_MARGIN):
    """第 5 步（Sec 3.4 树心 / 环间距估计）唯一合法输入集合。

    在 filter_by_extent 之上再排除【贴边】曲线：任一点落在最外一圈
    (x < margin / x > W-1-margin / y < margin / y > H-1-margin) 即视为被画幅
    截断的弧，其平均半径不能代表完整一环，而 curve_radii -> build_ring_ladder
    的前提正是"每环一条、半径可测"。因此整条排除，不参与树心/环间距估计。
    返回格式与 filter_by_extent 相同（list[np.ndarray]），可直接喂给
    bp.find_tree_center / brute_force_scale / fit_offset_profile。
    """
    W, H = float(shape[0]), float(shape[1])
    out = []
    for c in filter_by_extent(curves, shape):
        x, y = c[:, 0], c[:, 1]
        if (np.all(x >= margin) and np.all(x <= W - 1 - margin) and
                np.all(y >= margin) and np.all(y <= H - 1 - margin)):
            out.append(c)
    return out


def border_filter_stats(curves, shape, margin=BOARD_BORDER_MARGIN):
    """四类曲线计数（日志 + 单测用），不改动任何曲线。"""
    W, H = float(shape[0]), float(shape[1])
    st = dict(n_input=0, n_legal=0, n_edge=0, n_partial_out=0,
              n_fully_out=0, n_short_or_malformed=0, n_board_input=0)
    for raw in curves:
        st["n_input"] += 1
        c = np.asarray(raw, dtype=np.float64)
        if c.ndim != 2 or c.shape[1] != 2 or len(c) < 2:
            st["n_short_or_malformed"] += 1
            continue
        ok = _inside_curve_mask(c, W, H)
        if not ok.any():
            st["n_fully_out"] += 1
            continue
        if not ok.all():
            st["n_partial_out"] += 1
            continue
        x, y = c[:, 0], c[:, 1]
        if (x.min() < margin or x.max() > W - 1 - margin or
                y.min() < margin or y.max() > H - 1 - margin):
            st["n_edge"] += 1
        else:
            st["n_legal"] += 1
    st["n_board_input"] = len(legal_curves_for_board(curves, shape, margin))
    return st


def _wrap_smooth(phi, sigma):
    """缠绕安全的相位平滑：对 e^{iφ} 做高斯平滑后再取角。

    不能直接对 φ 做高斯：在 ±π 处会把 -π 与 +π 平均成 0，凭空造出一条
    "零相位带"。走复指数（单位圆上平均）才是正确的圆统计平滑。
    """
    if sigma is None or sigma <= 0:
        return phi
    return np.angle(ndi.gaussian_filter(np.exp(1j * phi), sigma=float(sigma)))


def mask_from_curves(curves, shape, step=0.5):
    """把有序折线按【几何】栅格化成 bool 掩码（唯一实现，2026-11-05 修订）。

    旧版只标记采样点、不连接相邻点：merge_fragments 的方向场桥接（两段共线
    端点之间 <= FADE_DIST 的接缝）在掩码上是一条空洞 —— 交付曲线连续、掩码
    不连续，"曲线 == 渲染 == 掩码" 逐位一致被破坏；而补这个洞只能靠形态学
    闭运算，闭运算又会无差别粘合走廊守卫刚拒绝的平行异环。

    现在沿相邻点以 step(默认 0.5px) 线性插值后落栅格：
      * 长接缝按其真实几何连续表达，不再需要任何形态学操作；
      * 只引入相邻采样点连线上的点，不产生曲线之外的点；
      * 曲线本身保持亚像素 float（不取整），掩码只是它的栅格化像；
      * 越界点已被 filter_by_extent 裁掉，这里 clip 仅防御浮点边界误差。
    注意 shape = (H, W)（与 filter_by_extent 的 (W, H) 约定不同）。
    """
    m = np.zeros(shape, dtype=bool)
    h, w = shape
    for c in curves:
        c = np.asarray(c, dtype=np.float64)
        if len(c) == 0:
            continue
        if len(c) == 1:
            m[int(np.clip(round(c[0, 1]), 0, h - 1)),
              int(np.clip(round(c[0, 0]), 0, w - 1))] = True
            continue
        for k in range(len(c) - 1):
            x0, y0 = c[k, 0], c[k, 1]
            x1, y1 = c[k + 1, 0], c[k + 1, 1]
            n = int(max(1, np.ceil(float(np.hypot(x1 - x0, y1 - y0)) / step)))
            xs = np.linspace(x0, x1, n + 1)
            ys = np.linspace(y0, y1, n + 1)
            xi = np.clip(np.round(xs).astype(np.int64), 0, w - 1)
            yi = np.clip(np.round(ys).astype(np.int64), 0, h - 1)
            m[yi, xi] = True
    return m


def deliver_rings_rescue(phi, mag, target, valid=None, cos_t=None, sin_t=None,
                         method="auto", sigma=None, level=None, conf_pctl=None,
                         pith_hint=None, close_iters=None, coh=None, period_lo=None):
    """交付链唯一事实来源（2026-11-05 重构）。

    链路：detect_rings(walk, 亚像素) -> finalize_curves(方向场桥接 + 边界过滤)
          -> 直接用这条亚像素曲线按几何栅格化掩码。

    已删除的两步及原因：
      * 形态学闭运算：3x3 膨胀再腐蚀是无差别连接，会把 corridor 守卫刚拒绝的
        平行异环粘回来 —— 守卫只在 merge_fragments 的接缝判据里生效，闭运算
        完全 bypass 它。
      * 从掩码重提取曲线（骨架化 + 贪心最近邻 + 整数化）：丢掉行走的亚像素
        精度，且在环闭合/分叉处贪心会走错分支；骨架化失败时旧代码静默回退到
        原掩码，造成质量断崖。现在曲线就是交付物，掩码只是它的栅格化像，
        二者逐位自洽（mask == mask_from_curves(curves)）。

    close_iters / pith_hint 仅为向后兼容保留：close_iters 非 0 时打印一次废弃
    警告并忽略（不再有任何形态学介入）。
    """
    if close_iters not in (None, 0):
        print("[deliver] --ring-close is deprecated and ignored: morphological "
              "closing removed 2026-11-05 (it would glue parallel rings that the "
              "corridor guard just rejected).")
    H, W = phi.shape
    if cos_t is None or sin_t is None:
        # merge_fragments 强制方向场（论文 §3.3），不允许几何回退；缺省时用
        # 与 detect_rings 相同的结构张量一次性估出，保证两条路径同一份场。
        ex, ey = st_orientation(phi)
        cos_t, sin_t = resolve_sign(ex, ey)
    rings, _, _m = detect_rings(phi, mag, target, valid=valid, cos_t=cos_t,
                                sin_t=sin_t, method=method, sigma=sigma,
                                level=level, conf_pctl=conf_pctl,
                                coh=coh, period_lo=period_lo)
    curves, _n_merged = finalize_curves(rings, (W, H), cos_t=cos_t, sin_t=sin_t)
    curves = [np.asarray(r, dtype=np.float64) for r in curves]
    return curves, mask_from_curves(curves, (H, W)), "walk+merge"


def detect_rings(phi, mag, target, valid=None, cos_t=None, sin_t=None,
                 coh=None, period_lo=None, **_compat):
    """年轮检测总入口：只保留论文 3.3 的行走法（walk_rings）。

    等相位等值线（iso）主检测已于 2026-11-03 删除。`method` / sigma / level /
    conf_pctl 等仅为向后兼容，由 **_compat 吞掉，不再使用。

    cos_t/sin_t 为朝向场；缺省时由 phi 用 st_orientation(return_coh=True) 一次性
    估出 (cos, sin, coh)：cos/sin 交 resolve_sign 展平符号，coh 直接下传 walk_rings，
    避免 detect_rings 与 walk_rings 各自重算 st_orientation（性能重复计算）。
    period_lo 为该图最小环宽 T（px），用于 walk_rings 自适应 seed_grid，避免细环漏种子。

    返回 (curves, mask, "walk-contour")
    """
    if valid is None:
        raise RuntimeError("no valid mask")
    if cos_t is None or sin_t is None:
        ex, ey, coh = st_orientation(phi, return_coh=True)
        cos_t, sin_t = resolve_sign(ex, ey)
    elif coh is None:
        # cos_t/sin_t 由上游提供：仍用同一份 phi 估一次 coh（只此一次，复用给 walk_rings）
        _, _, coh = st_orientation(phi, return_coh=True)
    curves, walk_mask = walk_rings(phi, mag, cos_t, sin_t, target=target,
                                   valid=valid, coh=coh, period_lo=period_lo)
    return curves, walk_mask, "walk-contour"


def score_ann_table1(mask, ann_path, tol=3.0, space="work"):
    """按论文 Table 1 (§4.3) 口径给检出掩码打分 —— 本流水线唯一的评测口径。

    旧的 `eval_vs_ann`（把 ann 二值化 + 检出掩码块或降采样到 256 + 3px）已删除：
    那等价于约 8.8px@750，比论文宽松约 3 倍，且丢掉了"每环一个点"的定义。

    现在的口径（实现见 eval_table1.evaluate_mask）：
      * GT = ann 里的整数年份标签（每环一个唯一整数）；
      * 论文口径 sens = 每环取代表点、该点到最近检出像素 < tol 即匹配；
      * 另给 sen@8pts / sen@all 两个更严变体（GT 是整条环，单点太任意）；
      * pre = 命中任一 GT 像素的检出连通分量 / 连通分量总数。

    返回 dict，含 sens / prec（供 npz 与下游沿用）以及完整分项。
    """
    import eval_table1 as _et1          # 延迟导入：_et1 反向依赖本模块
    r = _et1.evaluate_mask(mask, ann_path, tol=tol, space=space)
    out = dict(r)
    out["sens"] = r["sens1"]            # 论文口径（每环 1 点）
    out["prec"] = r["prec_comp"]
    out["n_ann"] = r["n_gt"]            # 标注(GT)环数，供末尾 ANN 汇总打印
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ann", default=None, help="manual ann mask (2D GT)")
    ap.add_argument("--p", type=int, default=80)
    ap.add_argument("--q", type=int, default=80)
    ap.add_argument("--no-resize", action="store_true",
                    help="跳过降采样，保持原生分辨率（默认降到论文 750x735；"
                         "仅供对比/调试，正式复现不要开）")
    ap.add_argument("--gabor-bandpass", action="store_true", default=False,
                    help="对 Gabor 输入做年轮尺度带通(bandpass_ring, period_lo=12–120px)。"
                         "默认 OFF：直接喂高通原图，维持 Gabor 原始图。实现保留，需要时开启。")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cuda", "cpu"],
                    help="compute device for the curved-Gabor accumulation. "
                         "auto (default) = GPU when torch sees one (remote "
                         "nodes have 4090/3090), else CPU. The GPU path is "
                         "numerically equivalent to the CPU reference "
                         "(float32 rounding); patch sampling, the batched FFT "
                         "correlation and the scatter-add are the three "
                         "hotspots (79%%/18%%/1%% of runtime at 750px).")
    ap.add_argument("--force", action="store_true",
                    help="overwrite an existing --out npz even if present "
                         "(the run scripts normally skip when the npz exists; "
                         "use this to rebuild a stale/garbage init field).")
    ap.add_argument("--on-fail", choices=["raise", "skip"], default="raise",
                    help="板材定位（树心搜索）失败时：raise（拒绝写出损坏 npz，"
                         "默认，与旧退化守卫语义一致）或 skip（跳过该样本）。")
    ap.add_argument("--qc", choices=["warn", "raise"], default="warn",
                    help="几何自检（resid_med/T、树心是否出图）不通过时："
                         "warn=照常写盘但 qc_ok=False（默认）；"
                         "raise=拒绝写 npz，直接报错。")
    # 2026-11-07: --phase-refine 已删除。论文 Sec 3.4 只允许在初值邻域内
    # brute-force 搜索，没有“用整幅相位圆相干度重拟合 pith/T”这一步。
    ap.add_argument("--ring-method", choices=["auto", "iso", "walk"],
                    default="auto",
                    help="年轮检测路径：只保留 walk（论文 3.3 行走法，沿朝向场双向追踪，"
                         "可跨过相位被压平的缺口）。auto/iso 为兼容别名，均走 walk；"
                         "等相位等值线 iso 主检测已删除。")
    ap.add_argument("--ring-rescue", type=int, default=int(RING_RESCUE),
                    help="1(默认)=交付链走 deliver_rings_rescue；"
                         "0=仅 base+finalize 后直接交付")
    ap.add_argument("--ring-close", type=int, default=RING_CLOSE_ITERS,
                    help="[deprecated] 形态学闭运算已删除（2026-11-05），该参数被忽略")
    # [legacy 兼容] iso 等值线主检测删除后，这三个参数仅透传给 deliver_rings_rescue /
    # detect_rings，被 **_compat 吞掉，不参与任何复现逻辑。保留 CLI 定义是为了与
    # eval_table1.py / render_figs.py 三方对齐（main 仍读取 a.ring_sigma 等属性）。
    ap.add_argument("--ring-sigma", type=float, default=None)
    ap.add_argument("--ring-level", type=float, default=None)
    ap.add_argument("--ring-conf", type=float, default=None)
    ap.add_argument("--ring-target", type=float, default=None, metavar="RAD",
                    help="追踪的相位层级（弧度）。默认 None = TRACE_TARGET = +pi/2，即论文的"
                         "'负零交叉'（Gabor 信号的过零点，落在早材中部，距晚材带中心 T/4）。"
                         "实测本数据集的人工标注压在晚材带中心(phi=pi)，若要与该标注对齐可传"
                         " --ring-target 3.14159（=pi）。")
    a = ap.parse_args()

    out_npz = a.out + ".npz"
    if os.path.exists(out_npz) and not a.force:
        print(f"[{os.path.basename(a.img)}] {out_npz} exists -- skip "
              f"(use --force to rebuild a stale/garbage init field)")
        return
    
    # 只能用于外观照片，不能用于标注图
    pil = Image.open(a.img).convert("L")
    # --- 输入尺度：降采样到论文分辨率 750x735（W×H）---
    # 论文 Sec 4 与常量注释（"p=q=80 on 750x735"）一致：750x735 是论文的目标尺度，
    # 使 161×161 patch 覆盖的物理范围与论文相同，近髓心细环落到 12–120px 可测带。
    # 下游 phase_c 直接复用本函数写进 npz 的 J，故只需在此降采样一次（全链一致）。
    if not a.no_resize and pil.size != (PAPER_W, PAPER_H):
        pil = pil.resize((PAPER_W, PAPER_H), Image.LANCZOS)
    img = np.array(pil).astype(np.float64)
    if img.max() > 1.5:
        img = img / 255.0
    h, w = img.shape
    print(f"[{os.path.basename(a.img)}] {w}x{h} "
          f"(resized to paper {PAPER_W}x{PAPER_H})")

    if a.device == "cpu" or not _HAS_TORCH:
        print("[device] cpu (reference numpy/scipy path)")
    elif torch.cuda.is_available():
        print(f"[device] cuda:0 ({torch.cuda.get_device_name(0)}) "
              f"-- GPU accumulation")
    else:
        print("[device] WARNING: --device auto but torch sees no CUDA; "
              "the accumulation will fall back to CPU only if you re-run "
              "with --device cpu (auto would raise).")

    """
    方向场: 在一个去灰度图像的结构张量
    论文原方法（平均梯度+旋转90度）在细环上会因正负抵消而失效。
    改用结构张量：利用梯度平方得到符号稳定的切线方向。
    先用高通滤波消除低频阴影偏差；再用resolve_sign将残余的±180度
    符号统一为全局唯一方向（切向切割下环法向场无缠绕）
    """
    # 去掉大尺度亮度变化（光照不均、整体明暗梯度）只留细纹理、年轮边缘等高频结构
    hp = img - ndi.gaussian_filter(img, HP_SIGMA)

    # Gabor 输入预处理：bandpass_ring实现删除，但默认不接入主链（--gabor-bandpass 开启）。
    # 原因：其高频截止 period_lo=22 会衰减近髓心 15–20px 环，而逐 patch 数峰兜底已能区分
    # 环/噪声，故暂不采用带通设计，直接喂高通原图（维持 Gabor 原始图）。
    # 注意：方向场本身也只在 st_orientation 的消融开关里才可能带通（默认 False），不参与带通。
    img_bp = hp
    # cos_t sin_t 决定每个位置朝哪个方向采样（该点年轮切向的 x/y 分量）
    cos_t, sin_t = resolve_sign(*st_orientation(hp))
    
    # 论文 Sec 3.2：围绕【每个】像素计算一个弯曲区域（stride=1，逐像素锚点）。
    # 不再使用 stride_anchors 子采样——原生分辨率下逐像素累加，完全忠实于论文描述。
    gy, gx = np.mgrid[0:h, 0:w]
    anchors = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)

    # 带通图像 img_bp 已在上方算好（方向场与 Gabor 共用同一份，见该处注释）。

    # ---- 论文 3.2 逐 patch 频率（数峰）：Gabor 频率的【唯一】来源 ----
    # 论文原意：patch 对齐朝向后年轮水平 -> "estimate the local ring-frequency of a
    # patch from the number of peaks it contains" -> 用该 f 生成该 patch 的核。
    # 已删除的两条旧路径（2026-11-02，均实测导致相位场退化，勿回退）：
    #   ① 全局单频 freq0（方位平均功率谱峰）：宽谱样本（H11A 谱峰 43/50/60/75/100px
    #      并存）必选错其中一个 -> 核包络与局部周期失配 -> 正交分量塌陷 -> 相位
    #      退化成二值锯齿/闭合细胞块（H11A、H01D 弱区实测）。
    #   ② 局部 ACF 周期场（estimate_local_period_field）：窗内自相关存在倍周期歧义
    #      （P 与 2P 处峰同高），argmax 锁到 2P -> 周期系统性高估 40%（H01D 73.6 vs
    #      55.7px），且解缠/有效对加权后仍不稳（预注册 A/B 未过门槛）。
    # 现在只有一条路径：弯曲 patch 内数峰 -> 逐锚点 f -> σ_x=0.25/f 连续自适应。
    # 仍是【单次累积、单核族、参数随空间连续变化】，满足相位场几何一致性
    # （相干圆拟合的前提），不做任何"两遍不同核宽混拼"。
    period_field = estimate_patch_freq_field(img_bp, cos_t, sin_t, a.p, a.q,
                                             device=a.device)
    _pf = period_field[BORDER:-BORDER, BORDER:-BORDER]
    print(f"  patch period field (paper 3.2 peak count): median={np.median(_pf):.1f}px "
          f"p05={np.percentile(_pf, 5):.1f} p95={np.percentile(_pf, 95):.1f}")
    period_lo = float(np.percentile(_pf, 5))   # 最小环宽 T（p05 稳健），用于 walk_rings 自适应 seed_grid
    freqs_field = 1.0 / np.clip(period_field, RING_PERIOD_LO, RING_PERIOD_HI)
    """
    完整的2D复数Gabor，在所有弯曲图块curved patches上逐像素累加
    论文第3.2节：围绕图像中的每个点计算一个弯曲区域
    以及将所有图块得到的信号P'累加 -> 得到I_f
    stride=1 => 每个图像像素都是一个锚点，完全符合论文的描述
    图块是一个顺应局部曲率的2p x 2q像素化区域，步长为1像素
    这是一个计算量巨大但完全忠实于论文的设置
    本实现固定 stride=1（逐像素锚点），不再提供 --stride 子采样开关
    """
    I_re, I_im, mag, phi = curved_gabor_accumulate(
        img_bp, cos_t, sin_t, anchors, a.p, a.q, chunk=256,
        sig_y=SIGMA_ALONG, device=a.device, freqs_field=freqs_field)
    # 未观测（cnt==0）的像素被curved_gabor_accumulate内部的np.where(m, acc/cnt, 0)归一化操作精确固定为0，
    # 因此此时这些位置的mag（幅值）严格为0
    # 下方的Gaussian平滑是对这个0填充场进行的真实卷积，所以它会把真实的年轮相位值渗入到那些0像素中使其变为非零
    # 从而在已观测/未观测的边界处滋生出幻影年轮（phantom rings）
    # 将虚假的d_init（下游形变场构建，现由 board_place_paper 接管）输入到幅度门控条件中，并污染已保存的J_phi/J_mag
    # 在模糊之前捕获已观测掩码，并在之后重新应用它，使未观测像素保持未观测状态
    # 当每个像素都被观测到时即当前stride=1+钳制目标设置valid全为True
    # 这个重新掩码操作是一个空操作，所以现有结果的每一位都保持不变
    valid = mag > 0
    I_re = ndi.gaussian_filter(I_re, 1.0)
    I_im = ndi.gaussian_filter(I_im, 1.0)
    # 用平滑后的实部/虚部重新计算幅度mag与相位phi
    mag = np.hypot(I_re, I_im)
    phi = np.arctan2(I_im, I_re)
    I_re = np.where(valid, I_re, 0.0)   # 与 mag/phi 同一语义
    I_im = np.where(valid, I_im, 0.0)
    mag = np.where(valid, mag, 0.0)
    phi = np.where(valid, phi, 0.0)
    # 相位 = 论文式(2)-(4)的原始相位，不再施加任何常量偏移。
    # 环边界即 I_phi=+π/2（负零交叉），暗线中心（峰谷）在 I_phi=π，亮线中心在 0。
    # 自检：一个良好的带通（滤波器）具有真正的正交（虚部）分量
    # 退化的（中心-环绕）核会使得|I_im|/|I_re|~0（即表现为二值相位）
    # 用来快速判断累积出的相位场是正常的带通响应还是退化的二值响应
    # 选取高幅度像素
    _hi = mag > np.percentile(mag, 80)
    _ratio = float(np.median(np.abs(I_im[_hi]) / (np.abs(I_re[_hi]) + 1e-9)))
    print(f"  phase-field quality |I_im|/|I_re| (hi-mag) = {_ratio:.3f} "
          f"(~0 => binary/degenerate; >=0.1 => proper bandpass)")

    """
    从相位图像PHASE image中获取最终的局部方向场（论文第3.2节最后一段）：
    结构张量 + 全局符号展平统一
    由于同样的半环符号翻转原因，字面意义上的梯度平均法在相位图像上会发生抵消
    局部相位场phi出发，估计出整幅图像的一个全局切向方向(tx, ty)和对应的法向across
    全局符号不再由across[0]>=0 钉死；符号约定见下方across处说明，符合论文 3.6/4.3
    """
    # 一次估出 (cos, sin, coh)：cos/sin 交 resolve_sign 展平符号；coh 直接下传
    # walk_rings，避免下游重复算 st_orientation（性能重复计算问题）。
    cos_f, sin_f, coh_phi = st_orientation(phi, return_coh=True)
    cos_f, sin_f = resolve_sign(cos_f, sin_f)
    # phi的等值线方向反映相位传播方向——对年轮，相位沿径向变化、等值线沿切向延伸
    # 所以st_orientation(phi) 的次特征向量就是年轮的切向
    tx, ty = float(np.median(cos_f[BORDER:-BORDER, BORDER:-BORDER])), \
             float(np.median(sin_f[BORDER:-BORDER, BORDER:-BORDER]))
    nn = np.hypot(tx, ty) + 1e-12
    tx, ty = tx / nn, ty / nn
    across = np.array([-ty, tx])
    # 论文同构（Nindel 2023）：across（年轮法向）的全局符号不再由 across[0]>=0 钉死；
    # 其符号由取向场自身的连续性（resolve_sign 结构张量 + 全局展平）决定，剩余的 180 度
    # 半环符号歧义交给 phase_c.resolve_phase_sign 的【全局】消解（论文 3.6/4.3：
    # 固定取向 youngest-at-bottom + 整幅图一个半环偏置）。注意这里【不】逐像素翻转：
    # 本模块已由 resolve_across_seeds 保证 across 的种子间一致性，相位场是全局连续的，
    # 逐像素翻转只会在等距处凭空造出半环阶跃（2026-11-03 已在 phase_c 删除）。

    # 环边界（相位层级）——论文 Sec 3.2：I_phi = +π/2 即"信号的负零交叉"。
    # 相位场现在是论文式(2)-(4) 的原始相位（无 PHASE_OFFSET），暗线中心在 π、亮线中心在 0，
    # 故 +π/2 就是亮度负向过零处（晚材->早材的锐边），无需再"标定"。
    # 历史提醒：2026-11-01 曾用 PHASE_OFFSET=-π/2 把暗线中心 π 平移到 π/2 再把 target 设成
    # +π/2，两个错误互相抵消——检测到的其实是晚材带中心而非环边界（ann F1 看着还行，
    # 因为标注本身也偏粗）。2026-11-03 已删除偏移，target 回到论文的过零含义。
    ev = dict(sens=0.0, prec=0.0, n_ann=0)      # 无 --ann 时的占位，保证 npz 字段齐全
    # 追踪层级：默认论文的 +π/2（Gabor 信号的负零交叉）。
    # 注意（2026-11-03 实测）：该层级在空间上位于早材中部，距晚材带中心约 T/4；
    # 而本数据集的人工标注画在晚材带中心（phi=pi）。要对齐旧标注可用 --ring-target pi。
    target = TRACE_TARGET if a.ring_target is None else float(a.ring_target)
    # 主检测：detect_rings() 只走论文 3.3 的 walk 行走法（iso 已删除）。
    # --ring-rescue 1（默认）：交付链走 deliver_rings_rescue（唯一事实来源）：
    rings, mask, _method = deliver_rings_rescue(
        phi, mag, target, valid=valid, cos_t=cos_f, sin_t=sin_f,
        method=a.ring_method, sigma=a.ring_sigma, level=a.ring_level,
        conf_pctl=a.ring_conf, close_iters=a.ring_close,
        coh=coh_phi, period_lo=period_lo)
    ev = (score_ann_table1(mask, a.ann) if a.ann and os.path.exists(a.ann)
          else dict(sens=0.0, prec=0.0, n_ann=0))
    print(f"detect method={_method} target={target:+.4f} rad (= paper I_phi=+π/2, "
          f"negative zero crossing = ring boundary) -> {len(rings)} raw curves; "
          f"ann[Table1] sen={ev['sens']:.3f} pre={ev['prec']:.3f}")
    # 合并断裂片段，然后丢弃过短曲线（与交付链同一实现）
    if a.ann and os.path.exists(a.ann):
        ev = score_ann_table1(mask, a.ann)
    rw = ring_width_from_phase(phi, across)
    # ---- 板材估计 (Sec 3.4) + 初始形变场构建 (Sec 3.5) ----
    # 现统一委托给 board_place_paper.py（单一事实来源），替换原先 detect_init
    # 内联的 build_init_field 逐剖面解缠构造。board_place 用"树心投影 + 环阶梯
    # + 暴力搜索 + Huber IRLS 偏移剖面"直接给出物理有界的 d_init∈[-T/2,T/2]，
    # 天然规避 build_init_field 的整数周期偏移 / 共轭反射退化两类 bug
    # （见 AUDIT_3.2-3.6.md / CHANGELOG.md）。
    # ring_width 相位解缠测得的尺度锚定 board_place 的阶梯合并容差与尺度搜索。
    T_det = float(rw) if (np.isfinite(rw) and rw >= 5.0) else None
    tol = 0.45 * T_det if T_det is not None else None
    if T_det is not None:
        print(f"[board] detect ring_width={T_det:.1f}px (phase unwrap) "
              f"-> anchors ladder merge + scale search")

    # ---- 第 5 步输入：只接收符合范围边界规则的合法曲线（2026-11-05）----
    # rings 仍是完整交付曲线（交付掩码 / 评分 / npz 的 curve_xy 完全不变）；
    # 这里仅为 Sec 3.4/3.5 的树心、环间距与偏移剖面估计构造一份严格合法输入：
    # 贴边、部分出界、完全出界的曲线都不得原样进入第 5 步。
    _bst = border_filter_stats(rings, (w, h))
    curves = legal_curves_for_board(rings, (w, h))
    print(f"[board] curve filter: delivered={_bst['n_input']} -> step5={len(curves)} "
          f"(legal={_bst['n_legal']} edge={_bst['n_edge']} "
          f"partial_out={_bst['n_partial_out']} fully_out={_bst['n_fully_out']} "
          f"short/malformed={_bst['n_short_or_malformed']})")
    # Sec 3.4 step 1+2：环距定投影 pith，中位环距定尺度 s0。
    pith, s0, gap_rel, viol = bp.find_tree_center(
        curves, (h, w), tol=tol, cos_t=cos_f, sin_t=sin_f,
        across=across)                                          # step 1+2
    # viol = 单调性违反比例，是树心可信度的关键诊断：score 侥幸最小但单调性违反
    # 很大时，pith 不可信。这里只告警（不中止），由 --qc 决定最终处置。
    if viol is not None and viol > bp.VIOL_REJECT:
        print(f"[board] WARNING: tree-center monotonicity viol={viol:.2f} "
              f"> {bp.VIOL_REJECT:.2f} -- score 侥幸最小但单调性违反大，"
              f"pith=({pith[0]:.1f},{pith[1]:.1f}) 可信度低")
    if pith is None or s0 is None:
        msg = (f"[{os.path.basename(a.img)}] tree-center search failed "
               f"(no usable ring ladder) -- board placement cannot proceed")
        if a.on_fail == "skip":
            print(msg + " -- skipped (--on-fail skip)")
            return
        raise RuntimeError(msg)
    # 论文 3.4：T 取自追踪环阶梯的中位间距（find_tree_center 返回的 s0），
    # 并在初值邻域内 brute-force 搜索确定。
    # 2026-11-07 相位—径向对齐修正：真实追踪把每个年轮输出成大量短碎片，
    # 阶梯的中位间距会被环级抽样偏差放大（给定样本 s0=52.34 / 38.32px，而相位
    # 解缠 T_det=25.43px，T_det/T=0.486 / 0.664）。以这个 s0 为搜索中心时，
    # span=0.45 的邻域 [0.55*s0, 1.45*s0] = [28.8,75.9] / [21.1,55.6] 把
    # T_det 排除在外，T 必然停在 1.5~2 倍的真实环周期上；于是
    # phi0=2*pi*frac(s/T) 的波数 2*pi/T 与 J_phi 的 2*pi/T_det 不一致，Eq.8
    # 只能让 d 以 mod-T 锯齿形式补偿这条线性相位斜坡（roughfrac 0.2116、
    # |d|p50 11.94px；对齐后 0.0392 / 6.14px）。
    # 这里把 brute-force 的【搜索中心】锚定到相位周期 T_det，并把邻域从 ±45%
    # 收窄到 ±20%：basin 评分对整数倍简并敏感，若邻域宽到能容纳 s0/3
    # （52.34/3=17.45px），最优点会跳到这个伪周期上（合成实测 T=17.42，
    # T_det/T=1.460，比修复前更差）。±20% 的窗口 [0.8,1.2]*T_det 只覆盖
    # 唯一的物理环周期（合成实测 T=26.19、T_det/T=0.971）。
    # T 仍由阶梯的 basin 评分在 Sec 3.4 邻域内选出；tol 仍是 0.45*T_det，
    # 语义、来源与传递路径完全不变。与 board_place_paper.py 独立 main 一致。
    scale_seed = T_det if T_det is not None else s0
    # Sec 3.4 step 3：初值邻域内 brute force 拟合 radial scaling factor s_r
    # 与 x-translation h；此后板位固定，Sec 3.5/3.6 只读取。
    basin, T, x_translation = bp.brute_force_scale(
        curves, (h, w), pith, across, scale_seed,
        tol=tol, span=0.20)                                     # step 3
    if basin is None:
        raise RuntimeError("[board] Sec 3.4 brute force failed "
                           "(no usable ring ladder)")

    # ---- 板位 (pith, s_r, h) 到此为止（论文 Sec 3.4）------------------------
    # 2026-11-07 删除 refine_by_phase：它用整幅相位场的圆相干度做【无界全局】网格搜索
    # + 坐标下降，与论文 "brute force search in the neighbourhood of the
    # initial estimate" 相悖；相干度在 pith→∞（径向坐标线性化）时单调变好，实测把
    # H03A 的树心从 (1174,187.7) 推到 (34705,2875.7)（距离放大 28 倍），使 s(x)
    # 偏离线性平面从 20.66px 降到 0.44px（98% 线性化）。更严重的是 (pith,T)
    # 被改写后 d_init 并未重建，初场 d0 与新 s_grid 不自洽，Eq.8 只能把这份几何
    # 失配全部吸收进 d（rough 0.258→0.212，move 12.45→11.35px）。现在严格
    # 保留 Sec 3.4 的曲线阶梯估计 + 邻域 brute_force_scale 结果，不再重拟合。

    odeg = bp.odeg_for(len(curves))
    T, coef, kbar, kscale, k, o, resid = bp.fit_offset_profile(
        curves, pith, across, x_translation, T, odeg)           # Sec 3.5
    _, d_init = bp.build_field((h, w), pith, across, x_translation, T,
                               coef, kbar, kscale)
    curve_off_prof = bp.wrap_halfT(o, T)
    resid_med = float(np.median(resid))
    valid = np.isfinite(d_init)
    print(f"[board] Sec 3.4: pith=({pith[0]:.1f},{pith[1]:.1f}) "
          f"x-translation={x_translation:.1f}px s_r={T:.1f}px "
          f"basin_max={basin:.3f} resid_med={resid_med:.2f}px "
          f"|d|p50={np.nanmedian(np.abs(d_init)):.2f}px")
    print(f"target={target:+.2f} kept={len(rings)} "
          f"ring_w={T:.1f}px valid={valid.mean():.2f}")
    if basin > 0.5:
        print(f"WARNING: basin_max={basin:.3f} > 0.5 -- Sec 3.6 收敛条件"
              f"可能不满足（pith=({pith[0]:.1f},{pith[1]:.1f})）")
    # ---- QC（2026-11-01）：拦住"能跑完但几何明显错"的 npz -------------------
    # 实测（H11A/H18D）：resid_med/T 只有 0.20~0.25；一旦周期或树心错，这个比值
    # 会显著变大，同时 |d| 会被迫达到一整个环。这里用无标度判据，避免依赖 GT。
    qc = []
    if T <= 0 or not np.isfinite(T):
        qc.append(f"ring_width T={T} 非正")
    ratio = resid_med / T if T > 0 else float("inf")
    if ratio > 0.30:
        qc.append(f"resid_med/T={ratio:.2f} > 0.30（周期或树心与曲线不自洽）")
    # 树心距边缘过近/出图：这时径向坐标在半个图上是退化的
    margin = 0.02 * min(h, w)
    if not (-margin <= pith[0] <= w - 1 + margin and -margin <= pith[1] <= h - 1 + margin):
        qc.append(f"pith=({pith[0]:.1f},{pith[1]:.1f}) 落在图像外（图 {w}x{h}）")
    qc_ok = (len(qc) == 0)
    if qc:
        print("[QC] FAIL " + " | ".join(qc))
        if getattr(a, "qc", "warn") == "raise":
            raise RuntimeError(f"[QC] {name} 几何不自洽，拒绝写 npz：" + " | ".join(qc))
        print("[QC] 已按 --qc warn 继续写盘，但该 npz 的 qc_ok=False，"
              "下游不应把它当作可信结果")
    else:
        print(f"[QC] OK (resid_med/T={ratio:.2f})")
    if a.ann and ev.get("n_ann", 0):
        print(f"ANN sens={ev['sens']:.3f} prec={ev['prec']:.3f} "
              f"(n_det={len(rings)} n_ann={ev['n_ann']})")

    # pack curves: flat xy + offsets (no pickle, npz-safe)
    if rings:
        xy = np.concatenate(rings, axis=0).astype(np.float32)
        # 长度len(rings)+1
        off = np.cumsum([0] + [len(r) for r in rings]).astype(np.int32)
    else:
        raise RuntimeError("no rings found -- check input image / ring target (I_phi=+pi/2) / curved-Gabor params")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(
        a.out + ".npz",
        d_init=d_init.astype(np.float32), valid=valid,
        ring_width=np.float32(T),
        ring_width_det=np.float32(rw),
        across=across.astype(np.float32),
        tangent=np.array([tx, ty], dtype=np.float32),
        J=img.astype(np.float32), J_phi=phi.astype(np.float32),
        J_mag=mag.astype(np.float32),
        I_re=I_re.astype(np.float32), I_im=I_im.astype(np.float32),
        rings=mask,
        # ---- Sec 3.4 切平面板位 + Sec 3.5 初始形变场 ----
        # pith_x/pith_y = 树心 z 轴在切平面上的投影 (step 1/2)
        # x_translation = 切平面到树轴的最短距离 h (step 3, 符号二义取非负)
        # ring_width    = radial scaling factor s_r (step 3, 经 Sec 3.5 精化)
        pith_x=np.float32(pith[0]), pith_y=np.float32(pith[1]),
        x_translation=np.float32(x_translation),
        sec34_version=np.int32(bp.SEC34_VERSION),
        ring_scale=np.float32(T), n_curves=np.int32(len(curves)),
        curve_resid_med=np.float32(resid_med), basin_max=np.float32(basin),
        pith_model=np.int32(1), k_index=k.astype(np.float32),
        qc_ok=np.bool_(qc_ok), qc_resid_ratio=np.float32(ratio),
        curve_xy=xy, curve_off=off,
        curve_offset=curve_off_prof.astype(np.float32),
        phase_scale=np.float32(2 * np.pi / rw),
        phase_def=np.str_("paper_raw"),       # J_phi = 论文式(2)-(4) 原始相位，无任何偏移
        ann_sens=np.float32(ev["sens"]), ann_prec=np.float32(ev["prec"]),
        # 论文 Table 1 口径的完整分项（sens=每环1点；8pts/all=更严变体）
        ann_protocol="table1@work,tol=3px",
        ann_sens8=np.float32(ev.get("sens8", np.nan)),
        ann_sens_all=np.float32(ev.get("sensall", np.nan)),
        ann_sens_pix=np.float32(ev.get("sens_pix", np.nan)),
        ann_prec_pix=np.float32(ev.get("prec_pix", np.nan)),
        ann_n_gt=np.int32(ev.get("n_gt", 0)),
        ann_n_comp=np.int32(ev.get("n_comp", 0)),
        # ---- provenance: 记录"这批曲线/初场是用什么参数生成的" ----
        # 下游 phase_c / board_place 不需要这些来重建场（场本身已存），
        # 但若要 *可复现地重新生成同一份 init* 或审计"哪次运行产出此文件"，
        # 必须把这些生成参数随 npz 一起落盘，否则只能靠记忆命令行的默认值。
        p=np.int32(a.p), q=np.int32(a.q),
        target=np.float32(target),
        stride=np.int32(1),   # 论文 Sec 3.2：逐像素锚点(stride=1)，不再支持子采样
        saved_utc=np.int64(int(time.time())),
    )
    print(f"saved {a.out}.npz ({len(rings)} curves, {len(xy)} points)")


if __name__ == "__main__":
    main()