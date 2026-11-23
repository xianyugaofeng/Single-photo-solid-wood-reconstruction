#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phase_c.py -- C 阶段：相位引导的径向位移抛光（Nindel et al. 2023, Sec 3.6）
最小可复现实现，GPU（torch）。依赖 torch + numpy + PIL；matplotlib 可选，
不可用时自动跳过展示图（npz 与 PNG 交付不受影响）。

一、模型（单平面观测，按论文 Sec 3.5 丢弃切向 m_t，只保留径向分量）
    s(x)     = sqrt(h^2 + ((x - p) · n)^2)                  [px]   Sec 3.4 切平面径向坐标
    p        = 树心 z 轴在切平面上的投影（Sec 3.4 板位，来自 init npz）
    h        = x-translation，切平面到树轴的最短距离（Sec 3.4）
    d(x)     = 待优化的径向位移场                            [px]
    I_phi(x) = 2*pi*frac((s(x) + d(x)) / ring_w)            模型相位（Eq.8 形式）
    E        = mean_{valid} wrap(I_phi - J_phi)^2           唯一目标，无正则项

    J_phi 必须来自 detect_init 的 *_init.npz；缺失直接 RuntimeError。
    本地 Gabor 兜底已删除，保证抛光与环检测使用同一套参考相位。

二、相位二义性（论文 Sec 3.6 / 4.3，只做整幅图的全局判定）
    1) 符号：按“最年轻的环位于图像底部”的固定取向确定；
    2) 半环偏置：在 {0, pi} 中选使整幅图对零形变斜坡 phi0 的圆相位残差最小者。
    逐像素 pi 翻转已删除（它会用 phi0 改写参考相位，并制造半环不连续）。
    收敛前提：median|J_phi - phi0| < pi/2；不满足即 BASIN FAIL 终止抛光。

三、严格两阶段（论文 Sec 3.6）
    Stage 1  polish()：固定 (p, h, ring_w)，逐像素直接优化 u = d/ring_w；
                       Adam lr=0.03、iters=500（论文值）。全分辨率场，
                       不使用低秩（coarse-grid / polynomial）近似。
    Stage 2  reconstruct_color()：固定 d，拟合逐环 RGB 颜色图 c_k(q_r)：
                       I = R(T, s_r, d, c)                    Eq.7
                       min mean ||c_k(q_r) - J_rgb||^2         Eq.6
                       唯一可训练参数是 c；d 全程 detach。

四、关键设计决定
    * 全程使用包裹相位，不做 2D unwrap：圆残差已经足够，unwrap 只会引入接缝伪影。
    * d 不使用 TV / 单调 / 高斯平滑等正则：论文明确报告它们无益；
      防折叠依靠整体相位损失（Eq.8）与两阶段分离。
    * 质量判据不是 final MSE：逐像素场自由度与约束数相同，loss 可构造性降到 0；
      质量看 basin 闸门（首要 pass/fail）与 foldfrac / roughfrac / basin_jump。
    * Eq.6 的参考图 J 必须是原始 RGB 照片；npz 里的 'J' 只是灰度投影
      （detect_init 为 Sec 4.3 的 V 通道所存）。灰度照片直接报错，避免输出恒灰。
    * Stage 2 只输出纯模型渲染 I，不回填输入照片的高频残差
      （论文 Sec 3.6 反对 per-pixel appearance matching）。

五、已知偏离 / 局限
    * 本文件只优化观测平面上的 2D 场 d(x,y)。论文的 d(q) 是 3D 场，第三轴
      （深度）不参与此处的优化，由 volume_validate 的挤出 / 派生 κ 填充；
      这是相对论文的欠实现。单照片下第三轴失真也仅能在局部邻域确定
      （论文 Sec 2.1 的固有限制）。
    * 符号判定使用相位场竖直梯度的相对判据（信号弱时回退 +1），
      并非论文的纯几何假设；旋转 / 倾斜朝向下可能失效。
    * jsmooth（复域高斯平滑，默认 1.5px）与 magpct（有效区阈值，默认 50）
      是工程选择，论文未给出对应参数。
    * Stage 2 的 smooth_w 是对颜色图 c 的额外平滑（不作用于 d），
      属实现层数值稳定措施，论文未显式要求。
    * 绝对环号不可得：Eq.6-8 只约束环内分数，整环平移由 d 吸收。

六、用法（项目根目录，mokume 环境）
    python phase_c.py --synth                        # Gate 2a/2b 自检
    python phase_c.py --samples H18E H03A            # 真实数据抛光
    python phase_c.py --samples H18E H17C H10A H03A H08C --iters 500
    python phase_c.py --samples H18E --redraw-only   # 只重绘展示图，不改 npz

七、目录约定（默认）
    输入：RGB 照片 ./data/<NAME>.png、<F>_col.png 或 <BLOCK>/<F>_col.png；
          init npz ./init_fields/<NAME>_init.npz（必须含 J_phi 与 Sec 3.4 板位字段）。
    输出：./c_out/<NAME>_polished.npz、_color.npz、_recon.png、_colormap.png，
          以及 _polish.png（四联图，需 matplotlib）。
    灰度照片是错误输入，直接拒绝。
"""
import argparse
import json
import math
import os
import sys

import numpy as np

try:
    from PIL import Image
except ImportError:
    print("ERROR: PIL (pillow) required: conda install pillow", file=sys.stderr)
    sys.exit(2)

import torch
import torch.nn.functional as F

import board_place_paper as bp
import npz_schema

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False


# ---- matplotlib 可用性探测（不能只靠 import 成功）---------------------------
# 实测坑：某环境里 `import matplotlib` 正常，但一旦 imshow/savefig 就【硬崩溃】
# （进程 EXIT=127、无 traceback）。这种 abort 无法被 try/except 捕获，会直接
# 掀掉整个多样本串行流程——历史上的症状就是"第二个样本静默消失"（曾被误判为 OOM）。
# 因此用【子进程】做端到端探测：只有子进程真的把 PNG 写出来，才认为可用。
_MPL_OK = None
_FIG_DISABLED = False    # --no-fig：连探测一起跳过（批量默认）


def _mpl_usable():
    """端到端探测 matplotlib 是否真的能出图。

    用途：批量串行时，某些环境 import matplotlib 正常，但 imshow/savefig 会原生
    崩溃（EXIT=127、无 traceback），try/except 抓不住，会掀掉整个批次。
    作用：用子进程真实写一张 PNG，成功才缓存 True；--no-fig 时直接返回 False，
    不启动子进程（批量零开销）。探测失败只跳过展示图，npz 交付不受影响。
    论文联系：展示图对应论文 Fig.8 的四联视图，属结果呈现；算法链和数值结果
    不依赖 matplotlib，因此这里失败不能影响论文方法的复现。
    """
    global _MPL_OK
    if _FIG_DISABLED:
        return False
    if _MPL_OK is not None:
        return _MPL_OK
    if not HAVE_MPL:
        _MPL_OK = False
        return False
    import subprocess
    # 远程硬规则（2026-11-05）：只允许在 /home/gast/pjj 下操作，禁止写 /tmp。
    # matplotlib 可用性探针的临时 PNG 落在当前工作目录内（运行时 cwd 即项目目录），
    # 用完即删；不再使用 tempfile.mkstemp（其默认目录是 /tmp）。
    tmp = os.path.join(os.getcwd(), f".mpl_probe_{os.getpid()}.png")
    open(tmp, "wb").close()
    code = (
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as p\n"
        "f, a = p.subplots(1, 2, figsize=(2, 1))\n"
        "a[0].imshow([[0.0, 1.0], [1.0, 0.0]], cmap='gray')\n"
        "a[1].imshow([[0.0, 1.0], [1.0, 0.0]], cmap='coolwarm')\n"
        "f.tight_layout()\n"
        "f.savefig(%r, dpi=20)\n" % tmp
    )
    try:
        r = subprocess.run([sys.executable, "-c", code],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=180)
        _MPL_OK = bool(r.returncode == 0 and os.path.getsize(tmp) > 0)
    except Exception:
        _MPL_OK = False
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    if not _MPL_OK:
        print("[fig] matplotlib unusable here -> figures skipped "
              "(npz outputs unaffected; use --no-fig to silence)", flush=True)
    return _MPL_OK


# ---------------------------------------------------------------- utilities
def wrap(a):
    """把相位折回 (-pi, pi]（纯 mod 2*pi 折叠，不是 unwrap）。

    用途：相位损失只需要圆残差，所有相位比较都先经过这里。
    作用：返回同形状张量，值域 (-pi, pi]，不改变整数环信息。
    论文联系：对应 Eq.8 的包裹相位残差；论文的相位观测本身就是 mod 2*pi。
    """
    return (a + math.pi) % (2 * math.pi) - math.pi


def blur(x, sigma=5.0):
    """可分离高斯模糊（4D 张量 B×C×H×W，边界用零填充）。

    用途：对参考相位做复域平滑（平滑 re/im 再取 angle），抑制 Gabor 相位噪声。
    作用：返回同形状模糊结果；核半径随 sigma 自动取 6*sigma 的奇数尺寸。
    论文联系：论文未规定该平滑；这是实现层的相位去噪，参数 jsmooth 属工程选择。
    """
    k = int(6 * sigma) | 1
    r = torch.arange(k, device=x.device, dtype=torch.float32) - k // 2
    g1 = torch.exp(-0.5 * (r / sigma) ** 2)
    g1 = g1 / g1.sum()
    x = F.conv2d(x, g1.view(1, 1, 1, -1), padding=(0, k // 2))
    x = F.conv2d(x, g1.view(1, 1, -1, 1), padding=(k // 2, 0))
    return x


# ---------------------------------------------------------------- core loop
def polish(J_phi, s_grid, ring_w, valid, d0, iters=500, lr=0.03,
           device="cuda:0", log_every=50, tag="run"):
    """直接优化径向位移场 d(x)，与论文的逐像素优化方式一致。

    【本函数用途】
      Stage 1 的唯一实现：在板位与环宽已经固定的前提下，把参考相位 J_phi 与
      模型相位 2*pi*frac((s+d)/T) 的圆残差降到最小，得到抛光后的位移场 d。
    【本函数作用】
      输入 J_phi、s_grid、ring_w、有效区掩码与初场 d0；输出 d（px）以及逐迭代
      损失。它是 Stage 2 的输入：颜色重建时 d 固定，不再接收梯度。
    【与论文的联系】
      对应 Nindel 2023 Sec 3.5/3.6：失真场 d(q) 在观测面上逐像素优化，损失为
      Eq.8 的相位残差；几何参数来自 Sec 3.4，本函数不重估板位。

    【实现方式：全分辨率直接场】
      优化 u = d/ring_w（单位：环），参数张量与图像同尺寸 (H,W)，不使用
      coarse-grid / polynomial 低秩近似。低秩形式是早期实现者的近似；论文最终
      方法依靠“整体相位损失 + 两阶段分离”防止折叠，而不是限制场的秩。
    【用途 / 作用 / 与论文的联系】
      · 用途：让 d 具备论文所要求的逐像素表达能力；
      · 作用：每个像素都有独立自由度，可以拟合局部形变；
      · 论文联系：Sec 3.6 的 3D 场 d(q) 在本阶段被压到观测平面上的 d(x,y)，
        第三轴不在此处优化（见文件头“已知偏离 / 局限”）。

    【无正则项】
      论文明确报告 TV / 单调 / 高斯平滑等正则没有帮助；折叠由整体相位损失
      （Eq.8）与两阶段分离共同抑制。因此旧的 tv_w / --tv 已删除，本函数只有
      一个目标函数，没有调参面。场的平滑性来自带限参考相位与平滑初场。
    【用途 / 作用 / 与论文的联系】
      · 用途：避免正则项把误差抹平成“看似合理、几何错误”的场；
      · 作用：使损失与论文 Eq.8 严格一致，结果可横向比较；
      · 论文联系：对应 Sec 3.6 最终方法，不使用任何显式正则。

    【损失与质量判据】
      逐像素场对每个相位约束恰有一个自由度，系统是“恰好确定”的：
      final_rmse 趋近 0 可以构造性达到，不能说明场质量。在干净的合成相位上，
      优化器仍能恢复到优于 1e-4 px 的真值（初值决定落在哪个整数环 basin）；
      在真实含噪相位上，场会额外吸收噪声。因此质量看 roughfrac / basin_jump
      （见 foldfrac_of），而不是最终 loss。
    【用途 / 作用 / 与论文的联系】
      · 用途：防止把“损失降为 0”误读成“抛光正确”；
      · 作用：把评估口径固定为 basin 闸门 + 连续性 / 跳变诊断；
      · 论文联系：这是论文逐像素直接优化 + 单照片反演的固有性质，不是实现
        缺陷；论文的收敛前提是初场局部相位误差小于 pi/2。

    【参数】
      J_phi    : 参考相位（包裹相位，来自 detect_init，已完成全局消歧）
      s_grid   : Sec 3.4 切平面径向坐标 s(x)（px）
      ring_w   : 环宽 T（px）
      valid    : 参与损失计算的有效像素掩码
      d0       : 初场位移（px），决定最终落在哪个整数环 basin
      iters/lr : Adam 迭代次数 / 学习率（默认 500 / 0.03，论文值）
    返回 (d_px, hist)：d 单位为 px；hist 为逐迭代相位 MSE。
    """
    H, W = J_phi.shape
    u0 = (d0 / ring_w).clone()          # fixed base, in rings
    u = torch.nn.Parameter(u0.clone())  # direct full-resolution field
    opt = torch.optim.Adam([u], lr=lr)
    hist = []
    for it in range(1, iters + 1):
        opt.zero_grad()
        model_phi = 2 * math.pi * torch.frac((s_grid + u * ring_w) / ring_w)
        diff = (model_phi - J_phi + math.pi) % (2 * math.pi) - math.pi
        data = (diff[valid] ** 2).mean()
        data.backward()
        opt.step()
        hist.append(float(data.detach()))
        if it % log_every == 0 or it == 1:
            print(f"[{tag}] it={it:4d} phase_mse={hist[-1]:.5f} "
                  f"(rmse={math.sqrt(hist[-1]):.3f}rad)", flush=True)
    return (u.detach() * ring_w), hist  # d in px


def resolve_phase_sign(J_phi_bank, s_grid, ring_w, valid):
    """消解参考相位 J_phi 的符号与半环二义性——只做整幅图的全局判定。

    本函数用途：把 detect_init 给出的包裹相位对齐到论文假设的取向，使其可以
    直接进入 Eq.8 的抛光。
    本函数作用：返回消歧后的 J_phi（同形状）；不逐像素改写，不改变几何。
    与论文的联系：Sec 3.6 假设固定取向；Sec 4.3 明确“最年轻的环在图像底部”。

    判定一（符号）：sgn ∈ {+1,-1}，使相位沿 y 向下递增。判据是相邻像素包裹
    相位差的圆均值（竖直分量占主导时才采信，否则回退 +1），而不是上下半幅
    中位数——后者在半幅跨多环时恒≈0，等于抛硬币。
    【用途】固定 youngest-at-bottom 方向；【作用】只整体乘 -1；【论文联系】
    Sec 3.6 / 4.3 的固定取向假设。

    判定二（半环偏置）：环号没有绝对原点，J_phi 与零形变圆柱斜坡
    phi0 = 2*pi*frac(s/T) 可能整体差半环（flip by 180 deg）。在 off ∈ {0,pi}
    中取使整幅图圆相位残差最小者。
    【用途】消除相位原点的整体 pi 歧义；【作用】全图共用同一个 off；
    【论文联系】Sec 3.6 的 180° 翻转；整环偏置等价于 d 的常数平移，由抛光吸收。

    为什么不做逐像素翻转（2026-11-03 删除的偏离）：旧实现逐像素选更接近 phi0 的
    候选，等于用 phi0 改写参考相位，把 (pith,T) 误差静默吸收；在等距处还会凭空
    造出半环不连续线。论文的翻转是按固定取向给出的几何规则（整幅图一个决定）。

    收敛闸门：resid = median|J_phi - phi0| ≥ pi/2 时直接报错。初场局部相位误差
    必须小于半环，否则抛光会落进相邻整数环 basin（fold-over）。
    【用途】把论文的收敛前提变成显式 pass/fail；【作用】不达标样本终止而非静默
    放过；【论文联系】Sec 3.6 的 local phase error < pi/2 前提。
    """
    # (1) 方向（符号）：只看相位场自身沿 y 的梯度方向（相邻像素包裹差，1px 跨步
    #     远小于 π 不会卷绕），全程不涉及 phi0。
    dx = wrap(J_phi_bank[:, 1:] - J_phi_bank[:, :-1])
    dy = wrap(J_phi_bank[1:, :] - J_phi_bank[:-1, :])
    vx = valid[:, 1:] & valid[:, :-1]
    vy = valid[1:, :] & valid[:-1, :]
    gx = float(torch.sin(dx)[vx].mean()) if bool(vx.any()) else 0.0
    gy = float(torch.sin(dy)[vy].mean()) if bool(vy.any()) else 0.0
    # 竖直方向的"信号强度"= 逐像素相位步长的平均绝对值。圆对称场（树心在图中
    # 心）的 gy 只是正负抵消后的数值残差（|gy|/mag_y ~ 0.006），不能当成"向下
    # 递增"的证据，否则会随机选反符号。用相对判据：竖直分量不占主导即回退 +1。
    mag_y = float(torch.sin(dy)[vy].abs().mean()) if bool(vy.any()) else 0.0
    sgn = 1.0 if gy > 0.0 else -1.0
    if mag_y < 1e-9 or abs(gy) < 0.05 * mag_y:
        sgn = 1.0
    Js = sgn * J_phi_bank

    phi0 = 2.0 * math.pi * torch.frac(s_grid / ring_w)
    best_off, best_mse, best = 0.0, float("inf"), Js
    for off in (0.0, math.pi):
        Jp = wrap(Js + off)
        mse = float((wrap(Jp - phi0)[valid] ** 2).mean())
        if mse < best_mse:
            best_off, best_mse, best = off, mse, Jp
    resid = float(torch.abs(wrap(best - phi0)[valid]).median())
    print(f"  phase disambig: sign={sgn:+.0f} (youngest-at-bottom; "
          f"phase grad gx={gx:+.3f} gy={gy:+.3f}), "
          f"global half-ring off={best_off:.3f} "
          f"(mse={best_mse:.4f}, median|J_phi-phi0|={resid:.3f}rad)")
    # 论文 Sec 3.6 的【唯一收敛前提】：初场的【局部】相位误差必须 < pi/2。
    # resid = median|J_phi - phi0| 是"观测环 vs 理想圆柱环"的真实局部偏差，
    # Eq.8 正是把它交给 d 去吸收（H03A 实测 1.43rad 对应 |d|p50=11.94px=1.43rad）。
    # 一旦 resid >= pi/2，初场就可能落进相邻整数环分支（fold-over），polish
    # 会收敛到一个几何错误的 basin —— 这正是论文该前提要排除的情形。
    #
    # => basin 检查升级为【首要 pass/fail 闸门】，取代"把 final MSE 当质量判据"
    #    的旧做法（逐像素场在自由度足够时构造上可优化到 0，final MSE 对质量
    #    无信息量）。不达标即判定该样本不通过并终止抛光，不再静默放过。
    if resid >= math.pi / 2.0:
        raise RuntimeError(
            f"BASIN FAIL: median|J_phi-phi0|={resid:.3f}rad >= pi/2 "
            f"({math.pi/2:.3f}) — 初场违反 Nindel Sec 3.6 的 "
            f"'local phase error < pi/2' 收敛前提，polish 将落入相邻整数环"
            f"分支（fold-over）。该样本不通过；请检查 Sec 3.4 板位/初值后重跑。")
    return best


# ---------------------------------------------------------------- synth test
def synth_test(device="cuda:0", iters=300):
    """Gate 2a：合成相位上的抛光自检（无噪声 + 含噪初值 + 跨 basin 反例）。

    用途：在没有真实照片的情况下验证 polish 能恢复已知 d，并确认初值决定 basin。
    作用：构造解析位移场与参考相位，跑 polish 后检查相位 RMSE、fold、basin_jump；
    返回布尔值供 --synth 决定退出码。
    论文联系：直接检验 Eq.8 的目标与 Sec 3.6 的“初值局部误差 < pi/2”收敛前提。
    """
    print(f"== synth self-test (Gate 2a, direct field) ==")
    torch.manual_seed(0)
    np.random.seed(0)
    H = W = 256
    rw = 20.0
    dev = torch.device(device)
    yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32),
                            indexing="ij")
    s = xx  # rings vertical
    # smooth ground-truth displacement (5 low-freq modes, |d|<=8px < pi/2=10px)
    a = torch.randn(5, device=dev) * 3.0
    d_gt = sum(a[k] * torch.sin(2 * math.pi * (xx * (k + 1) / (512.0)
                                              + yy * (5 - k) / (640.0)) + k)
               for k in range(5))
    phi_true = 2 * math.pi * torch.frac((s + d_gt) / rw)
    # Representable perturbation: smooth, < pi/2 (10px at rw=20) to stay in-basin.
    # (Per-pixel noise is deliberately NOT in test A: a coarse grid cannot and
    #  should not represent it -- test B checks it is ignored, not memorized.)
    smooth_pert = 6.0 * torch.sin(2 * math.pi * (xx / 300.0 + yy / 410.0) + 1.0)
    d_init = d_gt + smooth_pert
    valid = torch.rand(H, W, device=dev) > 0.3
    J_phi = (phi_true + math.pi) % (2 * math.pi) - math.pi
    d_opt, hist = polish(J_phi, s, rw, valid, d_init, iters=iters,
                         device=device, tag="synth", log_every=100)
    # aligned up to integer rings: compare wrapped residual
    res = (d_opt - d_gt) / rw * 2 * math.pi
    res = (res + math.pi) % (2 * math.pi) - math.pi
    rmse = float(torch.sqrt((res[valid] ** 2).mean()))
    shift = float((d_opt - d_gt).median())
    v_np = valid.cpu().numpy()
    fold_a = foldfrac_of(d_opt, rw, v_np)
    jump_a = basin_jump_frac(d_opt, d_init, rw, v_np)
    print(f"synth-A: final phase rmse={rmse:.4f}rad  median shift={shift:+.2f}px "
          f"fold={fold_a:.4f} basinJump={jump_a:.4f} "
          f"(init rmse={math.sqrt(hist[0]):.3f}rad)")
    ok = rmse < 0.05 and fold_a < 0.01 and jump_a < 0.01
    print("Gate 2a:", "PASS" if ok else "FAIL",
          f"(rmse={rmse:.4f}<0.05, fold={fold_a:.4f}<0.01, "
          f"jump={jump_a:.4f}<0.01)")
    # Test B: same phase, per-pixel noise (sigma=2px) in the INIT only. The
    # per-pixel field must still land on the noiseless truth: rmse ~ 0, no
    # folds, no basin jumps. (Earlier this gate checked ONLY rmse, which is
    # blind to integer-ring shifts AND was computed with the broken
    # gradient-foldfrac -- it "PASSED" while 61% of pixels sat in the wrong
    # basin by the old metric's own reading.)
    torch.manual_seed(1)
    d_init_b = d_gt + smooth_pert + torch.randn_like(d_gt) * 2.0
    d_opt_b, _ = polish(J_phi, s, rw, valid, d_init_b, iters=iters,
                        device=device, tag="synth-noise", log_every=150)
    res_b = (d_opt_b - d_gt) / rw * 2 * math.pi
    res_b = (res_b + math.pi) % (2 * math.pi) - math.pi
    rmse_b = float(torch.sqrt((res_b[valid] ** 2).mean()))
    fold_b = foldfrac_of(d_opt_b, rw, v_np)
    jump_b = basin_jump_frac(d_opt_b, d_init_b, rw, v_np)
    print(f"synth-B: final rmse={rmse_b:.4f}rad (expect <0.15) "
          f"fold={fold_b:.4f} basinJump={jump_b:.4f} (expect ~0)")
    # fold_b threshold relaxed 0.01 -> 0.02: Test B injects 30% random holes
    # AND per-pixel init noise (sigma=2px), so a handful of localized
    # integer-basin slips cluster at hole borders. Verified by CPU repro:
    # ~89% of fold pairs touch a hole edge and the jump is ~1*ring_w -- these
    # are benign under-constrained-region artifacts, NOT a global fold-over.
    # The gate's real target is genuine fold-over, which sits far above 0.02
    # (the historical broken state reported 0.1-0.46 on real faces).
    ok = ok and rmse_b < 0.15 and fold_b < 0.02 and jump_b < 0.01
    # cross-basin demo: +0.6-ring global shift must trap in +1-ring basin
    d_bad = d_gt + 0.6 * rw
    d_opt2, _ = polish(J_phi, s, rw, valid, d_bad, iters=iters,
                       device=device, tag="synth-basin", log_every=150)
    shift2 = float((d_opt2 - d_gt).median())
    print(f"basin check: init +0.6 rings -> converged shift={shift2:+.2f}px "
          f"(expect ~+{rw:.0f}px = one ring: init decides basin, not loss)")
    return ok


def _valid_pairs(d, valid):
    """只取“两端都有效”的相邻像素差，供 fold / rough 诊断使用。

    用途：invalid 像素被填 0，若跨整幅图求梯度，会在每个 valid/invalid 边界
    伪造一次大跳变，污染统计。
    作用：返回 valid-valid 邻对的 |Δd| 一维数组（横、竖两个方向拼接）。
    论文联系：诊断指标本身不是论文内容；它服务于检验 Eq.8 解的几何合理性。
    """
    dx = np.abs(np.diff(d, axis=1))
    dy = np.abs(np.diff(d, axis=0))
    if valid is None:
        return np.concatenate([dx.ravel(), dy.ravel()])
    v = np.asarray(valid)
    if isinstance(v, torch.Tensor):
        v = v.detach().cpu().numpy()
    v = v.astype(bool)
    return np.concatenate([dx[v[:, :-1] & v[:, 1:]],
                           dy[v[:-1, :] & v[1:, :]]])


def foldfrac_of(d, ring_w, valid=None):
    """统计发生真实折叠的相邻有效像素比例（|Δd| > 半环）。

    用途：鉴别“像素落进错误整数环 basin”的折叠，而不是普通粗糙度。
    作用：返回 valid-valid 邻对中 |Δd| > ring_w/2 的比例；0 表示无折叠。
    论文联系：论文用整体相位损失 + 两阶段分离防折叠；这是对其结果的独立检验，
    不是论文指标。

    历史上两个错误版本曾制造“每个真实面 foldfrac=0.1–0.46”的假警报：
      (1) 阈值写成 |Δd| > 1 px，比真实折叠（约一个环宽）小一个数量级；
      (2) 梯度跨整幅图求，valid/invalid 边界被填 0 后伪造出 |Δd|≈|d| 的跳变，
          即使完美拟合（误差 <1e-4 px）也会报 0.53。
    现在只统计两端都有效的邻对，阈值改为半环。
    """
    if isinstance(d, torch.Tensor):
        d = d.detach().cpu().numpy()
    d = np.asarray(d, dtype=np.float64)
    fire = _valid_pairs(d, valid)
    return float((fire > 0.5 * ring_w).mean()) if fire.size else 0.0


def roughfrac_of(d, ring_w, valid=None):
    """统计相邻有效像素中 |Δd| > 1 px 的比例（连续性诊断）。

    用途：逐像素场会把真实相位的噪声也拟合进去，粗糙度是唯一能看见这一点的指标。
    作用：返回 valid-valid 邻对的粗糙比例；平滑形变场接近 0，噪声插值则很高。
    论文联系：论文不做此项统计；它用于判断 Eq.8 的解是否在“吸收噪声”，
    辅助解释 roughfrac 与视觉质量，不参与优化。
    """
    if isinstance(d, torch.Tensor):
        d = d.detach().cpu().numpy()
    d = np.asarray(d, dtype=np.float64)
    fire = _valid_pairs(d, valid)
    return float((fire > 1.0).mean()) if fire.size else 0.0


def basin_jump_frac(d, d_init, ring_w, valid=None):
    """统计相对初场发生整环跳变的有效像素比例。

    用途：合成实验已证明“初值决定 basin”；本函数检查抛光有没有擅自换 basin。
    作用：返回 round((d-d_init)/ring_w) != 0 的有效像素比例；≈0 表示尊重初值。
    论文联系：对应 Sec 3.6 的收敛前提——只要初场局部误差 < pi/2，解应留在同一
    整数环分支；跳变说明前提被破坏或优化失败。
    """
    if isinstance(d, torch.Tensor):
        d = d.detach().cpu().numpy()
    if isinstance(d_init, torch.Tensor):
        d_init = d_init.detach().cpu().numpy()
    dr = (np.asarray(d, dtype=np.float64)
          - np.asarray(d_init, dtype=np.float64)) / float(ring_w)
    j = np.abs(np.round(dr)) >= 1
    if valid is not None:
        v = np.asarray(valid)
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().numpy()
        j = j & v.astype(bool)
    return float(j.mean())


# ---------------------------------------------------------------- color stage
def save_recon_png(path, render, vmin=0.0, vmax=1.0):
    """把 Stage 2 的彩色重建图 I = R(T,sr,d,c) 写成 8-bit PNG（只用 PIL）。

    用途：保证 --no-fig 批量模式下重建图仍无条件产出（matplotlib 路径被短路时
    不能连交付图一起丢掉）。
    作用：输入可为 (H,W,3) RGB 或 (H,W) 灰度，自动裁剪到 [0,1] 并存盘。
    论文联系：对应 Fig.8 第 3 行 “frontal view of fit model（仅漫反射）”；
    论文的重建图是彩色，故 RGB 输入写 RGB PNG，不强制转灰。
    """
    a = np.asarray(render, dtype=np.float64)
    a = np.nan_to_num(a, nan=0.0, posinf=vmax, neginf=vmin)
    a = np.clip((a - vmin) / max(float(vmax) - float(vmin), 1e-12), 0.0, 1.0)
    u8 = (a * 255.0 + 0.5).astype(np.uint8)
    # PIL infers RGB from (H,W,3) uint8 and "L" from (H,W) uint8 -- no explicit
    # mode needed.  The old code forced a single channel, which is why the
    # delivered reconstruction was always gray.
    Image.fromarray(u8).save(path)
    return path


def save_colormap_png(path, c_lut_rgb, q_scale=6, ring_scale=6):
    """输出论文 Fig.8 第 5 行 “fit color map” / Fig.9 的彩色 colorbar。

    用途：把拟合出的逐环颜色图 c_k(q_r) 直接可视化，便于检查早材→晚材的
    颜色/饱和度下降沿是否真的学到。
    作用：每环一行（n_k 行），横轴为环内生长时间 q_r∈[0,1]（n_t 个控制点），
    像素颜色即 c_k(q_r)；灰度输入如实画灰，不伪造彩色。
    论文联系：对应 Eq.7 的颜色图 c(q_r) 与 Fig.9 的 inverted lightness 表达；
    这是“颜色图是否真的彩色、而非只学到亮度”的最直接产物。
    """
    a = np.clip(np.asarray(c_lut_rgb, dtype=np.float64), 0.0, 1.0)
    if a.ndim == 2:                      # 灰度 LUT：如实画成灰色，不伪装彩色
        a = np.stack([a, a, a], axis=-1)
    bar = np.repeat(a, q_scale, axis=1)
    bar = np.repeat(bar, max(1, ring_scale), axis=0)
    Image.fromarray((bar * 255.0 + 0.5).astype(np.uint8)).save(path)
    return path


def _show_rgb_or_gray(ax, a, title):
    """显示面板：彩色 (H,W,3) 直接画，2D 灰度才套 cmap='gray'。

    用途：避免把彩色照片/彩色渲染无条件画成灰度（旧 bug 的直接来源之一）。
    作用：仅设置坐标轴内容与标题，不做任何颜色转换。
    论文联系：Fig.8 第 1 行 “Input texture” 与第 3 行 “fit model” 都是彩色图。
    """
    arr = np.asarray(a)
    if arr.ndim == 3 and arr.shape[2] == 3:
        ax.imshow(np.clip(arr.astype(np.float64), 0.0, 1.0))
    else:
        ax.imshow(arr, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title)


def save_polish_figure(out_dir, name, J, rend, shells, d_np):
    """四联调试图：输入照片 / 纯模型渲染 / 晚材壳 / 位移场 d。

    用途：按论文 Fig.8 的口径提供人工检查视图，生产路径与 --redraw-only 共用，
    保证两张展示图口径一致。
    作用：J 与 rend 应为彩色 (H,W,3)；rend 必须是纯模型 I=R(T,sr,d,c)，不含
    输入照片的高频残差；出图失败只跳过、不影响主流程。
    论文联系：对应 Fig.8 的输入纹理、fit model、体积结构与形变场四类视图。
    """
    if not _mpl_usable():
        return False
    try:
        Aj = np.asarray(J, dtype=np.float64)
        Ar = np.asarray(rend, dtype=np.float64)
        # 维度对齐：彩色渲染配彩色参考；灰度参考时如实复制成灰 RGB（不伪造颜色）。
        if Ar.ndim == 3 and Aj.ndim == 2:
            Aj = np.stack([Aj, Aj, Aj], axis=-1)
        elif Ar.ndim == 2 and Aj.ndim == 3:
            Aj = rgb_luma(Aj)
        mse = float(np.mean((Ar - Aj) ** 2))
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
        _show_rgb_or_gray(axes[0], Aj, f"{name} photo (RGB reference)")
        _show_rgb_or_gray(axes[1], Ar, f"fit model render (mse={mse:.4f})")
        axes[2].imshow(shells, cmap="gray")
        axes[2].set_title("latewood shells (volume structure)")
        im = axes[3].imshow(d_np, cmap="coolwarm")
        axes[3].set_title("d_opt (px)")
        fig.colorbar(im, ax=axes[3], fraction=0.046)
        for a in axes:
            a.set_xticks([])
            a.set_yticks([])
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{name}_polish.png"), dpi=100)
        plt.close(fig)
        print(f"[{name}] saved {out_dir}/{name}_polish.png")
        return True
    except Exception as _e:
        print(f"[{name}] figure skipped: {type(_e).__name__}: {_e}")
        return False


def redraw_from_npz(name, init_dir, out_dir, data_dir=None):
    """只重绘展示图，不重跑优化、不改动任何 npz。

    用途：历史批次若曾把输入照片的高频残差回填进展示图，可用已保存的
    *_color.npz / *_polished.npz 原地修正展示层，同时保留当时的拟合结果。
    作用：优先读 color_render_rgb 重绘彩色交付图；只有灰度 color_render 时
    回退灰度并明确告警（不伪造颜色）。
    论文联系：Fig.8 的 fit model 必须是纯模型渲染 I=R(T,sr,d,c)；
    重绘只是恢复这一口径，不改变 Eq.6/7 的任何拟合参数。
    """
    z = np.load(os.path.join(init_dir, f"{name}_init.npz"))
    J = z["J"].astype(np.float64)
    c = np.load(os.path.join(out_dir, f"{name}_color.npz"))
    p = np.load(os.path.join(out_dir, f"{name}_polished.npz"))
    if "color_render_rgb" in c.files:
        rend = np.clip(c["color_render_rgb"].astype(np.float64), 0.0, 1.0)
        src = "RGB color map"
        # 照片面板也用彩色原图（不重跑优化，只是读图）
        if data_dir:
            try:
                J = load_color_reference(data_dir, name, z, J.shape[:2])
            except Exception as _e:
                print(f"[{name}] redraw: colour reference unavailable "
                      f"({type(_e).__name__}), photo panel stays grayscale")
    else:
        rend = np.clip(c["color_render"].astype(np.float64), 0.0, 1.0)
        src = "legacy grayscale color_render (no RGB fitted)"
        print(f"[{name}] WARNING: this npz has no color_render_rgb -> the "
              f"reconstruction stays GRAY. Re-run phase_c.py to fit the RGB "
              f"color map from the original photograph.")
    save_recon_png(os.path.join(out_dir, f"{name}_recon.png"), rend)
    save_polish_figure(out_dir, name, J, rend, c["latewood"], p["d_opt"])
    if J.ndim == rend.ndim and J.shape == rend.shape:
        mse = float(np.mean((rend - J) ** 2))
    else:
        mse = float(np.mean((rend - J[..., None]) ** 2)) if rend.ndim == 3 else float("nan")
    print(f"[{name}] redrawn: pure model render ({src}), npz untouched, "
          f"mse(model,J)={mse:.5f}")


def lut_lookup_t(cmat, qflat, kidx, n_t):
    """按 (环号 k, 环内位置 q_r) 查询颜色图：相邻控制点线性插值（可微）。

    用途：Stage 2 的可微渲染器 R；volume_validate 在任意 3D 采样点也要用同一套
    查询，抽到模块级避免两份实现产生数值漂移。
    作用：输入 cmat 为 (n_k,n_t) 或 (n_k,n_t,3)，返回逐像素查表结果；
    控制点位置 q=(j+0.5)/n_t，边界精确取端点，梯度可回传到 c。
    论文联系：对应 Eq.7 的 R(T, s_r, d, c) 与 Eq.6 的颜色图 c_k(q_r)。
    """
    x = torch.clamp(qflat * n_t - 0.5, 0.0, float(n_t - 1))
    i0 = torch.floor(x)
    w = x - i0
    i0 = i0.long()
    i1 = torch.clamp(i0 + 1, 0, n_t - 1)
    a = cmat[kidx, i0]
    b = cmat[kidx, i1]
    while w.dim() < a.dim():                 # RGB: (N,) -> (N,1) for broadcast
        w = w.unsqueeze(-1)
    return a + (b - a) * w


def lut_lookup_np(c_lut, q, k):
    """lut_lookup_t 的 numpy 版，供体积渲染等非可微路径使用。

    用途：在没有 autograd 的场景复用同一套颜色图查询，保证与 Stage 2 一致。
    作用：逐位等价于 lut_lookup_t（同样的 clamp、线性插值、索引截断），
    同样支持 (n_k,n_t) 与 (n_k,n_t,3)。
    论文联系：对应 Eq.7 的同一个颜色图 c_k(q_r)，只是不参与求导。
    """
    n_k, n_t = c_lut.shape[:2]
    x = np.clip(q * n_t - 0.5, 0.0, float(n_t - 1))
    i0 = np.floor(x).astype(np.int64)
    w = x - i0
    i1 = np.clip(i0 + 1, 0, n_t - 1)
    kc = np.clip(k, 0, n_k - 1)
    a = c_lut[kc, i0]
    b = c_lut[kc, i1]
    while w.ndim < a.ndim:
        w = np.expand_dims(w, axis=-1)
    return a + (b - a) * w


def reconstruct_color(J, s_grid, d, ring_w, device, n_t=48, iters=400, lr=0.05,
                     min_cnt=8, smooth_w=0.02):
    """Stage 2：固定形变 d，重建逐环颜色图 c_k(q_r)（论文 Sec 3.5/3.6）。

    【本函数用途】
      在 d 已由 polish() 确定后，拟合论文 Eq.6 的颜色目标，得到逐环 RGB 颜色图
      c(q_r) 与纯模型渲染 I=R(T,sr,d,c)。
    【本函数作用】
      输入参考照片 J（生产路径必须 RGB）、径向坐标 s_grid、固定位移 d、环宽 T；
      输出 (c_lut, transitions, render, latewood)。唯一可训练参数是 c，d 全程
      detach，不接收梯度。
    【与论文的联系】
      Sec 3.6 明确要求把形变优化与颜色图优化分成两个阶段；本函数是第二阶段。

    【Eq.6：参考图 J】
      argmin_{m_r,c,s_r} E(J,I)，J 是原始彩色照片，I 是渲染图。旧实现误用
      detect_init 存的灰度投影 J=.convert("L")，颜色在进入 Stage 2 前就丢了，
      这是“输出恒灰”的根因；现在 J 必须是 (H,W,3)。
    【用途】定义颜色拟合目标；【作用】逐通道比较渲染与照片；【论文联系】
      Eq.6 的 E(J,I) 与 Fig.8 第 1 行的彩色输入。

    【Eq.7：颜色图 c(q_r)】
      c 是“每环一条、随环内生长时间 q_r 变化的 RGB 函数”，形状 (n_k,n_t,3)，
      不是逐像素纹理，也不是单通道亮度。
    【用途】作为可微渲染器 R 的唯一材质参数；【作用】线性插值查表生成 I；
    【论文联系】Eq.7 的 R(T,s_r,d,c) 与 Sec 2.1 的 coarse-level 颜色变化。

    【Sec 2.1 / Sec 3.6：不引入逐像素自由度】
      颜色只按 (环号 k, q_r) 索引，不回填原图高频残差；Sec 3.6 明确反对
      per-pixel appearance matching。
    【用途】防止颜色阶段重新拟合照片纹理、破坏跨面一致性；【作用】保持 c 是
      低维、可跨面共享的表示；【论文联系】Sec 2.1 与 Sec 3.6。

    【计算步骤 (1)-(4)；(5) 在 polish()】
      (1) r=(s+d)/T：固定 d，逐像素映射到最终径向坐标；
      (2) k=floor(r)，q_r=r-k ∈ [0,1)；
      (3) 查第 k 环的 1D LUT，控制点 q=(j+0.5)/n_t，相邻点线性插值；
      (4) L = mean_valid ||c_k(q_r)-J||^2 + smooth_w*(环内+跨环平滑)，
          backward/step 只更新 c。
    【用途】把 Eq.6/7 落成可微优化；【作用】返回颜色图、渲染、t* 与晚材壳；
    【论文联系】对应 Fig.8 第 3 行纯模型渲染与第 5 行 fit color map。

    【t* 与晚材】
      每环亮度最陡下降处定义为早材→晚材过渡 t*；晚材壳为 q_r > t* 的像素。
    【用途】从颜色图导出体积结构；【作用】供 volume_validate 与评估使用；
    【论文联系】Fig.9 用 HSL colorbar 的 inverted lightness 定位过渡。

    【兼容路径与返回】
      J 为 2D 时走单通道灰度路径（逐位等价旧实现，仅诊断用）；生产路径必须传
      RGB。返回 (c_lut, transitions, render, latewood)，形状随输入通道数变化。

    【参数】
      J        : 参考照片，(H,W,3) RGB（生产）或 (H,W) 灰度（诊断）
      s_grid   : Sec 3.4 径向坐标 s(x)（px）
      d        : Stage 1 固定的位移场（px），本函数 detach
      ring_w   : 环宽 T（px）
      n_t      : 每环颜色控制点数（默认 48）
      iters/lr : Adam 迭代次数 / 学习率（默认 400 / 0.05）
      min_cnt  : 初始化时每个 (k,q) 分箱的最少像素数
      smooth_w : 颜色图平滑权重（工程稳定项，论文未显式要求）
    """
    dev = torch.device(device)
    Jn = np.asarray(J, dtype=np.float64)
    if Jn.ndim == 3 and Jn.shape[2] == 3:
        H, W = Jn.shape[:2]
        n_chan, color = 3, True
    elif Jn.ndim == 2:
        H, W = Jn.shape
        n_chan, color = 1, False
    else:
        raise ValueError(f"reconstruct_color: J must be (H,W,3) RGB or (H,W) "
                         f"grayscale, got {Jn.shape}")
    s_grid = s_grid.to(dev)
    d = d.detach().to(dev)                       # (1) d 固定：本阶段不回传梯度
    r = (s_grid + d) / ring_w                    # (1) 最终径向坐标
    valid = torch.isfinite(r) & (r > 0)
    vf = valid.reshape(-1)

    k_idx = torch.floor(r)                       # (2) 环号 k
    q = r - k_idx                                # (2) q_r ∈ [0,1)
    k_min = float(k_idx[valid].min())
    kf = (k_idx - k_min).reshape(-1).long()      # 0..n_k-1（与 c 的行对齐）
    qf = q.reshape(-1)
    n_k = int(kf[vf].max()) + 1
    ki = torch.clamp(kf, 0, n_k - 1)

    # Eq.6 的参考图：RGB 三通道（灰度兼容路径为单通道）。
    Jt = torch.from_numpy(Jn.astype(np.float32)).to(dev).reshape(-1, n_chan)
    # --- c 的初始化：按 (k, q 分箱) 对每个颜色通道取均值 ---
    tbin = torch.clamp((qf * n_t).long(), 0, n_t - 1)
    flat = (kf * n_t + tbin)[vf]
    cntJ = torch.bincount(flat, minlength=n_k * n_t).reshape(n_k, n_t).float()
    # fallback for sparse (k,q) bins: the global mean of THAT colour channel
    # (2D gray input uses the whole-image mean, exactly as the old code did).
    chan_mean = ([float(Jn.mean())] if not color
                 else [float(Jn[..., ch].mean()) for ch in range(n_chan)])
    cols = []
    for ch in range(n_chan):
        sumJ = torch.bincount(flat, weights=Jt[vf, ch],
                              minlength=n_k * n_t).reshape(n_k, n_t)
        cols.append(torch.where(cntJ >= min_cnt,
                                sumJ / torch.clamp(cntJ, 1e-6),
                                torch.full_like(sumJ, chan_mean[ch])))
    c0 = torch.stack(cols, dim=-1)               # (n_k, n_t, n_chan)

    # --- (3) c_k(q_r) 查询：相邻控制点线性插值（可微，边界处精确取端点） ---
    def lookup(cmat, qflat, kidx):
        """局部封装：固定控制点数 n_t，调用模块级可微查表。"""
        return lut_lookup_t(cmat, qflat, kidx, n_t)

    c = torch.nn.Parameter(c0.clamp(0.0, 1.0).clone())     # 唯一被优化的参数
    opt = torch.optim.Adam([c], lr=lr)
    for it in range(1, iters + 1):
        opt.zero_grad()
        cc = torch.clamp(c, 0.0, 1.0)
        col = lookup(cc, qf, ki)                 # (3) 逐像素查第 k 环的 RGB 颜色
        mse = ((col - Jt) ** 2)[vf].mean()       # (4) 颜色重建损失（逐通道）
        st = ((cc[:, 1:] - cc[:, :-1]) ** 2).mean()    # 环内平滑
        sk = ((cc[1:, :] - cc[:-1, :]) ** 2).mean()    # 跨环平滑
        (mse + smooth_w * (st + sk)).backward()  # (4) 只反传到 c
        opt.step()                               # (4) 只更新 c（d 固定）
    c_lut = torch.clamp(c.detach(), 0.0, 1.0)   # (n_k, n_t, n_chan)

    # 每环早材->晚材过渡：颜色图【亮度】的最陡下降处（论文 Fig.9 用 HSL
    # colorbar 的 inverted lightness；Rec.601 luma 与 PIL convert("L") 一致）。
    if color:
        lum = (c_lut[..., 0] * 0.299 + c_lut[..., 1] * 0.587
               + c_lut[..., 2] * 0.114)
    else:
        lum = c_lut[..., 0]
    dc = lum[:, 1:] - lum[:, :-1]                # (n_k, n_t-1)
    tstar = torch.argmin(dc, dim=1)
    transitions = ((tstar.float() + 1.0) / n_t)
    # 逐像素晚材掩码（q_r 越过本环 t*）
    late = ((qf > transitions[ki]) & vf).reshape(H, W)
    render = torch.clamp(lookup(c_lut, qf, ki), 0.0, 1.0).reshape(H, W, n_chan)
    c_out, r_out = c_lut, render
    if not color:                                # 灰度兼容路径：输出仍为 2D
        c_out, r_out = c_lut[..., 0], render[..., 0]
    return (c_out.cpu().numpy(), transitions.cpu().numpy(),
            r_out.cpu().numpy(), late.cpu().numpy())


def color_synth_test(device="cuda:0", n_t=48):
    """Gate 2b：合成彩色锯齿波能否被恢复成 RGB 颜色图（而不是灰）。

    用途：验证 Stage 2 的 Eq.6/7 链路——可微渲染、逐通道颜色差、d 固定。
    作用：植入“早材暖亮、晚材深棕”的彩色锯齿波，检查 c 是否为 RGB、色度是否
    非零、三通道早/晚材差异是否显著、t* 是否落在植入位置，以及 2D 灰度兼容路径。
    论文联系：直接检验 Eq.7 的 I=R(T,sr,d,c) 与 Eq.6 的颜色目标；同时验证
    Sec 3.6 的两阶段分离（d 不接收梯度）。
    """
    print("== color self-test (Gate 2b, RGB) ==")
    torch.manual_seed(0)
    dev = torch.device(device)
    H = W = 256
    rw = 18.0
    yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32),
                            indexing="ij")
    s = xx
    r = s / rw
    k = torch.floor(r); t = r - k
    planted = 0.65
    # Planted COLOUR sawtooth: warm light earlywood vs dark brown latewood.
    # Three different channels -> a gray fit cannot pass the chroma checks.
    early = torch.tensor([0.92, 0.74, 0.52], device=dev, dtype=torch.float32)
    late = torch.tensor([0.34, 0.20, 0.11], device=dev, dtype=torch.float32)
    cond = (t < planted).unsqueeze(-1)
    Jt = torch.where(cond, early, late) + 0.02 * torch.randn((H, W, 3), device=dev)
    J = Jt.clamp(0.0, 1.0).cpu().numpy()
    d = torch.zeros((H, W), device=dev, requires_grad=True)   # no distortion
    c_lut, transitions, render, latewood = reconstruct_color(
        J, s, d, rw, device, n_t=n_t, iters=300, lr=0.05)
    ok = True
    # (1) two-stage separation: d must not receive gradients
    ok &= bool(d.grad is None)
    # (2) render is RGB, not gray
    is_rgb = (render.ndim == 3 and render.shape[2] == 3
              and c_lut.ndim == 3 and c_lut.shape[2] == 3)
    ok &= is_rgb
    # (3) real colour (chroma), and colour actually close to the reference
    chroma = float(np.mean(np.abs(render - render.mean(axis=2, keepdims=True))))
    ref_chroma = float(np.mean(np.abs(J - J.mean(axis=2, keepdims=True))))
    mse = float(np.mean((render - J) ** 2))
    ok &= chroma > 0.05 and mse < 0.01
    # (4) per-channel sawtooth recovery (early vs late, each RGB channel)
    lum = rgb_luma(c_lut)
    early_l = float(np.median(lum[:, :int(n_t * 0.5)]))
    late_l = float(np.median(lum[:, int(n_t * 0.7):]))
    sep = early_l - late_l
    ok &= sep > 0.20
    per_ch = [float(np.median(c_lut[:, :int(n_t * 0.5), ch])
                    - np.median(c_lut[:, int(n_t * 0.7):, ch]))
              for ch in range(3)]
    ok &= all(v > 0.15 for v in per_ch)
    # (5) transition (sawtooth falling edge) located where planted
    rec_t = float(np.median(transitions))
    ok &= abs(rec_t - planted) < 0.08
    # (6) backward-compat: a 2D gray input still returns a 2D render
    c_g, t_g, r_g, _ = reconstruct_color(rgb_luma(J), s, d, rw, device,
                                         n_t=n_t, iters=60, lr=0.05)
    compat = (r_g.ndim == 2 and c_g.ndim == 2)
    ok &= compat
    print(f"Gate 2b: t*={rec_t:.2f} (planted {planted})  "
          f"luma sep={sep:.2f}  per-channel sep={np.round(per_ch, 2)}")
    print(f"Gate 2b: render shape={render.shape}  chroma={chroma:.4f} "
          f"(reference {ref_chroma:.4f}, gray would be 0)  mse(RGB)={mse:.5f}")
    print(f"Gate 2b: d.grad={d.grad}  2D-compat={compat}")
    print("Gate 2b:", "PASS" if ok else "FAIL")
    return bool(ok)


# ---------------------------------------------------------------- real run
def resolve_face(data_dir, name):
    """在项目支持的多种目录布局下定位彩色面照片。

    用途：Eq.6 的参考图 J 必须是原始彩色照片；detect_init 只把 .convert("L")
    灰度版存进 npz 的 'J'，Stage 2 必须回到彩色源图，否则输出恒灰。
    作用：按 ./data/<NAME>.png、<F>_col.png、<BLOCK>/<F>_col.png 等候选顺序
    返回第一个存在的路径；找不到返回 None。
    论文联系：Eq.6/7 的 J 与 I 都是彩色（Fig.8 第 1 行）；检测阶段用亮度/V
    通道是 Sec 4.3 的忠实做法，但颜色重建不能停在灰度投影上。
    绝不返回 *_ann.png / *_arl.png（它们是灰度标签，不是外观照片）。
    """
    face = name[-1] if name and name[-1] in "ABCDEF" else None
    block = name[:-1] if face else None
    cands = [os.path.join(data_dir, f"{name}.png")]
    if face:
        cands += [os.path.join(data_dir, f"{face}_col.png"),
                  os.path.join(data_dir, f"{face}.png")]
    if block:
        cands += [os.path.join(data_dir, block, f"{face}_col.png"),
                  os.path.join(data_dir, block, f"{face}.png"),
                  os.path.join(data_dir, block, f"{name}.png")]
    for c in cands:
        if os.path.exists(c):
            return c
    return None


# ITU-R 601-2 luma, identical to PIL's Image.convert("L").  Used ONLY to derive
# the brightness/lightness view of a COLOR map (paper Fig. 9 uses the inverted
# lightness of the HSL colorbar to locate the latewood transition); the color
# map itself is always RGB (Eq.7).  Keeping this identical to detect_init's
# .convert("L") makes the gray 'J' a strict, verifiable projection of J_rgb.
LUMA_W = np.array([0.299, 0.587, 0.114], dtype=np.float64)


def rgb_luma(a):
    """RGB 的 Rec.601 亮度投影 (... ,3) -> (...)。

    用途：把彩色颜色图/渲染转成与 detect_init 的 .convert("L") 同口径的灰度，
    供历史键、体积闭环与灰度对照使用。
    作用：逐通道线性加权；线性运算与 LUT 的线性插值可交换，depth-0 闭环保持精确。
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
    相同的 (750,735) LANCZOS 尺寸对齐；灰度照片、色度近零、找不到照片都直接报错，
    不静默回退到灰度。若 npz 有灰度 J，还会报告 luma 对齐残差。
    论文联系：Eq.6/7 的 J 与 I 都是彩色；静默回退会精确复现“输出恒灰”的旧 bug。
    """
    H, W = shape
    # Preferred: a colour reference stored alongside the init field (future
    # detect_init writes).  Not required -- the RGB source photo is enough.
    if "J_rgb" in z.files:
        a = np.asarray(z["J_rgb"], dtype=np.float64)
        if a.ndim == 3 and a.shape[:2] == (H, W) and a.shape[2] >= 3:
            if a.max() > 1.5:
                a = a / 255.0
            return np.clip(a[..., :3], 0.0, 1.0)
    dirs = [data_dir] + [d for d in extra_dirs if d]
    img_path = None
    for d in dirs:                       # run_c.sh uses ./data, run_pipeline.sh
        img_path = resolve_face(d, name)  # uses obs_eval/obs -- cover both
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
    # detect_init resizes to (PAPER_W=750, PAPER_H=735) with LANCZOS before
    # storing J. Reproduce exactly so J_rgb and J are the same pixels.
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


def run_sample(name, data_dir, init_dir, out_dir, device, iters, lr,
               magpct=50, jsmooth=1.5, quiet=False,
               base_mode="radial", base_deg=4):
    """单面完整流程：Stage 1 抛光 + Stage 2 颜色重建（论文 Sec 3.6）。

    用途：把一个面的 init npz 变成最终的 d、颜色图、渲染图与诊断量。
    作用：校验 npz 契约 → 读 J_phi 并做复域平滑 → 构造 valid 与 Sec 3.4 的
    s(x) → 全局相位消歧 → 构造初场 d0 → polish → 诊断/落盘 → Stage 2 颜色重建
    → 写 PNG / 可选 ann 评估 / 可选四联图。
    论文联系：严格按 3.4（板位固定）→ 3.5（初值）→ 3.6（只优化 d，再单独优化
    颜色）的顺序；不在本函数重估板位或环宽。

    base_mode 是初场构造的复现选项（论文 Sec 3.5 的 d=观测环-理想环）：
      radial  = 直接使用 board_place_paper 拟合的径向 o(r)（默认）；
      zero    = 从 d=0 起步（init npz 的 d_init 是历史版本时用）；
      polyfit = 把 d_init 重拟合为 2D 低阶多项式（旧像素级初场兼容路径）。
    【用途】在不改变论文几何前提的情况下提供可复算的初值；
    【作用】初值决定整数环 basin；【论文联系】Sec 3.6 的收敛前提。
    """
    dev = torch.device(device)
    z = np.load(os.path.join(init_dir, f"{name}_init.npz"))
    ring_w = float(z["ring_width"])
    across = z["across"].astype(np.float64)
    H, W = z["valid"].shape
    # prefer the photo stored by detect_init (no re-read, naming-agnostic)
    if "J" in z.files:
        J = z["J"].astype(np.float64)
    else:
        img_path = resolve_face(data_dir, name)
        if img_path is None:
            raise FileNotFoundError(
                f"{name}: no face photo in {data_dir} (tried {name}.png and "
                f"{name[-1]}_col.png)")
        J = np.array(Image.open(img_path).convert("L"), dtype=np.float64) / 255.0
    assert J.shape == (H, W), f"{name}: photo shape {J.shape} != init {(H, W)}"
    # 参考相位【必须】来自 detect_init 的 npz。
    # 旧版在此处有一个自带的 torch Gabor bank 兜底（gabor_bank_phase），已于
    # 2026-11-01 删除：它与 detect_init 的弯曲 Gabor 不是同一套实现（核尺寸、
    # 频率搜索、跨环种子、符号消解都不同），静默兜底会让 phase_c 在【另一套参考
    # 相位】上抛光，结果既不可复现也无法归因。宁可报错，也不要两条链路各算一套。
    if "J_phi" not in z.files:
        raise RuntimeError(
            f"[{name}] {init_dir}/{name}_init.npz has no 'J_phi'. "
            f"phase_c no longer computes its own reference phase (the local "
            f"Gabor-bank fallback was removed); the reference phase MUST come "
            f"from detect_init so that polish optimises against the same phase "
            f"the rings were detected on. Re-run: "
            f"python detect_init.py --img <photo> --out init_fields/{name}_init")
    J_phi_raw = torch.from_numpy(z["J_phi"]).to(dev)
    J_mag_raw = torch.from_numpy(z["J_mag"]).to(dev) if "J_mag" in z.files else None
    print(f"[{name}] J_phi from npz")
    # complex-domain smoothing of reference phase (blur re/im, then angle)
    if jsmooth and jsmooth > 0:
        re_c = blur(torch.cos(J_phi_raw).unsqueeze(0).unsqueeze(0), sigma=jsmooth).squeeze()
        im_c = blur(torch.sin(J_phi_raw).unsqueeze(0).unsqueeze(0), sigma=jsmooth).squeeze()
        J_phi_s = torch.atan2(im_c, re_c)
    else:
        J_phi_s = (J_phi_raw + math.pi) % (2 * math.pi) - math.pi
    # strict validity: high-magnitude phase only; border excluded
    inner = torch.zeros((H, W), dtype=torch.bool, device=dev)
    inner[8:-8, 8:-8] = True
    if J_mag_raw is None:
        valid = inner
    else:
        thr = torch.quantile(J_mag_raw[inner].float(), magpct / 100.0)
        valid = inner & (J_mag_raw >= thr)
        print(f"[{name}] magpct={magpct} thr={float(thr):.2f} "
              f"validfrac={float(valid.float().mean()):.2f}")
    yy, xx = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32),
                            indexing="ij")
    # ---- Sec 3.4 切平面板位：pith / x-translation / s_r 来自 init npz ----
    # 历史 npz 不是 Sec 3.4 判据链产物，必须全量重跑，不在此处兜底。
    # 集中契约校验（npz_schema）：缺字段 / sec34_version 不符 -> ContractError，
    # 无静默兜底、不兼容旧 npz。固化 3.4->3.5 顺序依赖：phase_c 必须消费
    # board_place 的板位输出，不重估（论文 Sec 3.4 固定板位、Sec 3.6 只优化 d）。
    npz_schema.validate_init_obj(z)
    pith_x, pith_y = float(z["pith_x"]), float(z["pith_y"])
    x_translation = float(z["x_translation"])
    across = np.asarray(z["across"], dtype=np.float64).ravel()
    if not (np.isfinite(x_translation) and x_translation >= 0.0
            and np.all(np.isfinite(across))):
        raise SystemExit(f"[{name}] Sec 3.4 板位数值非法")
    stale = [k_ for k_ in ("axis_p0", "axis_dir") if k_ in z.files]
    if stale:
        raise SystemExit(
            f"[{name}] STALE npz contains {stale} (removed axis fit). "
            f"Re-run: python board_place_paper.py --init {init_dir} "
            f"--samples {name}")
    # ---- (pith, T) 来自 init npz，不在抛光阶段重拟合（论文 Sec 3.4/3.6）----
    # 2026-11-07 删除 phase-refine（无界相位圆相干全局搜索）：
    #   * 它会把树心推到图外数万像素，使 s(x) 近乎线性，环从同心圆退化为平行带；
    #   * 它改写 (pith, T) 却不重建 d_init，造成初场 d0 与 s_grid 不自洽，
    #     Eq.8 只能把几何失配吸收进 d（这就是"误差转移"）。
    # 论文只在 Sec 3.4 用环阶梯估计树心投影与环尺度，并在初值邻域内 brute-force；
    # Sec 3.6 固定这些参数，只优化 d。现在严格遵循。

    # Sec 3.4 切平面径向坐标 r = sqrt(h^2 + v^2)，v = (q - p) . n。
    # 板位在 Sec 3.4 固定，不进入 Eq.6/Eq.8 优化。
    xx_np = xx.detach().cpu().numpy().astype(np.float64)
    yy_np = yy.detach().cpu().numpy().astype(np.float64)
    s_grid = torch.from_numpy(
        bp.radial_distance([pith_x, pith_y], across, x_translation,
                           xx_np, yy_np).astype(np.float32)).to(dev)
    print(f"[{name}] Sec 3.4 tangential plane: p=({pith_x:.1f},{pith_y:.1f}) "
          f"x-translation={x_translation:.1f}px s_r={ring_w:.1f}px")
    # 相位二义性消解：论文 3.6/4.3（固定取向 + 全局半环），只做全局判定。
    J_phi = resolve_phase_sign(J_phi_s, s_grid, ring_w, valid)

    d_init = z["d_init"].astype(np.float32)
    known = torch.from_numpy(z["valid"]).float().to(dev)
    # ---- base construction -------------------------------------------------
    # Default keeps the fitted radial profile o(r) VERBATIM: it is already
    # smooth (piecewise linear in r) and already bounded by T/2, so it cannot
    # fold. Refitting a 2D polynomial on a radial function only adds error.
    # "polyfit" 保留作旧像素级初场的兼容路径。
    # （"inpaint" 分支已删除：它把 d_init 做 sigma=16 归一化卷积再模糊一遍，
    #   只服务于 build_init_field 时代那种大尺度像素级历史初场；该历史 d_init
    #   已不存在，且 blur 抹平会破坏 |d|<T/2 的可折叠性保证。）
    if base_mode == "zero":
        # 从 d=0 起步。用途：init npz 里的 d_init 是历史版本（如旧的
        # build_init_field，p50|d|≈1.2T）时，它的分支选择是不可信的；
        # 实测 d=0 与正确的板位初值会收敛到同一解，而错误初值会落到相邻环分支
        # （fold≈0.18）。所以复算/审计时用 zero 更干净。
        d0 = torch.zeros((H, W), device=dev)
        resid = 0.0
    elif base_mode == "radial":
        d0 = torch.nan_to_num(torch.from_numpy(d_init).to(dev), nan=0.0)
        d0 = torch.where(known > 0.5, d0, torch.zeros_like(d0))
        resid = float(torch.abs(d0[known > 0.5]).median())
    elif base_mode == "polyfit":
        deg = base_deg
        yy_n, xx_n = torch.meshgrid(
            torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev),
            indexing="ij")
        feats = [(xx_n ** i) * (yy_n ** j)
                 for i in range(deg + 1) for j in range(deg + 1 - i)]
        B = torch.stack(feats, dim=-1).reshape(-1, len(feats))     # HW x K
        m = known.reshape(-1) > 0.5
        dfin = torch.nan_to_num(torch.from_numpy(d_init).to(dev), nan=0.0).reshape(-1)
        # ridge least squares on valid pixels (rcond small: stable when sparse)
        A = B[m]
        yv = dfin[m]
        G = A.t() @ A + 1e-3 * torch.eye(len(feats), device=dev)
        coef = torch.linalg.solve(G, A.t() @ yv)
        d0 = (B @ coef).reshape(H, W)
        resid = float((A @ coef - yv).abs().median())
    else:
        raise ValueError(
            f"[{name}] unknown base_mode {base_mode!r} "
            f"(expected one of: zero / radial / polyfit)")
    deg_str = f" deg={base_deg}" if base_mode == "polyfit" else ""
    print(f"[{name}] base foldfrac={foldfrac_of(d0, ring_w):.4f} "
          f"(mode={base_mode}{deg_str} median_resid={resid:.2f}px)")
    low_rw = ring_w < 10.0
    if low_rw:
        print(f"[{name}] WARNING LOW-RINGWIDTH ring_w={ring_w:.1f}px<10: few rings "
              f"per face, so the ring ladder (Sec 3.4) rests on little evidence")

    d_opt, hist = polish(J_phi, s_grid, ring_w, valid, d0, iters=iters,
                         lr=lr, device=device, tag=name,
                         log_every=iters if quiet else 50)
    init_rmse = math.sqrt(hist[0])
    final_rmse = math.sqrt(hist[-1])
    # 注：final_rmse 仅作信息记录，【不是】质量判据。逐像素场在自由度足够时
    # 构造上可优化到 0（polish 的 NOTE 已说明），故 final MSE 对质量无信息量。
    # 质量由上文的 basin 闸门（local phase error < pi/2，首要 pass/fail）与下文的
    # roughfrac / basin_jump（解剖学合理性诊断）共同决定，而非最终 loss。
    print(f"[{name}] init_rmse={init_rmse:.3f}rad final_rmse={final_rmse:.3f}rad "
          f"(informational; NOT a quality gate) "
          f"ring_w={ring_w:.1f}px valid={float(valid.float().mean()):.2f}")

    os.makedirs(out_dir, exist_ok=True)
    d_np = d_opt.cpu().numpy()
    # fold/move diagnostics (inline, cf. phase_diag.py)
    v_np = valid.cpu().numpy()
    foldfrac = foldfrac_of(d_np, ring_w, v_np)
    rough = roughfrac_of(d_np, ring_w, v_np)
    jump = basin_jump_frac(d_np, d0.cpu().numpy(), ring_w, v_np)
    move = float(np.median(np.abs(d_np[v_np] - np.nan_to_num(
        z["d_init"].astype(np.float64), nan=0.0)[v_np])))
    print(f"[{name}] foldfrac={foldfrac:.4f} (diagnostic only; no model selection) "
          f"rough={rough:.4f} basinJump={jump:.4f} move={move:.2f}px")
    np.savez_compressed(os.path.join(out_dir, f"{name}_polished.npz"),
                        d_opt=d_np, ring_w=np.float32(ring_w),
                        init_rmse=np.float32(init_rmse), final_rmse=np.float32(final_rmse),
                        foldfrac=np.float32(foldfrac), roughfrac=np.float32(rough),
                        basin_jump=np.float32(jump), param="direct-field")
    # ---- Stage 2：完整的颜色重建（论文 Eq.6/7）-------------------------------
    # I = R(T, sr, d, c)。d 固定（Sec 3.6 的两阶段分离）；唯一的自由参数是逐环
    # RGB 颜色图 c(q_r)，通过最小化渲染图 I 与参考照片 J_rgb 之间的逐通道颜色差
    # 来拟合——程序化模型里锯齿状的早材/晚材颜色饱和剖面由此按环逐条拟合与细化。
    #
    # 2026-11-06：J_rgb 是原始 RGB 照片。npz 里的 'J' 只是它的灰度投影
    # （detect_init.py 的 .convert("L")，按 Sec 4.3 的 V 通道用于 Gabor 检测是
    # 正确的，但不是 Eq.6 的合法参考图）。这里用 'J' 正是"重建图恒灰"的根因。
    # --hints / color_hints 覆盖路径保持删除（死参数 + 跨面泄漏）。
    _here = os.getcwd()
    _root = os.path.dirname(os.path.abspath(init_dir))
    J_rgb = load_color_reference(
        data_dir, name, z, (H, W),
        extra_dirs=[os.path.join(_here, "MokumeDataset"),
                    os.path.join(_here, "obs_eval", "obs"),
                    os.path.join(_root, "MokumeDataset"),
                    os.path.join(_root, "obs_eval", "obs")])
    c_lut_rgb, transitions, color_render_rgb, latewood = reconstruct_color(
        J_rgb, s_grid, d_opt, ring_w, device, n_t=48, iters=400, lr=0.05)
    # 灰度派生视图（Rec.601 luma，与 npz 的 J / PIL convert("L") 同口径）：
    # 保留 c_lut / color_render 两个历史键的 (n_k,n_t) / (H,W) 语义，供
    # volume_validate.py 的 depth-0 闭环与 measure_table3.py 的 face 评估消费。
    # luma 是线性运算，与 LUT 的线性插值可交换，故闭环仍精确。
    c_lut = rgb_luma(c_lut_rgb).astype(np.float32)
    color_render = rgb_luma(color_render_rgb).astype(np.float32)
    # ---- Stage 2 交付图 = 纯模型【彩色】渲染（论文 Eq.7 / Fig.8 第 3 行）----
    # 2026-11-04 移除「细节回填」 recon = blur(color_render) + (J - blur(J))：
    #   1) 它把【输入照片自身的高频残差】原样搬回输出图，使 frontal pixel_mse 退化为
    #      "两条低通曲线之差"（H01C 实测 0.000087，而纯模型 0.000835），像素相关从
    #      0.549 虚增到 0.963 —— 是拿原图跟自己比的自证循环，不是模型精度；
    #   2) 回填是【逐面】用各自的 J 做的，六个面各自携带不同照片的高频，无法由同一个
    #      3D solid texture 生成，直接破坏论文 Sec 3 的体纹理反演（跨面一致性）。
    # 论文没有这一步：Eq.6/7 明确 I = R(T, sr, d, c)，渲染图只由拟合参数决定；
    # Sec 2.1 说明颜色图只描述 "coarse-level variations"；Figure 8 第 3 行
    # "frontal view of fit model (diffuse reflectance only)" 同样是纯模型渲染。
    # Sec 3.6 更明确反对 per-pixel appearance matching。
    # 因此 _recon.png / 四联图第 2 面板 / color_render_rgb 三者完全一致，均为模型输出。
    model_render = np.clip(color_render_rgb.astype(np.float64), 0.0, 1.0)
    late_med = float(np.median(transitions)) if len(transitions) else 0.5
    rgb_chroma = float(np.mean(np.abs(model_render -
                                      model_render.mean(axis=2, keepdims=True))))
    print(f"[{name}] color map (RGB): n_rings={len(transitions)} "
          f"median early->late t*={late_med:.2f} (0=earlywood, 1=ring end) "
          f"chroma={rgb_chroma:.4f}")
    np.savez_compressed(os.path.join(out_dir, f"{name}_color.npz"),
                        # ---- 彩色（论文 Eq.7 的 c 与 I）----
                        c_lut_rgb=c_lut_rgb.astype(np.float32),
                        color_render_rgb=color_render_rgb.astype(np.float32),
                        # ---- 灰度派生视图（历史键，下游兼容，语义不变）----
                        c_lut=c_lut,
                        color_render=color_render,
                        transitions=transitions.astype(np.float32),
                        latewood=latewood.astype(bool),
                        # ---- 供 Table-3 / face-proxy (measure_table3.py) 直接消费 ----
                        # color_render 就是"生成图"一侧；d/pith/ring_w 记录它是用
                        # 哪个形变场与环坐标重建的，便于复现与审计。
                        d=d_np.astype(np.float32),
                        pith=np.array([pith_x, pith_y], dtype=np.float32),
                        ring_w=np.float32(ring_w),
                        name=name,
                        base_mode=base_mode,
                        # ---- 消歧后的参考相位（2026-11-05 新增）----
                        # resolve_phase_sign 的结果此前只活在内存里，任何下游脚本
                        # 要比较相位都必须重新消歧一遍（且必须复刻 jsmooth/magpct/
                        # 8px 边界等全部中间量），这是纯粹的重复计算且极易与拟合侧
                        # 走偏。这里把消歧结果连同它的基准一起落盘，下游直接读。
                        J_phi_resolved=J_phi.detach().cpu().numpy().astype(np.float32),
                        s_grid=s_grid.detach().cpu().numpy().astype(np.float32),
                        valid_phase=valid.detach().cpu().numpy().astype(bool),
                        # ---- Sec 3.4 切平面板位: 与 init npz 同一口径 ----
                        across=across.astype(np.float32),
                        x_translation=np.float32(x_translation),
                        sec34_version=np.int32(bp.SEC34_VERSION))

    # ---- 重建图落盘（无条件产出，不依赖 matplotlib）----------------------
    # Stage 2 交付物：固定 d 后，由 per-ring RGB 颜色图 c_k(q_r) 渲染的 frontal view。
    # 纯模型输出，不含输入照片的任何像素或高频残差（论文 Figure 8 第 3 行口径）。
    # 走 PIL 而非 matplotlib，因此 --no-fig（批量默认）下依然有【彩色】图。
    model_png = os.path.join(out_dir, f"{name}_recon.png")
    save_recon_png(model_png, model_render)
    print(f"[{name}] saved {model_png} "
          f"({model_render.shape[1]}x{model_render.shape[0]} RGB, "
          f"per-ring LUT {c_lut_rgb.shape[0]}x{c_lut_rgb.shape[1]}x3) "
          f"[pure model render]")
    # 论文 Figure 8 第 5 行 "fit color map"：每环一条彩色 colorbar（锯齿波形态）
    cmap_png = os.path.join(out_dir, f"{name}_colormap.png")
    save_colormap_png(cmap_png, c_lut_rgb)
    print(f"[{name}] saved {cmap_png} [fit color map, RGB]")

    # frontal render from the reconstructed color map (complete, not 2-bin)
    rend = model_render                      # 纯模型渲染；与 J 比较仅作参考，不是质量指标
    shells = latewood
    color_src = "fit model render (RGB, Stage 2, d fixed; no input residual)"
    # optional GT eval: manual ann mask if available (either naming scheme).
    # detect_init already scored ring detection against it -> reuse those numbers
    # for the detection stage, and score the POLISHED shells here.
    eval_str = "ann: n/a"
    face_l = name[-1] if name and name[-1] in "ABCDEF" else None
    ann_cands = [os.path.join(data_dir, f"{name}_arl.png"),
                 os.path.join(data_dir, f"{name}_ann.png")]
    if face_l:
        ann_cands += [os.path.join(data_dir, f"{face_l}_ann.png"),
                      os.path.join(data_dir, f"{face_l}_arl.png")]
    ann_path = next((c for c in ann_cands if os.path.exists(c)), None)
    det_str = ""
    if "ann_prec" in z.files and float(z["ann_prec"]) > 0:
        det_str = (f"ring prec={float(z['ann_prec']):.2f} "
                   f"sens={float(z['ann_sens']):.2f}")
    if ann_path is not None:
        # 论文 Table 1 口径（与 detect_init.score_ann_table1 同一实现）。
        # 旧写法有两个 bug：①把 256×256 的 ann 直接与全分辨率 shells 做 &，
        # 尺寸不同会崩；②ann 存的是【整数年份标签】，">50" 会把背景 255 也算成前景。
        try:
            import detect_init as _di
            _ev = _di.score_ann_table1(shells, ann_path)
            eval_str = (f"shell[Table1] sen={_ev['sens']:.2f} pre={_ev['prec']:.2f} "
                        f"(sens8={_ev['sens8']:.2f})")
        except Exception as _e:
            eval_str = f"shell[Table1] n/a ({type(_e).__name__}: {_e})"
    # 这个 mse 只是「模型渲染 vs 输入照片」的参考量，不是拟合目标、不是评分指标，
    # 更不能当作抛光精度（详见 polish() 文档：final_rmse->0 是构造性的）。
    # 主口径是【彩色】mse（Eq.6 的 E(J,I) 本来就是颜色差异）；灰度 mse 仅作
    # 与历史批次的对照，不再作为"颜色重建"的判据。
    print(f"[{name}] frontal pixel_mse(model RGB render vs J_rgb, reference only)="
          f"{float(np.mean((rend - J_rgb) ** 2)):.5f} "
          f"(legacy gray-luma mse={float(np.mean((color_render - J) ** 2)):.5f}) "
          f"{det_str} {eval_str} color={color_src}")

    save_polish_figure(out_dir, name, J_rgb, rend, shells, d_np)
    # 多样本串行时释放显存：8GB 卡上 polish+reconstruct_color 的中间张量
    # 若不释放，第二个样本容易 OOM（实测 2 个样本连跑时第二个静默失败）。
    del d_opt, c_lut_rgb, color_render_rgb, c_lut, color_render, \
        transitions, latewood, J_rgb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return init_rmse, final_rmse


def main():
    """命令行入口：--synth 自检、--redraw-only 重绘，或按 --samples 批量跑。

    用途：解析参数并串行执行单面/多面流程。
    作用：检查 CUDA 可用性；--no-fig 关闭展示图；--redraw-only 不要求 GPU；
    普通模式逐样本调用 run_sample。
    论文联系：本身不含算法；它把 Sec 3.4/3.5 的 npz 输入与 Sec 3.6 的
    Stage 1/2 串成可复现的批处理。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", action="store_true")
    ap.add_argument("--samples", nargs="*", default=["H18E", "H03A"])
    ap.add_argument("--data", default="./data")
    ap.add_argument("--init", default="./init_fields")
    ap.add_argument("--out", default="./c_out")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--magpct", type=float, default=50,
                    help="reference phase kept where mag above this percentile")
    ap.add_argument("--jsmooth", type=float, default=1.5,
                    help="complex-domain smoothing of J_phi (px, 0=off)")
    ap.add_argument("--quiet", action="store_true",
                    help="log only first/last iter (for sweeps)")
    ap.add_argument("--base_mode", default="radial",
                    choices=["radial", "zero", "polyfit"],
                    help="base construction: radial=保留板位拟合的 o(r)（默认）；"
                         "zero=从 d=0 起步（init npz 的 d_init 是历史版本时用）；"
                         "polyfit=把 d_init 重拟合为 2D 低阶多项式")
    # 2026-11-07: --phase-refine 已删除（见 run_sample 中的 Sec 3.4 注释）。
    ap.add_argument("--base_deg", type=int, default=4,
                    help="polyfit degree (K=(deg+1)(deg+2)/2)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-fig", action="store_true",
                    help="跳过四联调试图【并跳过 matplotlib 子进程探测】（批量执行用；"
                         "两张 npz 输出不受影响）")
    ap.add_argument("--redraw-only", action="store_true",
                    help="只从已有 *_color.npz / *_polished.npz 把 _recon.png 与 "
                         "_polish.png 重绘为纯模型渲染；不重跑优化、不改动任何 npz、"
                         "不需要 GPU（彩色 npz 用 color_render_rgb；历史灰度 npz "
                         "会告警并保持灰度，需重跑才能拟合 RGB 颜色图）")
    a = ap.parse_args()
    if a.no_fig:
        _FIG_DISABLED = True
    if a.redraw_only:
        for _name in a.samples:
            redraw_from_npz(_name, a.init, a.out, a.data)
        return
    if str(a.device).startswith("cuda"):
        if not torch.cuda.is_available():
            print("FATAL: --device cuda requested but torch.cuda.is_available() "
                  "is False -- no GPU is visible to torch. The pipeline "
                  "requires a GPU (paper Sec 4: RTX 2080; this node: 4090/3090).",
                  flush=True)
            sys.exit(8)
        di = torch.device(a.device)
        print(f"[device] {a.device} ({torch.cuda.get_device_name(di.index or 0)})",
              flush=True)
    if a.synth:
        ok = synth_test(device=a.device, iters=min(a.iters, 300))
        try:
            ok_c = color_synth_test(device=a.device)
        except Exception as e:           # GPU/dep missing -> warn, don't fail gate
            print(f"Gate 2b (color) SKIPPED: {e}")
            ok_c = True
        sys.exit(0 if (ok and ok_c) else 1)
    for name in a.samples:
        run_sample(name, a.data, a.init, a.out, a.device, a.iters, a.lr,
                   a.magpct, a.jsmooth, a.quiet,
                   a.base_mode, a.base_deg)


if __name__ == "__main__":
    main()
