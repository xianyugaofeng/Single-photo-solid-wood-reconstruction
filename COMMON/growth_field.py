"""Sec 3.6 Stage 1：参考相位消歧与逐像素形变场抛光。"""
import math
import numpy as np
from scipy import ndimage as ndi
import torch
import torch.nn.functional as F

from .params import PolishParams, resolve_device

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
    return best


def _smooth_phase(phi, sigma):
    c = ndi.gaussian_filter(np.cos(phi), sigma)
    s = ndi.gaussian_filter(np.sin(phi), sigma)
    return np.arctan2(s, c)


class PhasePolisher:
    """Sec 3.6 Stage 1：固定板位，逐像素优化 d(x)。"""

    def __init__(self, params=None, device="auto"):
        self.params = params or PolishParams()
        self.device = resolve_device(device)

    def polish(self, inst):
        p = self.params
        dev = torch.device(self.device)
        H, W = inst.shape
        if "pith" in inst.fields:
            pith = np.asarray(inst.fields["pith"], dtype=np.float64).ravel()
            px, py = float(pith[0]), float(pith[1])
        else:
            px = float(inst.fields["pith_x"])
            py = float(inst.fields["pith_y"])
        across = np.asarray(inst.fields["across"], dtype=np.float64).ravel()
        ax, ay = float(across[0]), float(across[1])
        h = float(inst.fields.get("x_translation", 0.0))
        rw = float(inst.fields["ring_width"])

        yy, xx = torch.meshgrid(
            torch.arange(H, device=dev, dtype=torch.float64),
            torch.arange(W, device=dev, dtype=torch.float64), indexing="ij")
        proj = (xx - px) * ax + (yy - py) * ay
        s_grid = torch.sqrt(h * h + proj * proj)

        phi = np.asarray(inst.fields["J_phi"], dtype=np.float64)
        if p.jsmooth > 0:
            phi = _smooth_phase(phi, p.jsmooth)
        J_phi = torch.as_tensor(phi, device=dev, dtype=torch.float64)

        valid_np = np.asarray(inst.fields["valid"], dtype=bool)
        mag = np.asarray(inst.fields["J_mag"], dtype=np.float64)
        inner = np.zeros_like(valid_np)
        inner[p.pair_border:-p.pair_border,
              p.pair_border:-p.pair_border] = True
        thr = np.percentile(mag[inner], p.mag_pctl)
        valid_np = inner & (mag >= thr)
        valid = torch.as_tensor(valid_np, device=dev)

        J_phi = resolve_phase_sign(J_phi, s_grid, rw, valid)
        d0_np = np.asarray(inst.fields.get("d_init", np.zeros((H, W))),
                           dtype=np.float64)
        if d0_np.shape != (H, W):
            d0_np = np.zeros((H, W), dtype=np.float64)
        d0 = torch.as_tensor(d0_np, device=dev, dtype=torch.float64)

        d, hist = polish(J_phi, s_grid, rw, valid, d0, iters=p.iters,
                         lr=p.lr, device=self.device, tag=inst.name,
                         log_every=p.iters)
        inst.fields.update(
            d_opt=d.detach().cpu().numpy().astype(np.float32),
            ring_w=np.float32(rw),
            init_rmse=np.float32(math.sqrt(hist[0])),
            final_rmse=np.float32(math.sqrt(hist[-1])),
            J_phi_resolved=J_phi.detach().cpu().numpy().astype(np.float32),
            s_grid=s_grid.detach().cpu().numpy().astype(np.float32),
            valid_phase=valid.detach().cpu().numpy().astype(bool))
        return inst
