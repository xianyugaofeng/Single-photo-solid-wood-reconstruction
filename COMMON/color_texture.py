"""Sec 3.6 Stage 2 / Eq.6-7：逐环 RGB 颜色图 c_k(q_r) 与纯模型渲染。"""
import math
import os
import numpy as np
import torch

from data_utils.image_io import (load_color_reference, rgb_luma,
                                 save_colormap_png, save_recon_png)
from .params import ColorParams, resolve_device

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


class _FieldsView:
    """让 load_color_reference 能读取 DataInstance.fields。"""

    def __init__(self, fields):
        self._f = fields
        self.files = list(fields)

    def __getitem__(self, key):
        return self._f[key]

    def __contains__(self, key):
        return key in self._f


class ColorReconstructor:
    """Sec 3.6 Stage 2 / Eq.6-7：固定 d，拟合逐环 RGB 颜色图。"""

    def __init__(self, params=None, device="auto"):
        self.params = params or ColorParams()
        self.device = resolve_device(device)

    def reconstruct(self, inst, data_dir=".", out_dir="."):
        p = self.params
        H, W = inst.shape
        rw = float(inst.fields["ring_width"])
        s_grid = torch.as_tensor(inst.fields["s_grid"],
                                 device=torch.device(self.device))
        d = torch.as_tensor(inst.fields["d_opt"],
                            device=torch.device(self.device))
        J_rgb = load_color_reference(
            data_dir, inst.name, _FieldsView(inst.fields), (H, W))
        c_lut_rgb, transitions, render_rgb, latewood = reconstruct_color(
            J_rgb, s_grid, d, rw, self.device, n_t=p.n_t, iters=p.iters,
            lr=p.lr, min_cnt=p.min_cnt, smooth_w=p.smooth_w)
        c_lut = rgb_luma(c_lut_rgb).astype(np.float32)
        color_render = rgb_luma(render_rgb).astype(np.float32)
        inst.fields.update(
            c_lut_rgb=c_lut_rgb.astype(np.float32),
            color_render_rgb=render_rgb.astype(np.float32),
            c_lut=c_lut, color_render=color_render,
            transitions=transitions.astype(np.float32),
            latewood=latewood.astype(bool),
            d=np.asarray(inst.fields["d_opt"], dtype=np.float32),
            pith=np.asarray(inst.fields["pith"], dtype=np.float32),
            ring_w=np.float32(rw))
        os.makedirs(out_dir, exist_ok=True)
        save_recon_png(os.path.join(out_dir, f"{inst.name}_recon.png"),
                       np.clip(render_rgb, 0.0, 1.0))
        save_colormap_png(os.path.join(out_dir, f"{inst.name}_colormap.png"),
                          c_lut_rgb)
        return inst
