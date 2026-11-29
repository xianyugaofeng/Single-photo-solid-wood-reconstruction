#!/usr/bin/env python
# render_figs.py -- 从 *_init.npz 渲染两张方法示意图：
#   1) <tag>_gabor_phase.png      Gabor 滤波相位响应（论文风格：LUT 上色 + -π/0/π 色条 + 虚线环边界）
#   2) <tag>_detected_rings.png   检测到的年轮曲线（叠加在彩色照片上）
#
# 两张图共用同一套检测结果（npz 中保存的最终曲线），
# 因此"图"与"npz/指标"永远一致。
import argparse, os, shutil, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 复用检测阶段已落盘的最终曲线（curve_xy/curve_off），
# 保证渲染出的「检测环」== 检测器实际输出 == 评测掩码。
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from COMMON.ring_detection import unpack_curves

# 论文 "Gabor filter phase response" 图顶部色条的精确 LUT（从论文截图色条逐像素采样，
# 54 级下采样）。twilight 风格：灰蓝 -> 亮蓝 -> 紫 -> 暗紫 -> 酒红 -> 鲑红 -> 灰褐。
PAPER_LUT = np.array([
    (106,118,123), (171,194,204), (159,187,201), (148,180,198),
    (138,173,196), (128,165,195), (120,157,194), (113,149,192),
    (107,141,191), (103,132,189), ( 99,123,187), ( 97,114,185),
    ( 96,105,183), ( 95, 96,179), ( 94, 86,175), ( 94, 76,169),
    ( 93, 66,164), ( 92, 56,156), ( 90, 47,148), ( 87, 38,137),
    ( 83, 30,124), ( 77, 24,110), ( 71, 20, 97), ( 64, 18, 84),
    ( 58, 17, 72), ( 52, 17, 63), ( 50, 18, 57), ( 51, 18, 56),
    ( 57, 17, 58), ( 65, 18, 61), ( 74, 19, 65), ( 84, 21, 70),
    ( 94, 23, 73), (105, 26, 76), (116, 30, 78), (127, 35, 79),
    (136, 40, 80), (145, 47, 80), (153, 54, 80), (161, 63, 80),
    (168, 71, 80), (174, 80, 81), (179, 89, 83), (184, 98, 86),
    (188,108, 90), (192,118, 95), (195,128,102), (198,138,110),
    (200,148,120), (202,159,131), (205,168,144), (208,178,157),
    (211,187,171), (171,155,145),
], dtype=np.uint8)

def phase_to_rgb(phi, valid=None):
    """把 -π..π 的相位映射到论文色条 LUT（纯相位，不做幅度加权）——与论文图一致：
    颜色本身编码相位，环边界处正好是 φ=+π/2 对应的色相。"""
    L = len(PAPER_LUT)
    idx = np.clip(((phi + np.pi) / (2 * np.pi) * (L - 1)).astype(int), 0, L - 1)
    rgb = PAPER_LUT[idx]
    if valid is not None:
        rgb = rgb.copy()
        rgb[~valid] = 255          # 无效/低覆盖 -> 白（论文图里同样有白色噪声区）
    return rgb


def draw_dashed(draw, pts, dash=7.0, gap=6.0, color=(20, 20, 20), width=2):
    """按论文图的样子把检测到的环画成黑色虚线。"""
    if len(pts) < 2:
        return
    acc, on = 0.0, True
    prev = pts[0]
    for q in pts[1:]:
        seg = float(np.hypot(q[0] - prev[0], q[1] - prev[1]))
        if on:
            draw.line([prev, q], fill=color, width=width)
        acc += seg
        if acc >= (dash if on else gap):
            acc = 0.0
            on = not on
        prev = q


def render_paper_phase(phi, valid, rings, out_path):
    """论文 "Gabor filter phase response" 风格：顶部 -π/0/π 色条 + 相位彩图 + 虚线环边界。"""
    h, w = phi.shape
    rgb = phase_to_rgb(phi, valid)
    top = 64
    canvas = Image.new("RGB", (w, h + top), (255, 255, 255))
    canvas.paste(Image.fromarray(rgb), (0, top))
    dr = ImageDraw.Draw(canvas)
    try:
        fnt = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        fnt = ImageFont.load_default()
    # 色条
    L = len(PAPER_LUT)
    barw = int(w * 0.55); barx = (w - barw) // 2; bary, barh = 34, 10
    for i in range(barw):
        c = tuple(int(v) for v in PAPER_LUT[int(i / max(1, barw - 1) * (L - 1))])
        dr.line([(barx + i, bary), (barx + i, bary + barh)], fill=c)
    dr.text((barx - 38, bary - 6), "\u2212\u03c0", fill=(0, 0, 0), font=fnt)
    dr.text((barx + barw // 2 - 6, bary - 6), "0", fill=(0, 0, 0), font=fnt)
    dr.text((barx + barw + 10, bary - 6), "\u03c0", fill=(0, 0, 0), font=fnt)
    # 环边界虚线
    for r in rings:
        draw_dashed(dr, [(float(x), float(y) + top) for x, y in r])
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--col", default=None, help="彩色照片路径（年轮叠加底图）")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed-step", type=int, default=2)
    ap.add_argument("--plain-phase", action="store_true",
                    help="相位图改用纯 HSV 渲染（默认是论文风格：LUT 上色 + −π/0/π 色条 + 虚线环边界）")
    ap.add_argument("--extra-outdir", default=None,
                    help="可选：把两张图额外复制一份到该目录（通常是主结果目录 $OUT），"
                         "使其与 <tag>_polish.png 等已有产物并列纳入结果。不传时"
                         "输出位置与文件名与原来完全一致。")
    args = ap.parse_args()
    if args.extra_outdir:
        os.makedirs(args.extra_outdir, exist_ok=True)

    d = np.load(args.npz)
    phi = d["J_phi"].astype(np.float64)
    # 相位定义：J_phi 是论文式(2)-(4) 的原始相位（无偏移），环边界=+π/2。
    # 旧 npz（带 PHASE_OFFSET 时代）没有 phase_def 标记，层级差 π/2，必须重跑 detect。
    if "phase_def" not in d.files:
        print(f"[WARN] {os.path.basename(args.npz)} 缺少 phase_def 标记：相位层级与"
              f"当前 target=+π/2 相差 π/2，图上的年轮叠加会错位 —— 请重跑检测")
    mag = d["J_mag"].astype(np.float64)
    J = d["J"].astype(np.float64)
    valid = d.get("valid", None)
    H, W = phi.shape
    if valid is None:
        valid = np.ones((H, W), dtype=bool)
    valid = valid.astype(bool)
    os.makedirs(args.outdir, exist_ok=True)
    tag = args.tag or os.path.splitext(os.path.basename(args.npz))[0].replace("_init", "")

    # ---- Fig 1/2 共用同一个检测结果：先算环，再出图（顺序重要，Fig1 要叠加虚线环）----

    # ---- Fig 2: Detected rings —— 直接读取检测阶段落盘的最终曲线 ----
    # 这样渲染图 == 检测器真实输出 == 评分掩码，不会出现"图好看但与 npz/指标不符"的偏差。
    if "curve_xy" not in d.files or "curve_off" not in d.files:
        raise RuntimeError(f"[render_figs] {args.npz} 缺少 curve_xy/curve_off，"
                           f"请先用 1_detect_rings.py 生成")
    rings = unpack_curves(d["curve_xy"], d["curve_off"])
    n_pts = int(sum(len(r) for r in rings))
    print(f"loaded {len(rings)} ring curves, {n_pts} points (npz)", flush=True)

    # ---- Fig 1: Gabor phase response（论文风格：LUT + −π/0/π 色条 + 虚线环边界）----
    p1 = os.path.join(args.outdir, f"{tag}_gabor_phase.png")
    if getattr(args, "plain_phase", False):
        # 备选：纯 HSV 渲染（相位 -> hue，幅度 -> value）
        hue = ((phi + np.pi) / (2 * np.pi) * 179).astype(np.uint8)
        vmax = float(np.percentile(mag, 99)) + 1e-9
        val = (np.clip(mag / vmax, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(np.stack([hue, np.full_like(hue, 255), val], -1), "HSV").convert("RGB").save(p1)
    else:
        render_paper_phase(phi, valid, rings, p1)
    print("saved", p1, flush=True)

    if args.col and os.path.exists(args.col):
        base = np.array(Image.open(args.col).convert("RGB")).astype(np.uint8)
        if base.shape[0] != H or base.shape[1] != W:
            base = np.array(Image.fromarray(base).resize((W, H), Image.LANCZOS))
    else:
        # 无 --col（或路径无效）时的灰度底图：J 是 Gabor 响应强度，尺度可能是
        # [0,1] 归一化（新 npz）或 0-255（旧 npz），必须按分位数鲁棒归一化。
        # 历史教训：旧实现写死 J/255，新 npz 的 J∈[0.08,0.94] -> 底图全黑（H11B 实测）。
        if args.col:
            print(f"[render_figs] WARNING: --col 路径无效，退化为灰度底图: {args.col}",
                  flush=True)
        else:
            print("[render_figs] WARNING: 未提供 --col，退化为灰度底图（建议传照片路径）",
                  flush=True)
        jmax = float(np.percentile(J, 99)) + 1e-9
        g = np.clip(J / jmax, 0.0, 1.0)
        base = np.stack([(g * 255).astype(np.uint8)] * 3, -1)
    base = base.copy()
    base_img = Image.fromarray(base)
    draw = ImageDraw.Draw(base_img)
    rng = np.random.default_rng(0)
    colors = rng.integers(40, 255, size=(max(len(rings), 1), 3))
    for k, r in enumerate(rings):
        col = tuple(int(c) for c in colors[k % len(colors)])
        pts = [(float(x), float(y)) for x, y in r]
        for i in range(len(pts) - 1):
            draw.line([pts[i], pts[i + 1]], fill=col, width=1)
    p2 = os.path.join(args.outdir, f"{tag}_detected_rings.png")
    base_img.save(p2)
    print("saved", p2, flush=True)

    # ---- 产物校验 + 额外镜像到主结果目录（纳入结果）----
    # 不传 --extra-outdir 时只校验、不复制：输出位置、文件名与其它行为
    # 与原来逐位一致；phase_c 的 <tag>_polish.png 等已有图完全不受影响。
    for label, src in (("gabor_phase", p1), ("detected_rings", p2)):
        if not (os.path.isfile(src) and os.path.getsize(src) > 0):
            raise RuntimeError(f"[render_figs] {label} 未生成或为空: {src}")
        if args.extra_outdir:
            dst = os.path.join(args.extra_outdir, os.path.basename(src))
            shutil.copy2(src, dst)
            print("saved", dst, flush=True)
    print(f"[render_figs] {tag}: 2 figures ready "
          f"(gabor_phase + detected_rings)", flush=True)
    print(f"n_rings={len(rings)} image={W}x{H}", flush=True)


if __name__ == "__main__":
    main()
