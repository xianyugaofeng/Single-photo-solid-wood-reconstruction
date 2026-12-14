"""报告/出图工具：Table-3 感知指标 + 方法示意图渲染。

合并两个后处理脚本，共用 results/ 输出约定：
  table3  -> results/eval/table3.txt (+ csv)
  figs    -> results/figs/<NAME>_gabor_phase.png / _detected_rings.png

Table-3 的感知指标实现在 oblique/metrics.py；这里只做参数、表格组装与落盘。
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from COMMON.ring_detection import unpack_curves
from oblique.metrics import (TABLE3_COLUMNS, _ALL_IDX, _dists_alphas_betas,
                             _dists_core, assert_allowed_path, extract_features,
                             patch_pairs, run_appearance, run_pair,
                             swd2_of_layer, vgg_style_from_features)


# ============================ table3 helpers ============================
def aggregate_f1(init_dir, ann_dir=None, tol=3.0):
    """生长带 F1：复用 tools.eval 的论文口径，从最终曲线 + 标注现算。

    每个 <NAME>_init.npz 需要一个 <NAME>_ann.png（NAME = <BLOCK><FACE>）。
    标注目录默认与 init 同目录；传 --ann-dir 指向评测资产目录。
    缺标注的面跳过、不当 0，F1 = 2*sens1*prec_comp/(sens1+prec_comp)。
    """
    from . import eval as eval_mod

    files = sorted(glob.glob(os.path.join(init_dir, "*_init.npz")))
    S, P, F1, N = [], [], [], []
    for f in files:
        name = os.path.basename(f)[:-9]              # strip _init.npz
        ann = os.path.join(ann_dir or init_dir, name + "_ann.png")
        if not os.path.isfile(ann):
            continue
        try:
            r = eval_mod.eval_face(f, ann, tol=tol)
        except Exception:
            continue                                  # 单个面失败不拖垮整表
        sv, pv = r["sens1"], r["prec_comp"]
        if sv + pv <= 0:
            continue
        S.append(sv); P.append(pv); F1.append(2 * sv * pv / (sv + pv))
        N.append(name)
    return dict(n=len(S), available=bool(S),
                mean_sens=float(np.mean(S)) if S else 0.0,
                mean_prec=float(np.mean(P)) if P else 0.0,
                mean_f1=float(np.mean(F1)) if F1 else 0.0,
                per=list(zip(N, S, P, F1)))


# ---------------------------------------------------------------- 2. timing
def aggregate_timing(timing_file):
    """Parse _pipeline_timing.txt: '<FACE> detect_time=Xs' and '<FACE> phase_time=Xs'.
    单图秒数 (Table-3) = mean per-face TOTAL time (detect + phase/fit), seconds.
        This is the time to turn ONE input photo into its face model; the
        per-block adaptation cost is then 6 x 单图秒数 / 60 (= adapt_minutes).
    适配分钟数 = mean over blocks of (sum detect+phase over its 6 faces)/60 (min).
    per_image_seconds_detect is reported for transparency (detection-only portion).
    """
    detect, phase = {}, {}
    if not os.path.exists(timing_file):
        return None
    for ln in open(timing_file):
        m = re.search(r"(\S+)\s+detect_time=([\d.]+)s", ln)
        if m:
            detect[m.group(1)] = float(m.group(2)); continue
        m = re.search(r"(\S+)\s+phase_time=([\d.]+)s", ln)
        if m:
            phase[m.group(1)] = float(m.group(2))
    faces = sorted(set(detect) | set(phase))

    def block_of(name):
        m = re.match(r"([A-Za-z0-9]+?)([A-F])$", name)
        return m.group(1) if m else name

    block_faces = {}
    for fc in faces:
        block_faces.setdefault(block_of(fc), []).append(fc)
    per_image_detect = (float(np.mean([detect[f] for f in faces if f in detect]))
                        if detect else 0.0)
    per_image_total = (float(np.mean([detect.get(f, 0) + phase.get(f, 0)
                                      for f in faces])) if faces else 0.0)
    per_block_min = {b: sum(detect.get(f, 0) + phase.get(f, 0) for f in fs) / 60.0
                     for b, fs in block_faces.items()}
    res = dict(n_faces=len(faces), n_blocks=len(per_block_min),
               per_image_seconds_detect=per_image_detect,
               per_image_seconds_total=per_image_total,
               single_image_seconds=per_image_total,  # <-- Table-3 "单图秒数"
               adapt_minutes_per_block_mean=float(np.mean(list(per_block_min.values())))
               if per_block_min else 0.0,
               per_block_minutes=per_block_min)
    # Sanity guard: detect_time implausibly small while a phase step exists =>
    # run_pipeline SKIPPED the cached init npz and only timed the validity check.
    # The reported adaptation time would then be ~10x too low.
    if detect and per_image_detect < 5.0 and any(phase.values()):
        res["_timing_warning"] = (
            "detect_time avg %.2fs is implausibly small while phase_time is "
            "present -- run_pipeline likely SKIPPED the cached init npz and only "
            "timed the validity check. Re-run the pipeline with --no-skip (default "
            "for run_test.sh) to measure the REAL adaptation cost." % per_image_detect)
    return res





def _column_value(res, name):
    """把历史键名/中文占位字符串归一化为表列数值；缺失一律 None。

    旧输出把 F1 存成 dict、把未算的指标写成「待测(跳过)」字符串、把面代理
    存成 DISTS_face_proxy；这里统一收敛成标量或 None，避免表里出现假 0.0。
    """
    if name == "growth_band_F1":
        v = res.get("growth_band_F1")
        if isinstance(v, dict):
            return v.get("mean_f1") if v.get("n_faces", 0) > 0 else None
        return v
    if name == "single_image_seconds":
        return res.get("single_image_seconds",
                       res.get("per_image_seconds_total"))
    if name == "DISTS":
        v = res.get("DISTS", res.get("DISTS_face_proxy"))
    elif name == "VGG_SWD2":
        v = res.get("VGG_SWD2", res.get("VGG_SWD2_face_proxy"))
    else:
        v = res.get(name)
    if isinstance(v, str) or v is None:
        return None                      # "待测(跳过)" / "PENDING: ..." -> 缺失
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None  # nan / inf -> 缺失


def build_table3_row(res):
    """一次运行产出的完整 Table-3 行 + 每列状态（measured / missing）。"""
    row, meta = {}, {}
    for name, direction, unit, origin in TABLE3_COLUMNS:
        v = _column_value(res, name)
        row[name] = v
        meta[name] = dict(direction=direction, unit=unit, origin=origin,
                          status="measured" if v is not None else "missing")
    return row, meta


def write_table3_csv(path, row):
    """一行 CSV，列名与 TABLE3_COLUMNS 一致；缺失写空串。"""
    names = [c[0] for c in TABLE3_COLUMNS]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=names)
        w.writeheader()
        w.writerow({k: ("" if row[k] is None else row[k]) for k in names})


def format_table3_row(row, meta):
    lines = ["", "---- Table 3 row (single invocation) ----",
             "%-26s %-14s %-7s %s" % ("column", "value", "dir", "status")]
    for name, direction, unit, _ in TABLE3_COLUMNS:
        v = row[name]
        s = "NULL" if v is None else ("%.6g" % v)
        lines.append("%-26s %-14s %-7s %s%s" % (
            name, s, direction, meta[name]["status"],
            ("  [" + unit + "]") if unit else ""))
    return "\n".join(lines)


def table3(a):

    if a.selftest:
        _selftest()
        return

    assert_allowed_path("out", a.out)
    assert_allowed_path("csv", a.csv)
    assert_allowed_path("dists-weights", a.dists_weights)
    assert_allowed_path("vgg-weights", a.vgg_weights)
    with_style = not a.no_style

    res = {}
    res["_mode"] = a.mode
    res["_device"] = a.device          # VGG-SWD2 的 RNG 与设备绑定，留作审计
    res["_vgg_weights"] = a.vgg_weights or "torchvision default (cache/download)"
    res["_dists_weights"] = a.dists_weights or "uniform approximation"
    res["_vgg_style_enabled"] = with_style

    # --- Table-3 列 3：生长带 F1（缺数据时不再写假 0.0） ---
    f1 = aggregate_f1(a.f1, ann_dir=a.ann_dir, tol=a.tol)
    res["growth_band_F1"] = dict(mean_sens=f1["mean_sens"],
                                 mean_prec=f1["mean_prec"],
                                 mean_f1=f1["mean_f1"], n_faces=f1["n"])
    res["_f1_available"] = bool(f1["available"])

    # --- Table-3 列 4/5：适配分钟数 / 单图秒数 ---
    t = (aggregate_timing(a.timing)
         if a.timing and os.path.exists(a.timing) else None)
    if t:
        res["adapt_minutes_per_block"] = t["adapt_minutes_per_block_mean"]
        res["per_image_seconds_detect"] = t["per_image_seconds_detect"]
        res["per_image_seconds_total"] = t["per_image_seconds_total"]
        res["single_image_seconds"] = t["single_image_seconds"]
        res["_timing_n_faces"] = t["n_faces"]
        res["_timing_n_blocks"] = t["n_blocks"]
        if "_timing_warning" in t:
            res["_timing_warning"] = t["_timing_warning"]
    res["_timing_available"] = bool(t)

    # --- Table-3 列 1/2 + 扩展列：三个感知指标一次前向同时产出 ---
    if a.mode == "pair":
        if not (a.gen and a.ref):
            sys.exit("--mode pair requires --gen and --ref (files or directories)")
        d, s, st, rows = run_pair(
            a.gen, a.ref, a.device, a.dists_weights,
            use_patches=a.patches, mask_arg=a.mask,
            weights_path=a.vgg_weights, with_style=with_style)
        res["DISTS"] = d
        res["VGG_SWD2"] = s
        if st is not None:
            res["VGG_style"] = st
        res["_patches"] = bool(a.patches)
        res["_mask"] = (a.mask if a.mask else None)
        res["_pair_mode"] = (
            "CJ 96x96 foreground-patch protocol (stride 32, cov>=99%, <=4 patches)"
            if a.patches else "direct full-image pairwise comparison")
        res["_pair_rows"] = rows
        res["_note_DISTS_SWD2"] = (
            "pair mode: generated image vs reference photo. "
            + ("CJ 96x96 foreground-patch protocol with mask."
               if a.patches else "Full image (patches off). ")
            + "DISTS / VGG-SWD2 / VGG_style share ONE VGG19 forward. "
              "The cut-plane orientation is only needed to RENDER the oblique "
              "image, not to score it. DISTS uses the UNIFORM-weight approximation "
              "unless --dists-weights (official dists.pt) is supplied. VGG_style "
              "is a Gram-MSE extension, not a CJ Table-3 column.")
    elif a.mode == "face" and a.faces_rgb:
        ap_res = run_appearance(
            a.mode, a.color_npz_dir, a.faces_rgb, a.device, a.dists_weights,
            mask_arg=a.mask, weights_path=a.vgg_weights, with_style=with_style)
        # 规范列名（供 table3_row）+ 旧别名（向后兼容）
        res["DISTS"] = ap_res["DISTS"]
        res["VGG_SWD2"] = ap_res["VGG_SWD2"]
        res["VGG_style"] = ap_res["VGG_style"]
        res["DISTS_face_proxy"] = ap_res["DISTS"]
        res["VGG_SWD2_face_proxy"] = ap_res["VGG_SWD2"]
        res["_appearance_n_images"] = ap_res["n_images"]
        res["_rgb_source_counts"] = ap_res["rgb_source_counts"]
        res["_note_DISTS_SWD2"] = (
            "FACE RECONSTRUCTION PROXY (not the Table-3 oblique-cut comparison): "
            "the shipped MokumeDataset has no oblique-cut plane orientation / "
            "object mask, so the faithful oblique-cut DISTS/VGG-SWD2 cannot be "
            "computed. Uses color_render_rgb when present, else the historical "
            "grayscale color_render replicated to 3 channels.")
    else:
        # default: appearance skipped per user decision (2026-10-21)
        res["DISTS"] = "待测(跳过: 忠实斜切面缺平面朝向+掩码; 面重建代理未启用)"
        res["VGG_SWD2"] = "待测(跳过)"

    # --- 一次运行产出完整 Table-3 表数据 ---
    row, meta = build_table3_row(res)
    res["table3_row"] = row
    res["_table3_columns"] = meta

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("# Table 3 metrics for Nindel et al. [5] (Mokume benchmark)\n")
        fh.write("# mode=%s  (face proxy unless oblique orientation supplied)\n" % a.mode)
        json.dump(res, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    if a.csv:
        os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
        write_table3_csv(a.csv, row)
    print(format_table3_row(row, meta))
    print(f"[measure_table3] wrote {a.out}" +
          (f" and {a.csv}" if a.csv else ""))
    print(json.dumps(res, indent=2, ensure_ascii=False))

def _selftest():
    import torch
    rng = np.random.RandomState(0)
    a = rng.randn(200, 150, 3).astype(np.float32)
    b = a + 0.05 * rng.randn(200, 150, 3).astype(np.float32)
    pairs = patch_pairs(a, b, mask=None)
    print("selftest patches:", len(pairs), "each", pairs[0][0].shape)
    # fake (1,C,H,W) features
    fa = torch.randn(1, 64, 8, 8)
    fb = fa + 0.1 * torch.randn(1, 64, 8, 8)
    w = swd2_of_layer(fa, fb, n_proj=8, seed=1)
    print("selftest SWD2 (self vs noisy):", round(w, 4),
          "self-vs-self:", round(swd2_of_layer(fa, fa, n_proj=8, seed=1), 6))
    assert len(pairs) == 4 and w > 0 and swd2_of_layer(fa, fa, n_proj=8, seed=1) < 1e-5

    # --- 新增：三指标共用一次特征字典的数值通路 ---
    torch.manual_seed(0)
    fr, fd = {}, {}
    for i in _ALL_IDX:
        base = torch.randn(1, 8, 6, 6)
        fr[i] = base
        fd[i] = base + 0.1 * torch.randn(1, 8, 6, 6)
    al, be = _dists_alphas_betas(None, torch.device("cpu"))
    d = _dists_core([fr[i] for i in DISTS_IDX], [fd[i] for i in DISTS_IDX], al, be)
    st = vgg_style_from_features(fr, fd)
    d0 = _dists_core([fr[i] for i in DISTS_IDX], [fr[i] for i in DISTS_IDX], al, be)
    st0 = vgg_style_from_features(fr, fr)
    print("selftest DISTS:", round(d, 6), "zero:", round(d0, 8),
          "VGG_style:", round(st, 8), "zero:", round(st0, 8))
    assert d > 0 and st > 0 and abs(d0) < 1e-6 and abs(st0) < 1e-6

    # extract_features 一次前向必须收齐 DISTS + SWD + style 全部层
    class _Identity(torch.nn.Module):
        def forward(self, x):
            return x
    fake_vgg = torch.nn.Sequential(*[_Identity() for _ in range(32)])
    got = extract_features(fake_vgg, torch.zeros(1, 3, 8, 8))
    assert set(got) == set(_ALL_IDX), (sorted(got), _ALL_IDX)

    # Table-3 行：缺失语义（假 0.0 / 中文占位 / nan 都不能混进表里）
    row, meta = build_table3_row(
        {"growth_band_F1": {"mean_f1": 0.7, "n_faces": 3},
         "DISTS": "待测(跳过)", "VGG_SWD2": float("nan")})
    assert row["growth_band_F1"] == 0.7
    assert row["DISTS"] is None and meta["DISTS"]["status"] == "missing"
    assert row["VGG_SWD2"] is None
    assert set(row) == {c[0] for c in TABLE3_COLUMNS}

    # 可选路径守卫（只有设置 DENDRO_ALLOWED_ROOT 时才生效）
    root = os.path.abspath(os.path.join(".", "_guard_selftest"))
    os.environ["DENDRO_ALLOWED_ROOT"] = root
    try:
        assert_allowed_path("t", os.path.join(root, "ok.pth"))
        try:
            assert_allowed_path("t", os.path.join(root, "..", "outside.pth"))
            raise AssertionError("path guard did not reject outside root")
        except RuntimeError:
            pass
    finally:
        os.environ.pop("DENDRO_ALLOWED_ROOT", None)
    print("selftest OK (SWD + DISTS + VGG style + Table-3 row + path guard)")

# ============================ figures ============================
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


def figs(a):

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

    # ---- 产物校验 ----
    for label, src in (("gabor_phase", p1), ("detected_rings", p2)):
        if not (os.path.isfile(src) and os.path.getsize(src) > 0):
            raise RuntimeError(f"[render_figs] {label} 未生成或为空: {src}")
    print(f"[render_figs] {tag}: 2 figures ready "
          f"(gabor_phase + detected_rings)", flush=True)
    print(f"n_rings={len(rings)} image={W}x{H}", flush=True)

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p = sp.add_parser("table3", help="Table-3 指标 + 表格")
    p.add_argument("--mode", choices=["face", "pair"], default="face")
    p.add_argument("--f1", default="results/init", help="init npz dir for F1")
    p.add_argument("--ann-dir", default=None,
                   help="dir with <NAME>_ann.png labels for F1 (default: same as --f1)")
    p.add_argument("--tol", type=float, default=3.0, help="F1 tolerance in px")
    p.add_argument("--timing", default=None, help="_pipeline_timing.txt")
    p.add_argument("--color-npz-dir", default="results/infer")
    p.add_argument("--faces-rgb", default=None)
    p.add_argument("--gen", default=None)
    p.add_argument("--ref", default=None)
    p.add_argument("--patches", action="store_true")
    p.add_argument("--mask", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dists-weights", default=None)
    p.add_argument("--vgg-weights", default=None)
    p.add_argument("--no-style", action="store_true")
    p.add_argument("--csv", default=None)
    p.add_argument("--out", default="results/eval/table3.txt")
    p.add_argument("--selftest", action="store_true")
    p.set_defaults(func=table3)

    p = sp.add_parser("figs", help="相位图 + 检测环叠加图")
    p.add_argument("--npz", required=True)
    p.add_argument("--col", default=None)
    p.add_argument("--outdir", default="results/figs")
    p.add_argument("--tag", default=None)
    p.add_argument("--seed-step", type=int, default=2)
    p.add_argument("--plain-phase", action="store_true")
    p.set_defaults(func=figs)

    a = ap.parse_args(argv)
    if getattr(a, "selftest", False):
        _selftest()
        return
    return a.func(a)


if __name__ == "__main__":
    main()
