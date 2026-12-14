"""Table-3 感知指标（DISTS / VGG-SWD2 / VGG-style），供面代理与斜切面 pair 两种口径共用。

三个指标共用一次 VGG19 前向；torch / torchvision 全部惰性 import，离线可用
--vgg-weights 指定本地权重。路径守卫只在设置 DENDRO_ALLOWED_ROOT 时生效。
"""
import os

import numpy as np

def assert_allowed_path(label, p):
    """可选路径守卫：仅当 DENDRO_ALLOWED_ROOT 设置时限制在该根目录内。

    未设置该环境变量时完全放开，便于任意服务器/本地直接运行。
    """
    root = os.environ.get("DENDRO_ALLOWED_ROOT", "").strip()
    if not p or not root:
        return
    root = os.path.abspath(os.path.expanduser(root))
    cand = os.path.abspath(os.path.expanduser(str(p)))
    if cand != root and not cand.startswith(root + os.sep):
        raise RuntimeError(
            f"[path policy] {label}={cand} 超出允许根目录 {root}"
            f"（由环境变量 DENDRO_ALLOWED_ROOT 指定）")


def load_vgg(device, weights_path=None):
    """VGG19 features, offline-friendly.

    `--vgg-weights` 接受本地 .pth（state_dict 或 {'state_dict': ...}），用于
    远程无外网时直接加载缓存权重；不传则走 torchvision 默认权重（首次可能
    需要下载）。两条路径都经过 assert_allowed_path 守卫。
    """
    import torch
    from torchvision import models
    assert_allowed_path("vgg-weights", weights_path)
    if weights_path:
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"[vgg] weights not found: {weights_path}")
        net = models.vgg19(weights=None)
        sd = torch.load(weights_path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        net.load_state_dict(sd, strict=False)
    else:
        try:
            net = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        except (AttributeError, TypeError):      # 老 torchvision 回退
            net = models.vgg19(pretrained=True)
    vgg = net.features.eval().to(device)
    for p in vgg.parameters():
        p.requires_grad = False
    return vgg


# VGG19.features 的 0-based 层号：三个指标各取所需，但共用一次前向
DISTS_IDX = [3, 8, 13, 22, 31]      # relu1_2, relu2_2, relu3_2, relu4_2, relu5_2
SWD_IDX = [4, 9, 18]                # pool1, pool2, pool3
STYLE_IDX = [1, 6, 11, 20, 29]      # relu1_1, relu2_1, relu3_1, relu4_1, relu5_1
_ALL_IDX = sorted(set(DISTS_IDX + SWD_IDX + STYLE_IDX))


def extract_features(vgg, img):
    """ONE forward pass -> {layer_idx: (1,C,H,W) tensor} for DISTS/SWD2/style.

    旧代码 dists_metric 与 vgg_swd2 各跑一遍完整 VGG19 前向；这里把三套层
    一次性收集，单次调用即可同时算出三个感知指标。
    """
    want = set(_ALL_IDX)
    last = max(want)
    out, x = {}, img
    for i, layer in enumerate(vgg):
        x = layer(x)
        if i in want:
            out[i] = x
        if i >= last:
            break
    return out


def swd2_of_layer(fa, fb, n_proj=128, seed=777):
    """Sliced Wasserstein (2-Wasserstein) between two (1,C,H,W) feature maps:
    project each spatial feature vector onto n_proj fixed unit Gaussian
    directions (seed), sort, mean L2 between sorted projections; average over
    projections. Matches CJ 'VGG-SWD2' (128 proj, seed 777).
    NOTE: torch.Generator is device-local, so CPU and CUDA draw different
    projection directions. VGG-SWD2 is therefore reproducible on a given
    device but NOT bit-identical across devices (e.g. local CUDA 0.6568 vs
    remote CPU 0.6396 on the same H01 pair). Compare within one device only.
    """
    import torch
    a = fa.squeeze(0).permute(1, 2, 0).reshape(-1, fa.shape[1])
    b = fb.squeeze(0).permute(1, 2, 0).reshape(-1, fb.shape[1])
    C = a.shape[1]
    g = torch.Generator(device=a.device).manual_seed(seed)
    proj = torch.randn(C, n_proj, generator=g, device=a.device)
    proj = proj / proj.norm(dim=0, keepdim=True)
    pa = (a @ proj).sort(dim=0).values
    pb = (b @ proj).sort(dim=0).values
    return ((pa - pb) ** 2).mean(dim=0).sqrt().mean().item()


def _dists_alphas_betas(weights_pt, device):
    """官方 dists.pt 的 alphas/betas；缺失时用均匀权重近似。"""
    import torch
    alphas = betas = None
    if weights_pt:
        assert_allowed_path("dists-weights", weights_pt)
    if weights_pt and os.path.exists(weights_pt):
        w = torch.load(weights_pt, map_location=device, weights_only=False)
        alphas, betas = w["alphas"], w["betas"]
    else:
        alphas = betas = [1.0] * 5
    return alphas, betas


def _dists_core(fr, fd, alphas, betas):
    """DISTS 数值核心：与旧 dists_metric 逐位一致，只把特征提取解耦出来。

    注意：这里的 corr() 是「逐通道空间 L2 归一化后的 C×C Gram」，是本项目
    原有的均匀权重 DISTS 近似实现，并非官方 DISTS 的空间相关图。保留数值
    语义不变以免破坏既有结果的可比性；精确 Table-3 数值需 --dists-weights。
    """
    import torch

    def corr(f):
        v = torch.sqrt((f ** 2).sum(dim=(2, 3), keepdim=True)) + 1e-8
        fn = f / v
        flat = fn.reshape(f.shape[1], -1)
        return flat @ flat.t()

    val = 0.0
    for k, (a, b) in enumerate(zip(fr, fd)):
        d1 = (a - b).abs().mean()                       # texture term
        d2 = (corr(a) - corr(b)).abs().mean()           # structure term
        val += alphas[k] * d1 + betas[k] * d2
    return float(val)


def _gram(f):
    """(1,C,H,W) -> (1,C,C) Gram，按 C*H*W 归一化。"""
    b, c, h, w = f.shape
    x = f.reshape(b, c, -1)
    return (x @ x.transpose(1, 2)) / float(c * h * w)


def vgg_style_from_features(fr, fd, layer_idx=STYLE_IDX):
    """Gram 矩阵 MSE（relu1_1..5_1），近似 Mokume Sec 5.3 所用 Kolkin et al.
    [2019] VGG-based style loss。返回标量；仅度量纹理/颜色统计分布，
    不要求逐像素对齐。这是扩展指标，不是 CJ Table-3 的列。
    """
    import torch
    vals = [((_gram(fr[i]) - _gram(fd[i])) ** 2).mean() for i in layer_idx]
    return float(torch.stack(vals).mean())


def appearance_metrics(vgg, ref, dist, weights_pt=None, n_proj=128, seed=777,
                       with_style=True):
    """ONE VGG forward -> (DISTS, VGG_SWD2, VGG_style).

    DISTS 用 relu1_2..5_2，VGG-SWD2 用 pool1..3，VGG style 用 relu1_1..5_1；
    三层集合由 extract_features 一次收集。`with_style=False` 时第三项为 None。
    """
    fr, fd = extract_features(vgg, ref), extract_features(vgg, dist)
    alphas, betas = _dists_alphas_betas(weights_pt, ref.device)
    d = _dists_core([fr[i] for i in DISTS_IDX],
                    [fd[i] for i in DISTS_IDX], alphas, betas)
    s = float(np.mean([swd2_of_layer(fr[i], fd[i], n_proj=n_proj, seed=seed)
                       for i in SWD_IDX]))
    st = vgg_style_from_features(fr, fd) if with_style else None
    return d, s, st


# ---------------------------------------------------------------- 6. patch protocol
def patch_pairs(ref_rgb, dist_rgb, mask=None, ps=96, stride=32, max_patches=4,
                min_cov=0.99):
    """Yield up to max_patches (96x96) foreground patch pairs. Invalid pixels
    inside a patch -> 0.5 sRGB. If mask is None, the whole image is foreground
    (proxy mode: just space 4 patches evenly on the stride-32 grid)."""
    if mask is not None:
        mask = np.asarray(mask) > 0.5          # accept bool or 0/1 float
    H, W = ref_rgb.shape[:2]
    cands = []
    for y in range(0, H - ps + 1, stride):
        for x in range(0, W - ps + 1, stride):
            if mask is None:
                cov = 1.0
            else:
                cov = mask[y:y + ps, x:x + ps].mean()
            cands.append((cov, y, x))
    cands.sort(key=lambda t: -t[0])
    if mask is None and len(cands) > max_patches:
        step = len(cands) // max_patches
        cands = cands[::step][:max_patches]
    else:
        sel = [c for c in cands if c[0] >= min_cov][:max_patches]
        # safety: a heavily-occluded image may have NO 96x96 patch >= min_cov;
        # relax to the top-max_patches by coverage so we never return an empty
        # list (which would make the metric NaN / crash the caller).
        if not sel:
            sel = cands[:max_patches]
        cands = sel
    pairs = []
    for _, y, x in cands:
        rp = ref_rgb[y:y + ps, x:x + ps].copy()
        dp = dist_rgb[y:y + ps, x:x + ps].copy()
        if mask is not None:
            m = mask[y:y + ps, x:x + ps]
            rp[~m] = 0.5
            dp[~m] = 0.5
        pairs.append((rp, dp))
    return pairs


def to_vgg_tensor(rgb01, device):
    """rgb01: (H,W,3) float [0,1] -> (1,3,H,W) tensor on device."""
    import torch
    t = torch.from_numpy(rgb01.transpose(2, 0, 1)).float().to(device)
    return t.unsqueeze(0).clamp(0, 1)


def _load_mask_file(path, size):
    """Load a foreground mask (PNG 0/255 or .npz bool) and resize (NEAREST) to
    `size` (H,W). Returns a float binary array in [0,1] (1 = foreground)."""
    from PIL import Image
    if str(path).lower().endswith(".npz"):
        m = np.load(path)["mask"].astype(np.float64)
    else:
        m = np.asarray(Image.open(path).convert("L"), dtype=np.float64) / 255.0
    if m.ndim > 2:
        m = m[..., 0]
    m = (m > 0.5).astype(np.float64)
    if m.shape != tuple(size):
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize(
            (size[1], size[0]), Image.NEAREST), dtype=np.float64) / 255.0
        m = (m > 0.5).astype(np.float64)
    return m


def _resolve_mask(mask_arg, ref_path, size):
    """Resolve the --mask argument (a file or a directory) to a binary foreground
    mask aligned to `size` (H,W). If `mask_arg` is a directory, try to match by
    the reference image stem, by `cut_mask_<stem>`, by the parent directory name
    (block, e.g. H01), and by `cut_mask_<block>` -- so it works whether the mask
    is named after the cut (cut_mask_cut1_col.png) or after the block
    (cut_mask_H01.png, an externally prepared 0/255 PNG). Returns None
    when nothing matches (patch_pairs then falls back to full-foreground proxy).
    """
    if mask_arg is None:
        return None
    if os.path.isfile(mask_arg):
        return _load_mask_file(mask_arg, size)
    if os.path.isdir(mask_arg):
        stem = os.path.splitext(os.path.basename(ref_path))[0]
        block = os.path.basename(os.path.dirname(os.path.abspath(ref_path)))
        for cand in (stem, "cut_mask_" + stem, block, "cut_mask_" + block):
            for suf in (".png", ".npz"):
                p = os.path.join(mask_arg, cand + suf)
                if os.path.exists(p):
                    return _load_mask_file(p, size)
    return None


def run_appearance(mode, color_npz_dir, faces_rgb_dir, device, dists_weights,
                   n_proj=128, seed=777, mask_arg=None, weights_path=None,
                   with_style=True):
    """face 模式：每个模型的彩色重建 vs 对应 256 RGB 面照片，算三指标。

    2026-11-09：优先读 phase_c 已产出的 `color_render_rgb`（(H,W,3)），
    只有历史灰度 npz 才退回 `color_render` 复制三通道；来源写入报告。
    三个感知指标共用一次 VGG 前向（appearance_metrics）。
    """
    import torch
    from PIL import Image
    vgg = load_vgg(device, weights_path)
    files = sorted(glob.glob(os.path.join(color_npz_dir, "*_color.npz")))
    dists_vals, swd_vals, style_vals = [], [], []
    src_counts = {"color_render_rgb": 0, "color_render(gray->RGB)": 0}
    for cf in files:
        name = os.path.basename(cf)[:-len("_color.npz")]
        try:
            z = np.load(cf)
            if "color_render_rgb" in z.files:
                render = z["color_render_rgb"].astype(np.float32)
                src = "color_render_rgb"
            else:
                render = z["color_render"].astype(np.float32)
                src = "color_render(gray->RGB)"
        except Exception:
            continue
        # matching RGB face photo: <faces_rgb_dir>/<name>_col.png or <name>.png
        img = None
        for suf in (f"{name}_col.png", f"{name}.png", f"{name[-1]}_col.png"):
            p = os.path.join(faces_rgb_dir, suf)
            if os.path.exists(p):
                img = np.asarray(Image.open(p).convert("RGB"),
                                 dtype=np.float32) / 255.0
                break
        if img is None:
            continue
        rr = (np.stack([render, render, render], axis=-1) if render.ndim == 2
              else np.asarray(render[..., :3]))
        if rr.shape[:2] != img.shape[:2]:
            t = torch.from_numpy(rr.transpose(2, 0, 1)).unsqueeze(0)
            t = torch.nn.functional.interpolate(
                t, size=img.shape[:2], mode="bilinear", align_corners=False)
            rr = t.squeeze(0).permute(1, 2, 0).numpy()
        rr = np.clip(rr, 0.0, 1.0).astype(np.float32)
        src_counts[src] += 1
        # build patch pairs (CJ 96x96 foreground protocol when --mask supplied)
        mk = (_resolve_mask(mask_arg, name + "_col.png", img.shape[:2])
              if mask_arg else None)
        pairs = patch_pairs(img, rr, mask=mk)
        d_local, s_local, st_local = [], [], []
        for rp, dp in pairs:
            d, s, st = appearance_metrics(
                vgg, to_vgg_tensor(rp, device), to_vgg_tensor(dp, device),
                weights_pt=dists_weights, n_proj=n_proj, seed=seed,
                with_style=with_style)
            d_local.append(d); s_local.append(s)
            if st is not None:
                st_local.append(st)
        if d_local:
            dists_vals.append(float(np.mean(d_local)))
        if s_local:
            swd_vals.append(float(np.mean(s_local)))
        if st_local:
            style_vals.append(float(np.mean(st_local)))
    return dict(DISTS=float(np.mean(dists_vals)) if dists_vals else float("nan"),
                VGG_SWD2=float(np.mean(swd_vals)) if swd_vals else float("nan"),
                VGG_style=(float(np.mean(style_vals)) if style_vals
                           else float("nan")),
                n_images=len(dists_vals), rgb_source_counts=src_counts)


# -------------------------------------------------- 5b. direct pairwise mode
def _load_rgb01(path, size=None):
    """Load an image as (H,W,3) float [0,1]; optionally resize to (H,W)."""
    from PIL import Image
    img = Image.open(path).convert("RGB")
    if size is not None and img.size != (size[1], size[0]):
        img = img.resize((size[1], size[0]), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def _match_pairs(gen, ref):
    """Match generated vs reference images. Both may be a file or a directory.
    Two FILES are paired directly (any names). Two DIRECTORIES are matched by
    filename stem (e.g. H01_cut1.png <-> H01_cut1.png). Returns
    [(name, gen_path, ref_path), ...] sorted by name."""
    def collect(p):
        if os.path.isfile(p):
            return {os.path.splitext(os.path.basename(p))[0]: p}
        out = {}
        for ext in ("png", "jpg", "jpeg"):
            for f in glob.glob(os.path.join(p, f"*.{ext}")):
                out.setdefault(os.path.splitext(os.path.basename(f))[0], f)
        return out
    # file-vs-file: pair them directly, no stem matching required
    if os.path.isfile(gen) and os.path.isfile(ref):
        return [("pair", gen, ref)]
    G, R = collect(gen), collect(ref)
    names = sorted(set(G) & set(R))
    if not names:
        sys.exit(f"[pair] no matching filename stems between:\n  gen={gen}\n  ref={ref}")
    return [(n, G[n], R[n]) for n in names]


def run_pair(gen, ref, device, dists_weights, n_proj=128, seed=777,
             use_patches=False, ps=96, stride=32, max_patches=4, mask_arg=None,
             weights_path=None, with_style=True):
    """Direct pairwise DISTS + VGG-SWD2 between generated and reference images.

    The cut-plane orientation is NOT needed to score: DISTS and VGG-SWD2 are
    pure full-reference image-similarity measures (structure+texture / VGG-feature
    distribution); orientation is only required to RENDER the oblique image.

    Size policy: the reference is resized to the generated image's resolution
    (bilinear); keep both at the paper's 750px long edge for comparability.

    CJ patch protocol (96x96, stride 32, foreground coverage >= 99%, <= 4
    patches, invalid pixels -> 0.5 sRGB): enabled with --patches AND --mask.
    Without --mask, --patches degrades to a full-foreground proxy that is NOT
    CJ-compliant. Full-image comparison (no patches) is the default.
    """
    vgg = load_vgg(device, weights_path)
    pairs = _match_pairs(gen, ref)
    rows, dvals, svals, stvals = [], [], [], []
    for name, gp, rp in pairs:
        g = _load_rgb01(gp)
        r = _load_rgb01(rp, size=g.shape[:2])   # ref -> gen resolution
        if use_patches:
            mk = _resolve_mask(mask_arg, rp, g.shape[:2])
            if mk is None:
                print(f"[pair] WARNING: --patches set but no foreground mask for "
                      f"{os.path.basename(rp)}; falling back to full-foreground "
                      f"proxy (NOT CJ-compliant). Provide --mask.")
            pl = patch_pairs(r, g, mask=mk, ps=ps, stride=stride,
                             max_patches=max_patches, min_cov=0.99)
        else:
            pl = [(r, g)]
        # 三指标共用一次前向；避免 dists_metric / vgg_swd2 各跑一遍 VGG19
        ds = [appearance_metrics(vgg, to_vgg_tensor(a, device),
                                 to_vgg_tensor(b, device),
                                 weights_pt=dists_weights, n_proj=n_proj,
                                 seed=seed, with_style=with_style)
              for a, b in pl]
        d = float(np.mean([x[0] for x in ds]))
        s = float(np.mean([x[1] for x in ds]))
        st_list = [x[2] for x in ds if x[2] is not None]
        st = float(np.mean(st_list)) if st_list else None
        row = dict(name=name, DISTS=round(d, 5), VGG_SWD2=round(s, 5),
                   gen=os.path.basename(gp), ref=os.path.basename(rp))
        if st is not None:
            row["VGG_style"] = round(st, 8)
        rows.append(row)
        dvals.append(d); svals.append(s)
        if st is not None:
            stvals.append(st)
        st_s = "%.6g" % (st if st is not None else float("nan"))
        print(f"[pair] {name}: DISTS={d:.4f}  VGG_SWD2={s:.4f}  "
              f"VGG_style={st_s}  (gen={gp} ref={rp})")
    return (float(np.mean(dvals)), float(np.mean(svals)),
            float(np.mean(stvals)) if stvals else None, rows)


# ------------------------------------------------------- 7. Table-3 table data
TABLE3_COLUMNS = [
    # (name, direction, unit, origin)
    ("DISTS", "lower", "", "CJ Table 3 (structure+texture perceptual distance)"),
    ("VGG_SWD2", "lower", "", "CJ Table 3 (VGG feats, 128 proj, seed 777)"),
    ("growth_band_F1", "higher", "", "CJ Table 3 (生长带 F1, 3px tol)"),
    ("adapt_minutes_per_block", "lower", "min/block", "CJ Table 3 (适配分钟数)"),
    ("single_image_seconds", "lower", "s/image", "CJ Table 3 (单图秒数)"),
    ("VGG_style", "lower", "", "EXTENSION (Gram MSE, NOT a CJ Table-3 column)"),
]
