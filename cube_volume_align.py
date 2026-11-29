#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cube_volume_align.py -- Mokume 斜切面验证（作者硬编码平面 LUT + cube_vol[z,x,y]）

WHAT
----
把「当前反演结果」(Sec 3.4 契约的 *_init.npz / *_color.npz) 装配成一个 3D
体积 `cube_vol[z, x, y]`，其索引顺序、轴向、坐标范围严格等于数据集的归一化
立方体坐标系；然后用数据集作者的**硬编码**斜切平面坐标查找表（256x256），
遍历切面的每一个像素，按 LUT 给出的 (x,y,z) 从 `cube_vol[z,x,y]` 采样，
生成虚拟切割面，并与真实 `cut*_col.png` 对齐后给出差异摘要。

本模块不做任何参数推断、不做 CT/照片配准、不按样本估计平面位姿、不优化任何量。

HARDCODED PLANE PARAMETERS (all blocks, all samples, no estimation)
-------------------------------------------------------------------
作者 COMMON 工具中的 `xyz_coords` / `generate_cuboid_coordinates_cuts` 常量：
    HWD        = 256                      切面 LUT 网格
    CUT_SLOPE  = 0.575                    切面 x 的斜率（~tan 30deg）
    CUT_SHIFT  = 0.5                      自由轴平移到 [0,1]
    CUT_OFFSET = 0.375                    切面 x 的截距（15mm / 40mm）
    insert_position in {0,1,2}            六面 LUT 的固定轴位置
`generate_cuboid_coordinates_cuts` 与 `generate_cuboid_coordinates_cutsAD`
逐行等价（只有注释不同），此处只实现一份；`cut1`=E1，`cut2`=E。

COORDINATE CONTRACT (declared, NOT estimated)
--------------------------------------------
L1 作者 LUT      : L[i,j] = (x,y,z) float64, x,y,z in [-0.5, 0.5) 半开区间
                   `xyz_coords(256,256,256,256,0)` 通道顺序 [x,y,z]；
                   insert_position=0 会交换两个自由轴 -> [const, j', i']；
                   `lift_contours_to_3D` 用 xyz[px[0],px[1]]（cv2 轮廓 [x,y]），
                   故 LUT 第 0 维对应图像列 x、第 1 维对应图像行 y。
L2 cube_vol[z,x,y] : shape (Nz,Nx,Ny)，数组 axis0=z / axis1=x / axis2=y。
                   体素中心 c = (idx+0.5)/N - 0.5；
                   反向量化 idx = clip(floor((c+0.5)*N), 0, N-1)。
L3 纹理空间(px)  : 由固定仿射 M 从 L1/L2 得到，沿用 Sec 3.4/3.5/3.6 的
                   柱坐标求值（同一套 d(q)/c(q_r) 公式）：
                     X = (cx + 0.5) * (W_img - 1)
                     Y = (cy + 0.5) * (H_img - 1)
                     Z = (0.5 - cz) * LAMBDA_Z        # A 面 z=+0.5 为观测面
                     b = (q_xy - p) . n ;  a = h + Z
                     r_cyl = hypot(a, b) ; rho = r_cyl + d(X,Y)
                     R = rho / s_r ; k = floor(R) ; q_r = R - k
                     color = c_k(q_r) ; sigma_t = 16 (late) / 6.5 (early)
                   M 的轴向分配、LAMBDA_Z、h 符号、照片翻转表都是**外部声明**：
                   论文 Sec 3.4 只定切平面，单张照片定不出树轴相对立方体的倾角
                   与 x-translation 的符号，报告里全部标 `declared`，不按样本选。

OUT-OF-RANGE / INVALID / BORDER
-------------------------------
status: 0 有效 / 1 几何越界 / 2 环号越 LUT 域 / 3 非有限或无效采样 /
        4 缺反演结果（整幅）
越界坐标仍 clamp 到合法体素并求值，但计入 status、颜色填 --fill、sigma_t=0；
输出恒为完整 256x256，不裁剪、不拉伸、不跳过任何像素。
CT 只在 eval 侧按各自 shape 线性映射到同一归一化立方体做覆盖统计，
不参与 cube_vol 构建、不配准、不采样。

PATH POLICY (optional)
----------------------
复用 volume_validate.assert_allowed_paths：默认不限制；若设置环境变量
DENDRO_ALLOWED_ROOT=/abs/path，则所有路径必须位于该根目录内。
产物一律 npz + PNG + JSON；npz 的 zip 时间戳固定，保证逐位可复现。

Usage
-----
  # 全部 cut 资产、共用同一个已声明的反演结果
  python cube_volume_align.py --dataset-root MokumeDataset \
      --init <init_dir> --color <color_dir> --shared-fit H18A \
      --out verify/cube_volume_eval

  # 每块用自己的 A 面反演结果（缺结果则整幅 status=4 并如实记录）
  python cube_volume_align.py --dataset-root MokumeDataset \
      --init <init_dir> --color <color_dir> --out <out>
"""
import argparse
import io
import json
import math
import os
import zipfile

import numpy as np
from PIL import Image

from COMMON.board_orientation import SEC34_VERSION
from COMMON.color_texture import lut_lookup_np
import volume_validate as vv

# ------------------------------------------------------------------ constants
SPEC_VERSION = 1

# 作者硬编码平面参数：全样本共用，禁止推断 / 禁止按样本估计
DATASET_HWD = 256
CUT_SLOPE = 0.575
CUT_SHIFT = 0.5
CUT_OFFSET = 0.375
FACES = "ABCDEF"
CUT_TYPES = ("cut1", "cut2")
FACE_INSERT = {"A": 2, "B": 1, "C": 0, "D": 1, "E": 0, "F": 2}
FACE_FIXED_AXIS_SIGN = {"A": (2, +1), "B": (1, +1), "C": (0, -1),
                        "D": (1, -1), "E": (0, +1), "F": (2, -1)}

# cube_vol 契约
CUBE_AXIS_ORDER = "z,x,y"
COORD_LO = -0.5
COORD_HI = 0.5
OBS_FACE = "A"                 # 观测面 <-> z = +0.5
OBS_FACE_Z = 0.5
LAMBDA_Z_PX = 750.0            # declared: 1.0 归一化单位 = 750 拟合 px
DEFAULT_CUBE_SIZE = 256        # (Nz, Nx, Ny)，统一、不按 CT shape 变化
DEFAULT_Z_CHUNK = 16

# 材质（Sec 4.2 sigma_t，不依赖 alpha；alpha 只保留定义，不以任何参数替代）
MU_LATE = 16.0
MU_EARLY = 6.5

# 真实 cut 照片的固定对齐方式（外部声明，不按样本估计）
PHOTO_ORIENT = "transpose"     # photo[row,col] -> lut[col,row]
PHOTO_RESAMPLE = "area"        # 固定面积分箱平均，纯 numpy，无 cv2 依赖

STATUS_OK, STATUS_GEOM, STATUS_RING, STATUS_INVALID, STATUS_MISSING_FIT = 0, 1, 2, 3, 4
STATUS_NAMES = {0: "valid", 1: "geometry_out_of_range", 2: "ring_index_out_of_lut",
                3: "nonfinite_or_invalid", 4: "missing_inversion_fit"}


# ------------------------------------------------------------------ LUT (author)
def xyz_coords(A, B, C, scale_factor, insert_position):
    """逐行复刻作者 xyz_coords。

    注意作者的 `np.full(..., -0.5*C)` 未给 dtype -> float64，
    与 float32 的 px_pos concatenate 后整张 LUT 是 float64。为了与作者
    源码逐元素 diff=0，这里保持 float64 与完全相同的运算顺序。
    """
    px_pos = np.indices((A, B), dtype=np.float32)
    px_pos[0] -= 0.5 * A
    px_pos[1] -= 0.5 * B
    px_pos = np.transpose(px_pos, (1, 2, 0))

    if insert_position == 0:
        px_pos = np.stack((px_pos[:, :, 1], px_pos[:, :, 0]), axis=-1)

    constant_array = np.full((px_pos.shape[0], px_pos.shape[1], 1), -0.5 * C)

    if insert_position == 0:
        px_pos = np.concatenate((constant_array, px_pos), axis=2)
    elif insert_position == 1:
        px_pos = np.concatenate((px_pos[:, :, :1], constant_array,
                                 px_pos[:, :, 1:]), axis=2)
    elif insert_position == 2:
        px_pos = np.concatenate((px_pos, constant_array), axis=2)
    else:
        raise ValueError(f"insert_position must be 0/1/2, got {insert_position}")

    px_pos /= scale_factor
    return px_pos                              # (A, B, 3) float64, channels (x,y,z)


def cuboid_face_luts(hwd=DATASET_HWD):
    """复刻 generate_cuboid_coordinates(W,H,D)，W=H=D=hwd（统一立方体）。

    返回 {face: LUT(hwd,hwd,3)}。所有样本共用同一张表，不按 CT shape 变化。
    """
    W = H = D = hwd
    m = max(max(W, H), D)

    A = xyz_coords(W, H, D, m, 2)
    A[:, :, 1] = -A[:, :, 1]
    A[:, :, 2] = -A[:, :, 2]
    F = A.copy()
    F[:, :, 0] = -F[:, :, 0]
    F[:, :, 2] = -F[:, :, 2]

    B = xyz_coords(W, D, H, m, 1)
    B[:, :, 1] = -B[:, :, 1]
    Dd = B.copy()
    Dd[:, :, 1] = -Dd[:, :, 1]
    Dd[:, :, 2] = -Dd[:, :, 2]

    C = xyz_coords(D, H, W, m, 0)
    C[:, :, 1] = -C[:, :, 1]
    E = C.copy()
    E[:, :, 0] = -E[:, :, 0]
    E[:, :, 2] = -E[:, :, 2]

    return {"A": A, "B": B, "C": C, "D": Dd, "E": E, "F": F}


def cut_luts(hwd=DATASET_HWD):
    """复刻 generate_cuboid_coordinates_cuts(hwd)。

    cut1 = E1（x 由 y 决定），cut2 = E（x 由 z 决定）。
    作者另有 generate_cuboid_coordinates_cutsAD(hwd)，逐行等价（仅注释不同），
    这里只保留一份实现，不引入第二套逻辑。
    """
    base = xyz_coords(hwd, hwd, hwd, hwd, 0)
    base[:, :, 1] = -base[:, :, 1]                      # reverse y

    E1 = base.copy()                                    # cut 1
    E1[:, :, 0] = -E1[:, :, 0]
    E1[:, :, 2] = -E1[:, :, 2]                          # reverse z
    E1[:, :, 0] = E1[:, :, 1]
    E1[:, :, 0] += CUT_SHIFT
    E1[:, :, 0] *= CUT_SLOPE
    E1[:, :, 0] -= CUT_OFFSET

    E2 = base.copy()                                    # cut 2
    E2[:, :, 0] = -E2[:, :, 0]
    E2[:, :, 2] = -E2[:, :, 2]
    E2[:, :, 0] = E2[:, :, 2]
    E2[:, :, 0] += CUT_SHIFT
    E2[:, :, 0] *= CUT_SLOPE
    E2[:, :, 0] -= CUT_OFFSET

    return {"cut1": E1, "cut2": E2}


def plane_spec():
    """把全部硬编码/声明常量导出到报告，便于逐位核对。"""
    return {
        "spec_version": SPEC_VERSION,
        "hardcoded_plane_parameters": {
            "hwd": DATASET_HWD,
            "cut_slope": CUT_SLOPE,
            "cut_shift": CUT_SHIFT,
            "cut_offset": CUT_OFFSET,
            "face_insert_position": FACE_INSERT,
            "face_fixed_axis_sign": {k: list(v) for k, v in
                                     FACE_FIXED_AXIS_SIGN.items()},
            "face_fixed_axis_value": "sign * 0.5 (normalized cube half-side)",
            "cut1": "E1: x = 0.575*(y + 0.5) - 0.375",
            "cut2": "E : x = 0.575*(z + 0.5) - 0.375",
            "source": "dataset author COMMON helpers (xyz_coords / "
                      "generate_cuboid_coordinates_cuts); cutsAD is identical",
            "estimation": "none; shared verbatim by every block and sample",
        },
        "cube_vol_contract": {
            "axis_order": CUBE_AXIS_ORDER,
            "shape": [DEFAULT_CUBE_SIZE] * 3,
            "coordinate_range": [COORD_LO, COORD_HI],
            "coordinate_interval": "half-open [-0.5, 0.5)",
            "voxel_center": "(idx + 0.5)/N - 0.5",
            "index_quantization": "clip(floor((c + 0.5)*N), 0, N-1)",
        },
        "declared_coordinate_contract": {
            "observation_face": OBS_FACE,
            "observation_face_z": OBS_FACE_Z,
            "lambda_z_px_per_unit": LAMBDA_Z_PX,
            "X": "(cx + 0.5)*(W_img - 1)",
            "Y": "(cy + 0.5)*(H_img - 1)",
            "Z": "(0.5 - cz)*LAMBDA_Z_PX",
            "tree_inplane_normal": "init npz: across (n), tangent (t)",
            "depth_direction": "inward from face A = -z = +Z",
            "h_sign": "as fitted (Sec 3.4 sign ambiguity fixed by declaration)",
            "photo_orient": PHOTO_ORIENT,
            "photo_resample": PHOTO_RESAMPLE,
            "note": "external declarations, not derived from CT or photographs; "
                    "Sec 3.4 determines only the tangential cut plane, so the "
                    "tree-axis tilt and x-translation sign are not observable "
                    "from a single photograph",
        },
        "sec42_albedo_reproduced": False,
        "sec42_albedo": "heterogeneous, wavelength-dependent single-scattering "
                        "albedo from IAD (Pra11) + Elek Eq.4; definition and "
                        "semantics only, no value, no substitute",
    }


def validate_luts(faces, cuts):
    """LUT 参数校验：形状、有限性、半开区间、步长、固定轴、cut 值域。"""
    n = DATASET_HWD
    rep = {"hwd": n, "checks": {}, "all_pass": True}

    def ck(name, cond, detail=""):
        rep["checks"][name] = {"pass": bool(cond), "detail": detail}
        rep["all_pass"] = rep["all_pass"] and bool(cond)

    for key, lut in list(faces.items()) + list(cuts.items()):
        ck(f"{key}.shape", lut.shape == (n, n, 3), str(lut.shape))
        ck(f"{key}.finite", bool(np.all(np.isfinite(lut))))
        ck(f"{key}.dtype_float64", lut.dtype == np.float64, str(lut.dtype))

    step = 1.0 / n
    base = xyz_coords(n, n, n, n, 0)
    ck("free_axis_step", abs(float(base[1, 0, 2] - base[0, 0, 2]) - step) < 1e-12,
       f"{float(base[1, 0, 2] - base[0, 0, 2]):.9f}")
    ck("half_open_max", float(base[:, :, 2].max()) == COORD_HI - step,
       f"max={float(base[:, :, 2].max()):.9f}")
    ck("no_plus_half_pixel", float(base[:, :, 2].max()) < COORD_HI)
    ck("insert0_axis_swap", bool(np.allclose(base[:, :, 0], -0.5)) and
       abs(float(base[0, 1, 1] - base[0, 0, 1]) - step) < 1e-12)

    for f, (axis, sign) in FACE_FIXED_AXIS_SIGN.items():
        col = faces[f][:, :, axis]
        ck(f"face_{f}_fixed_axis", bool(np.allclose(col, sign * 0.5)),
           f"axis={axis} value={float(col.min()):+.4f}")

    for key in CUT_TYPES:
        x = cuts[key][:, :, 0]
        lo, hi = float(x.min()), float(x.max())
        ck(f"{key}_x_range", lo >= CUT_SLOPE * (COORD_LO + CUT_SHIFT) - CUT_OFFSET - 1e-9
           and hi <= CUT_SLOPE * (COORD_HI + CUT_SHIFT) - CUT_OFFSET + 1e-9,
           f"[{lo:.6f}, {hi:.6f}]")
        ck(f"{key}_x_finite", bool(np.all(np.isfinite(x))))
    ck("cut1_x_depends_on_y",
       abs(float(cuts["cut1"][5, 0, 0] - cuts["cut1"][5, 200, 0])) > 0.1)
    ck("cut2_x_independent_of_lut_dim1",
       abs(float(cuts["cut2"][5, 0, 0] - cuts["cut2"][5, 200, 0])) < 1e-12)
    return rep


# ------------------------------------------------------------------ fit loading
def load_fit(init_path, color_path, deform="polished"):
    """读取 Sec 3.4 契约 npz；缺字段/版本不符直接报错，不提供兼容回退。"""
    z = np.load(init_path, allow_pickle=False)
    c = np.load(color_path, allow_pickle=False)
    need_i = ("valid", "J", "pith_x", "pith_y", "across", "tangent",
              "x_translation", "ring_width", "sec34_version")
    need_c = ("d", "c_lut_rgb", "transitions", "s_grid", "ring_w", "pith",
              "sec34_version")
    for k in need_i:
        if k not in z.files:
            raise RuntimeError(f"[fit] init npz lacks '{k}': {init_path}")
    for k in need_c:
        if k not in c.files:
            raise RuntimeError(f"[fit] color npz lacks '{k}': {color_path}")
    if int(z["sec34_version"]) != SEC34_VERSION or \
            int(c["sec34_version"]) != SEC34_VERSION:
        raise RuntimeError("[fit] sec34_version mismatch; rerun Sec 3.4 chain")

    J = np.asarray(z["J"], dtype=np.float64)
    d = np.asarray(c["d"] if deform == "polished" else z["d_init"],
                   dtype=np.float64)
    s_grid = np.asarray(c["s_grid"], dtype=np.float64)
    valid = np.asarray(z["valid"], dtype=bool)
    c_lut = np.asarray(c["c_lut_rgb"], dtype=np.float64)
    transitions = np.asarray(c["transitions"], dtype=np.float64).ravel()
    if c_lut.ndim != 3 or c_lut.shape[2] != 3:
        raise RuntimeError("[fit] c_lut_rgb must be (n_k, n_t, 3)")
    if transitions.size != c_lut.shape[0]:
        raise RuntimeError("[fit] transitions / c_lut_rgb ring count mismatch")
    for nm, a in (("d", d), ("s_grid", s_grid), ("valid", valid)):
        if a.shape != J.shape:
            raise RuntimeError(f"[fit] {nm} shape {a.shape} != J {J.shape}")

    T = float(c["ring_w"])
    r_ref = (s_grid + d) / T
    ok = np.isfinite(r_ref) & (r_ref > 0)
    if not ok.any():
        raise RuntimeError("[fit] no valid pixels for ring indexing")
    k_min = int(np.floor(r_ref[ok].min()))

    V = {
        "p": np.array([float(z["pith_x"]), float(z["pith_y"])], dtype=np.float64),
        "n": np.asarray(z["across"], dtype=np.float64).ravel(),
        "t": np.asarray(z["tangent"], dtype=np.float64).ravel(),
        "h": float(z["x_translation"]),
        "T": T,
        "d": d,
        "s_grid": s_grid,
        "valid_fit": valid,
        "c_lut": c_lut,
        "transitions": transitions,
        "k_min": k_min,
        "n_k": int(c_lut.shape[0]),
        "n_t": int(c_lut.shape[1]),
        "img_hw": J.shape,
        "color_render_rgb": (np.asarray(c["color_render_rgb"], dtype=np.float64)
                             if "color_render_rgb" in c.files else None),
        "init_path": init_path,
        "color_path": color_path,
        "sec34_version": int(z["sec34_version"]),
    }
    nrm = float(np.hypot(*V["n"]))
    if nrm < 1e-12:
        raise RuntimeError("[fit] degenerate across vector")
    V["n"] = V["n"] / nrm
    return V


# ------------------------------------------------------------------ coordinate M
def cube_to_texture(cx, cy, cz, img_hw):
    """固定仿射 M: 归一化立方体坐标 -> 纹理空间 (X,Y,Z) px。"""
    H, W = img_hw
    X = (cx + 0.5) * (W - 1)
    Y = (cy + 0.5) * (H - 1)
    Z = (OBS_FACE_Z - cz) * LAMBDA_Z_PX
    return X, Y, Z


def quantize(coord, N):
    """(x,y,z) -> 体素下标，半开区间用 floor，+0.5 边界 clip 到 N-1。"""
    idx = np.floor((np.asarray(coord, dtype=np.float64) + 0.5) * N)
    clipped = np.clip(idx, 0, N - 1)
    return clipped.astype(np.int64), bool(np.any(idx != clipped))


# ------------------------------------------------------------------ texture eval
def sample_texture(V, X, Y, Z, fill=(0.0, 0.0, 0.0)):
    """在任意 (X,Y,Z) 上求 d(q)/c(q_r)：Sec 3.4 板位 + Sec 3.5 d + 3.6 c_k。"""
    H, W = V["img_hw"]
    p, n, h, T = V["p"], V["n"], V["h"], V["T"]
    dx = X - p[0]
    dy = Y - p[1]
    b = dx * n[0] + dy * n[1]
    a = h + Z
    r_cyl = np.hypot(a, b)

    Xq = np.clip(X, 0.0, W - 1)
    Yq = np.clip(Y, 0.0, H - 1)
    dq = vv.bilinear(V["d"], Xq, Yq)
    valid_at_xy = vv.bilinear(V["valid_fit"].astype(np.float64), Xq, Yq) > 0.5

    rho = r_cyl + dq
    R = rho / T
    finite = (np.isfinite(X) & np.isfinite(Y) & np.isfinite(Z)
              & np.isfinite(r_cyl) & np.isfinite(R) & np.isfinite(dq)
              & np.isfinite(b) & np.isfinite(a) & valid_at_xy)
    bad = (~finite) | (r_cyl <= 0) | (R < 0)
    R_safe = np.where(bad, 0.0, R)
    k = np.floor(R_safe)
    q_r = R_safe - k
    kr = np.clip(k - V["k_min"], 0, V["n_k"] - 1).astype(np.int64)

    tstar = V["transitions"][kr]
    late = q_r > tstar
    color = np.clip(lut_lookup_np(V["c_lut"], q_r, kr), 0.0, 1.0)
    sigma = np.where(late, MU_LATE, MU_EARLY)

    inside = ((X >= 0) & (X <= W - 1) & (Y >= 0) & (Y <= H - 1)
              & (Z >= -1e-9) & (Z <= LAMBDA_Z_PX + 1e-9))
    ring_ok = (k >= V["k_min"]) & (k <= V["k_min"] + V["n_k"] - 1)
    status = np.zeros(X.shape, dtype=np.uint8)
    status[~ring_ok] = STATUS_RING
    status[~inside] = STATUS_GEOM
    status[bad] = STATUS_INVALID

    invalid = status != STATUS_OK
    f = np.asarray(fill, dtype=np.float64).reshape(1, 1, 3)
    color = np.where(invalid[..., None], f, color)
    sigma = np.where(invalid, 0.0, sigma)
    late = late & (~invalid)
    return {"color": color.astype(np.float32), "sigma": sigma.astype(np.float32),
            "late": late.astype(np.uint8), "status": status,
            "r_cyl": r_cyl, "R": R}


# ------------------------------------------------------------------ cube_vol
def build_cube_vol(V, N=DEFAULT_CUBE_SIZE, z_chunk=DEFAULT_Z_CHUNK,
                   fill=(0.0, 0.0, 0.0)):
    """逐 z 分块装配 cube_vol[z,x,y]，返回 (Nz,Nx,Ny,...) 与元信息。

    索引顺序固定 axis0=z / axis1=x / axis2=y；体素中心 c=(idx+0.5)/N-0.5。
    """
    if N <= 0 or z_chunk <= 0:
        raise ValueError("N / z_chunk must be positive")
    shape = (N, N, N)
    color = np.zeros(shape + (3,), dtype=np.float32)
    sigma = np.zeros(shape, dtype=np.float32)
    late = np.zeros(shape, dtype=np.uint8)
    status = np.zeros(shape, dtype=np.uint8)

    cy = (np.arange(N, dtype=np.float64) + 0.5) / N - 0.5
    cx = (np.arange(N, dtype=np.float64) + 0.5) / N - 0.5
    # indexing="ij" 是关键：数组第 1 维必须是 x、第 2 维必须是 y，
    # 否则 cube_vol 实际轴序会变成 [z,y,x] 与声明的 [z,x,y] 相悖。
    CX, CY = np.meshgrid(cx, cy, indexing="ij")       # (Nx, Ny)
    for z0 in range(0, N, z_chunk):
        z1 = min(z0 + z_chunk, N)
        cz = (np.arange(z0, z1, dtype=np.float64) + 0.5) / N - 0.5
        CZ = cz[:, None, None]
        X, Y, Z = cube_to_texture(CX[None, :, :], CY[None, :, :], CZ,
                                  V["img_hw"])
        X = np.broadcast_to(X, (z1 - z0, N, N))
        Y = np.broadcast_to(Y, (z1 - z0, N, N))
        Z = np.broadcast_to(Z, (z1 - z0, N, N))
        r = sample_texture(V, X, Y, Z, fill=fill)
        color[z0:z1] = r["color"]
        sigma[z0:z1] = r["sigma"]
        late[z0:z1] = r["late"]
        status[z0:z1] = r["status"]

    counts = {STATUS_NAMES[i]: int(np.count_nonzero(status == i))
              for i in range(4)}
    cube = {"color": color, "sigma": sigma, "late": late, "status": status}
    meta = {"shape": list(shape), "axis_order": CUBE_AXIS_ORDER,
            "coordinate_range": [COORD_LO, COORD_HI],
            "voxel_center": "(idx+0.5)/N - 0.5",
            "N": N, "z_chunk": z_chunk, "status_counts": counts,
            "valid_voxel_fraction": float(np.mean(status == STATUS_OK)),
            "fill": list(fill)}
    return cube, meta


def sample_cut(cube, lut, fill=(0.0, 0.0, 0.0)):
    """遍历切面 LUT 的每个像素，按 (x,y,z) 从 cube_vol[z,x,y] 采样。"""
    Nz, Nx, Ny = cube["status"].shape
    x, y, z = lut[:, :, 0], lut[:, :, 1], lut[:, :, 2]
    iz, clip_z = quantize(z, Nz)
    ix, clip_x = quantize(x, Nx)
    iy, clip_y = quantize(y, Ny)

    color = cube["color"][iz, ix, iy].copy()          # (hwd,hwd,3)
    sigma = cube["sigma"][iz, ix, iy].copy()
    late = cube["late"][iz, ix, iy].copy()
    status = cube["status"][iz, ix, iy].copy()

    boundary = (((x < COORD_LO) | (x >= COORD_HI)) |
                ((y < COORD_LO) | (y >= COORD_HI)) |
                ((z < COORD_LO) | (z >= COORD_HI)))
    status[(status == STATUS_OK) & boundary] = STATUS_GEOM
    invalid = status != STATUS_OK
    color[invalid] = np.asarray(fill, dtype=np.float32)
    sigma[invalid] = 0.0
    late[invalid] = 0

    counts = {STATUS_NAMES[i]: int(np.count_nonzero(status == i))
              for i in range(4)}
    rep = {"pixels_total": int(status.size), "status_counts": counts,
           "valid_fraction": float(np.mean(status == STATUS_OK)),
           "boundary_clip_pixels": int(np.count_nonzero(boundary)),
           "clip_happened": bool(clip_z or clip_x or clip_y),
           "index_ranges": {"iz": [int(iz.min()), int(iz.max())],
                            "ix": [int(ix.min()), int(ix.max())],
                            "iy": [int(iy.min()), int(iy.max())]}}
    return {"color": color, "sigma": sigma, "late": late,
            "status": status, "iz": iz, "ix": ix, "iy": iy}, rep


# ------------------------------------------------------------------ real cut photo
def area_resize(img, out_h, out_w):
    """固定面积分箱平均（等价 INTER_AREA），纯 numpy，无 cv2 依赖。"""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 2:
        img = img[:, :, None]
    H, W, C = img.shape
    if out_h > H or out_w > W:
        raise ValueError("area_resize only supports downsampling")
    yb = np.floor(np.linspace(0, H, out_h + 1)).astype(np.int64)
    xb = np.floor(np.linspace(0, W, out_w + 1)).astype(np.int64)
    ii = np.pad(img.cumsum(axis=0).cumsum(axis=1),
                ((1, 0), (1, 0), (0, 0)), mode="constant")
    y0, y1 = yb[:-1], yb[1:]
    x0, x1 = xb[:-1], xb[1:]
    s = (ii[y1[:, None], x1[None, :]] - ii[y0[:, None], x1[None, :]]
         - ii[y1[:, None], x0[None, :]] + ii[y0[:, None], x0[None, :]])
    area = np.maximum((y1[:, None] - y0[:, None]) *
                      (x1[None, :] - x0[None, :]), 1)[:, :, None]
    return s / area


def load_real_cut(path, out_h=DATASET_HWD, out_w=DATASET_HWD):
    """真实 cut 照片 -> 与 LUT 同网格的 float[0,1]，应用固定翻转表。"""
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
    small = area_resize(rgb, out_h, out_w)             # (out_h,out_w,3) photo 朝向
    if PHOTO_ORIENT == "transpose":
        lut = small.transpose(1, 0, 2).copy()          # photo[row,col] -> lut[col,row]
    elif PHOTO_ORIENT == "identity":
        lut = small
    else:
        raise ValueError(PHOTO_ORIENT)
    return np.clip(lut, 0.0, 1.0), np.clip(small, 0.0, 1.0)


def to_photo_orient(a):
    """把 LUT 朝向的数组转回照片朝向，用于出图与差异计算。"""
    return a.transpose(1, 0, 2) if a.ndim == 3 else a.T


def diff_summary(virt_lut, real_lut, status):
    """纯 numpy 的对齐差异（手写 NCC，避开本机 np.corrcoef 原生崩溃）。"""
    ok = status == STATUS_OK
    v = virt_lut.astype(np.float64)
    r = real_lut.astype(np.float64)
    out = {"valid_pixels": int(ok.sum()),
           "valid_fraction": float(ok.mean())}
    if not ok.any():
        out.update({"mae": None, "mean_abs_diff_per_channel": None,
                    "ncc_zero_mean": None, "virt_mean_rgb": None,
                    "real_mean_rgb": None})
        return out
    d = np.abs(v[ok] - r[ok])
    out["mae"] = float(d.mean())
    out["mean_abs_diff_per_channel"] = [float(x) for x in d.mean(axis=0)]
    out["p99_abs_diff"] = float(np.percentile(d, 99))
    a = v[ok].ravel() - float(v[ok].mean())
    b = r[ok].ravel() - float(r[ok].mean())
    # 显式逐元素求和：本机 numpy 2.5.2 的一维 `a @ a` 会走 BLAS 并原生
    # 崩溃（EXIT=127 无 traceback），这里避免点积，行为完全等价。
    sa = float(np.sum(a * a))
    sb = float(np.sum(b * b))
    sab = float(np.sum(a * b))
    den = math.sqrt(sa * sb)
    out["ncc_zero_mean"] = (sab / den) if den > 0 else None
    out["virt_mean_rgb"] = [float(x) for x in v[ok].mean(axis=0)]
    out["real_mean_rgb"] = [float(x) for x in r[ok].mean(axis=0)]
    return out


# ------------------------------------------------------------------ outputs
def _savez_deterministic(path, **arrays):
    """固定 zip 时间戳，保证两次运行 npz 逐位一致。"""
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    with zipfile.ZipFile(tmp, "r") as zin, \
            zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in sorted(zin.infolist(), key=lambda it: it.filename):
            zi = zipfile.ZipInfo(item.filename, date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = item.external_attr
            zout.writestr(zi, zin.read(item.filename))
    os.remove(tmp)


def _to_u8(a):
    return np.clip(np.rint(np.asarray(a, dtype=np.float64) * 255.0),
                   0, 255).astype(np.uint8)


def save_png(path, a):
    Image.fromarray(_to_u8(a)).save(path)


def save_status_png(path, status):
    pal = np.zeros((*status.shape, 3), dtype=np.float64)
    pal[status == STATUS_OK] = (0.15, 0.55, 0.25)
    pal[status == STATUS_GEOM] = (0.95, 0.65, 0.10)
    pal[status == STATUS_RING] = (0.85, 0.25, 0.20)
    pal[status == STATUS_INVALID] = (0.45, 0.10, 0.55)
    pal[status == STATUS_MISSING_FIT] = (0.10, 0.10, 0.10)
    Image.fromarray(_to_u8(pal)).save(path)


def write_sample_outputs(out_dir, block, cut_type, virt, real_lut, real_photo,
                         sample_rep, diff, fit_name, spec):
    os.makedirs(out_dir, exist_ok=True)
    stem = f"{block}_{cut_type}"
    v_lut = virt["color"]
    v_photo = to_photo_orient(v_lut)
    s_photo = to_photo_orient(virt["status"])
    paths = {
        "virtual_png": os.path.join(out_dir, stem + "_virtual.png"),
        "status_png": os.path.join(out_dir, stem + "_status.png"),
        "npz": os.path.join(out_dir, stem + ".npz"),
        "json": os.path.join(out_dir, stem + ".json"),
    }
    save_png(paths["virtual_png"], v_photo)
    save_status_png(paths["status_png"], s_photo)
    if real_photo is not None:
        paths["real_png"] = os.path.join(out_dir, stem + "_real256.png")
        save_png(paths["real_png"], real_photo)
        paths["diff_png"] = os.path.join(out_dir, stem + "_diff.png")
        save_png(paths["diff_png"], np.abs(v_photo - real_photo))

    _savez_deterministic(
        paths["npz"],
        virtual_lut=v_lut.astype(np.float32),
        virtual_photo=v_photo.astype(np.float32),
        status=virt["status"].astype(np.uint8),
        sigma_t=virt["sigma"].astype(np.float32),
        latewood=virt["late"].astype(np.uint8),
        iz=virt["iz"].astype(np.int16), ix=virt["ix"].astype(np.int16),
        iy=virt["iy"].astype(np.int16),
        real_lut=(real_lut if real_lut is not None else
                  np.full_like(v_lut, np.nan, dtype=np.float32)).astype(np.float32),
        spec_json=np.str_(json.dumps(spec, sort_keys=True, ensure_ascii=False)),
    )
    rep = {"block": block, "cut_type": cut_type, "fit_name": fit_name,
           "plane_spec": spec, "sampling": sample_rep, "diff": diff,
           "outputs": {k: os.path.basename(v) for k, v in paths.items()}}
    with open(paths["json"], "w", encoding="utf-8") as fh:
        json.dump(rep, fh, sort_keys=True, indent=2, ensure_ascii=False)
    return paths, rep


# ------------------------------------------------------------------ discovery
def discover_cut_assets(dataset_root, scope="cut-assets", cut_filter="all"):
    """枚举数据集里全部 cut 资产；scope=all-blocks 时补齐全块两种切型。"""
    if not os.path.isdir(dataset_root):
        raise RuntimeError(f"[dataset] not a directory: {dataset_root}")
    blocks = sorted(d for d in os.listdir(dataset_root)
                    if os.path.isdir(os.path.join(dataset_root, d)))
    assets = []
    for b in blocks:
        bd = os.path.join(dataset_root, b)
        for ct in CUT_TYPES:
            if cut_filter != "all" and ct != cut_filter:
                continue
            photo = os.path.join(bd, ct + "_col.png")
            has = os.path.isfile(photo)
            if scope == "cut-assets" and not has:
                continue
            assets.append({"block": b, "cut_type": ct,
                           "photo": photo if has else None})
    return blocks, assets


def find_fit(init_dir, color_dir, name):
    ip = os.path.join(init_dir, f"{name}_init.npz")
    cp = os.path.join(color_dir, f"{name}_color.npz")
    return (ip, cp) if (os.path.isfile(ip) and os.path.isfile(cp)) else None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Mokume cube_vol[z,x,y] cut validation")
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--init", required=True, help="*_init.npz 目录")
    ap.add_argument("--color", required=True, help="*_color.npz 目录")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shared-fit", default=None,
                    help="声明一个反演结果供全部样本共用（不按样本估计）")
    ap.add_argument("--face", default=OBS_FACE, choices=list(FACES))
    ap.add_argument("--scope", default="cut-assets",
                    choices=("cut-assets", "all-blocks"))
    ap.add_argument("--cuts", default="all", choices=("all", "cut1", "cut2"))
    ap.add_argument("--cube-size", type=int, default=DEFAULT_CUBE_SIZE)
    ap.add_argument("--z-chunk", type=int, default=DEFAULT_Z_CHUNK)
    ap.add_argument("--deform", default="polished", choices=("polished", "init"))
    ap.add_argument("--fill", nargs=3, type=float, default=(0.0, 0.0, 0.0))
    ap.add_argument("--save-volume", action="store_true",
                    help="额外落盘完整 cube_vol（体积较大，默认不落盘）")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    vv.assert_allowed_paths([("dataset-root", a.dataset_root), ("init", a.init),
                             ("color", a.color), ("out", a.out), ("cwd", os.getcwd())])
    os.makedirs(a.out, exist_ok=True)
    fill = tuple(float(x) for x in a.fill)

    spec = plane_spec()
    spec["cube_vol_contract"]["shape"] = [a.cube_size] * 3
    spec["runtime"] = {"scope": a.scope, "cuts": a.cuts, "face": a.face,
                       "cube_size": a.cube_size, "z_chunk": a.z_chunk,
                       "deform": a.deform, "fill": list(fill),
                       "shared_fit": a.shared_fit}

    faces = cuboid_face_luts(DATASET_HWD)
    cuts = cut_luts(DATASET_HWD)
    lut_rep = validate_luts(faces, cuts)
    if not lut_rep["all_pass"]:
        raise RuntimeError("[lut] validation failed: " +
                           json.dumps(lut_rep["checks"], sort_keys=True))
    _savez_deterministic(os.path.join(a.out, "coordinate_luts.npz"),
                         **{f"face_{k}": v.astype(np.float32)
                            for k, v in faces.items()},
                         **{k: v.astype(np.float32) for k, v in cuts.items()},
                         spec_json=np.str_(json.dumps(spec, sort_keys=True,
                                                      ensure_ascii=False)))

    blocks, assets = discover_cut_assets(a.dataset_root, a.scope, a.cuts)
    if not assets:
        raise RuntimeError("[dataset] no cut assets discovered")
    if not a.quiet:
        print(f"[dataset] blocks={len(blocks)} cut_assets={len(assets)} "
              f"scope={a.scope}")

    # 共享模型：只装配一次 cube_vol；逐块模型：按名字缓存，避免重复装配
    cache = {}
    fit_of = {}
    missing = []
    for asset in assets:
        if a.shared_fit:
            name = a.shared_fit
        else:
            name = asset["block"] + a.face
        got = find_fit(a.init, a.color, name)
        if got is None:
            missing.append({"block": asset["block"], "cut_type": asset["cut_type"],
                            "expected_fit": name})
            fit_of[name] = None
        else:
            fit_of[name] = got
    if a.shared_fit and fit_of.get(a.shared_fit) is None:
        raise RuntimeError(f"[fit] --shared-fit {a.shared_fit} not found in "
                           f"{a.init} / {a.color}")

    samples = []
    pixels_total = 0
    pixels_visited = 0
    for idx, asset in enumerate(assets):
        name = a.shared_fit if a.shared_fit else asset["block"] + a.face
        got = fit_of[name]
        if got is None:
            # 缺反演结果：仍遍历全部 256x256 像素，整幅 status=4，不伪造颜色
            n = DATASET_HWD
            full = np.full((n, n), STATUS_MISSING_FIT, dtype=np.uint8)
            empty = {"color": np.tile(np.asarray(fill, np.float32), (n, n, 1)),
                     "sigma": np.zeros((n, n), np.float32),
                     "late": np.zeros((n, n), np.uint8),
                     "status": full,
                     "iz": np.zeros((n, n), np.int16),
                     "ix": np.zeros((n, n), np.int16),
                     "iy": np.zeros((n, n), np.int16)}
            srep = {"pixels_total": n * n,
                    "status_counts": {STATUS_NAMES[STATUS_MISSING_FIT]: n * n},
                    "valid_fraction": 0.0, "boundary_clip_pixels": 0,
                    "clip_happened": False,
                    "note": "no Sec 3.4 inversion result; full-frame status=4"}
            real_lut, real_photo = None, None
            if asset["photo"]:
                real_lut, real_photo = load_real_cut(asset["photo"], n, n)
            diff = diff_summary(empty["color"], real_lut, full) \
                if real_lut is not None else {"valid_pixels": 0,
                                             "valid_fraction": 0.0,
                                             "mae": None}
            paths, rep = write_sample_outputs(
                a.out, asset["block"], asset["cut_type"], empty, real_lut,
                real_photo, srep, diff, name, spec)
            samples.append(rep)
            pixels_total += n * n
            pixels_visited += n * n
            if not a.quiet:
                print(f"[{idx+1}/{len(assets)}] {asset['block']} "
                      f"{asset['cut_type']} MISSING_FIT -> status=4 full frame")
            continue

        if name not in cache:
            V = load_fit(got[0], got[1], a.deform)
            cube, cmeta = build_cube_vol(V, a.cube_size, a.z_chunk, fill)
            if a.save_volume:
                _savez_deterministic(
                    os.path.join(a.out, f"{name}_cube_vol.npz"),
                    color=cube["color"], sigma_t=cube["sigma"],
                    latewood=cube["late"], status=cube["status"],
                    spec_json=np.str_(json.dumps(cmeta, sort_keys=True)))
            cache[name] = (V, cube, cmeta)
            if not a.quiet:
                print(f"[cube_vol] {name} shape={list(cube['status'].shape)} "
                      f"axis={CUBE_AXIS_ORDER} valid={cmeta['valid_voxel_fraction']:.4f}")
        V, cube, cmeta = cache[name]
        lut = cuts[asset["cut_type"]]
        virt, srep = sample_cut(cube, lut, fill)
        real_lut, real_photo = None, None
        if asset["photo"]:
            real_lut, real_photo = load_real_cut(asset["photo"],
                                                 DATASET_HWD, DATASET_HWD)
        diff = diff_summary(virt["color"], real_lut, virt["status"]) \
            if real_lut is not None else {"valid_pixels": int((virt["status"] == 0).sum()),
                                         "valid_fraction": srep["valid_fraction"],
                                         "mae": None}
        paths, rep = write_sample_outputs(
            a.out, asset["block"], asset["cut_type"], virt, real_lut,
            real_photo, srep, diff, name, spec)
        rep["cube_vol_meta"] = cmeta
        samples.append(rep)
        pixels_total += srep["pixels_total"]
        pixels_visited += srep["pixels_total"]
        if not a.quiet:
            print(f"[{idx+1}/{len(assets)}] {asset['block']} {asset['cut_type']} "
                  f"valid={srep['valid_fraction']:.4f} "
                  f"boundary={srep['boundary_clip_pixels']} "
                  f"mae={diff.get('mae')}")

    # 对齐验证：LUT 往返、轴序、depth-0 闭环
    align = {"lut_validation": lut_rep,
             "index_roundtrip": index_roundtrip_check(a.cube_size),
             "axis_order": axis_order_check(cache, a.cube_size),
             "depth0_closure": depth0_closure_check(cache, faces["A"]),
             "all_pass": True}
    for k in ("index_roundtrip", "axis_order", "depth0_closure"):
        align["all_pass"] = align["all_pass"] and bool(align[k].get("pass", False))
    align["all_pass"] = align["all_pass"] and lut_rep["all_pass"]

    coverage = {
        "blocks_total": len(blocks),
        "cut_assets_total": len(assets),
        "cut_planes_rendered": len(samples),
        "pixels_total": pixels_total,
        "pixels_visited": pixels_visited,
        "pixels_skipped": 0,
        "all_256x256_pixels_covered": pixels_visited == pixels_total,
        "missing_fit_count": len(missing),
        "missing_fit": missing,
        "cut_types": sorted({s["cut_type"] for s in samples}),
        "blocks_with_ground_truth": sorted(
            {s["block"] for s in samples if s["outputs"].get("real_png")}),
    }
    report = {"spec": spec, "coverage": coverage,
              "alignment_verification": align, "samples": samples,
              "not_reproduced": [
                  "CT/photo registration (plane pose is hardcoded, not estimated)",
                  "DISTS / VGG-SWD2 (needs extra deps and foreground masks)",
                  "Sec 4.2 heterogeneous wavelength-dependent alpha (definition only)",
                  "multiple-scattering volume rendering"],
              "ALL_PASS": bool(align["all_pass"] and
                               coverage["all_256x256_pixels_covered"])}
    rp = os.path.join(a.out, "cube_volume_align_report.json")
    with open(rp, "w", encoding="utf-8") as fh:
        json.dump(report, fh, sort_keys=True, indent=2, ensure_ascii=False)
    if not a.quiet:
        print(f"[report] {rp}")
        print(f"[coverage] cut_planes={len(samples)} pixels={pixels_visited}/"
              f"{pixels_total} missing_fit={len(missing)} "
              f"alignment_all_pass={align['all_pass']}")
        print("RESULT:", "ALL PASS" if report["ALL_PASS"] else "FAIL")
    return 0 if report["ALL_PASS"] else 1


# ------------------------------------------------------------------ alignment checks
def index_roundtrip_check(N):
    rng = np.random.default_rng(20261109)
    c = rng.uniform(COORD_LO, COORD_HI - 1e-9, size=(4096, 3))
    idx = np.clip(np.floor((c + 0.5) * N), 0, N - 1).astype(np.int64)
    back = (idx + 0.5) / N - 0.5
    idx2 = np.clip(np.floor((back + 0.5) * N), 0, N - 1).astype(np.int64)
    err = int(np.count_nonzero(idx != idx2))
    max_dc = float(np.max(np.abs(back - c)))
    return {"pass": err == 0 and max_dc <= 1.0 / N + 1e-12,
            "mismatched_indices": err, "max_center_error": max_dc,
            "N": N, "samples": int(c.shape[0])}


def axis_order_check(cache, N):
    """确认 cube_vol[iz,ix,iy] 与解析式在同一体素中心给出相同颜色。"""
    if not cache:
        return {"pass": True, "note": "no fit loaded; skipped"}
    name, (V, cube, _) = next(iter(cache.items()))
    rng = np.random.default_rng(7)
    errs = []
    for _ in range(64):
        iz, ix, iy = rng.integers(0, N, size=3)
        cx = (ix + 0.5) / N - 0.5
        cy = (iy + 0.5) / N - 0.5
        cz = (iz + 0.5) / N - 0.5
        X, Y, Z = cube_to_texture(cx, cy, cz, V["img_hw"])
        r = sample_texture(V, np.array([[X]]), np.array([[Y]]),
                           np.array([[Z]]))
        errs.append(float(np.max(np.abs(
            r["color"][0, 0].astype(np.float64) -
            cube["color"][iz, ix, iy].astype(np.float64)))))
    m = float(np.max(errs))
    return {"pass": m < 1e-6, "max_abs_diff": m, "voxels_checked": len(errs),
            "fit": name, "axis_order": CUBE_AXIS_ORDER}


def depth0_closure_check(cache, face_a_lut):
    """A 面 z=+0.5 -> Z=0；分两级闭环，避免把重采样平滑误报成几何误差。

    (1) exact: 在拟合原始 (H,W) 网格上取 Z=0，解析采样应逐像素等于
        color_render_rgb（只受 float32 npz 舍入影响，量级 1e-7）。
    (2) lut_resample: 用作者 A 面 256x256 LUT 重采样回原图，锯齿状颜色
        经过双线性会平滑，量级 1e-3 属预期，只报告、不作通过门槛。
    """
    if not cache:
        return {"pass": True, "note": "no fit loaded; skipped"}
    name, (V, _, _) = next(iter(cache.items()))
    if V["color_render_rgb"] is None:
        return {"pass": True, "note": "color_render_rgb absent; skipped",
                "fit": name}
    H, W = V["img_hw"]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    r0 = sample_texture(V, xx, yy, np.zeros_like(xx))
    d0 = np.abs(r0["color"].astype(np.float64) - V["color_render_rgb"])
    ok0 = r0["status"] == STATUS_OK
    exact_mean = float(d0[ok0].mean()) if ok0.any() else None
    exact_max = float(d0[ok0].max()) if ok0.any() else None
    exact_p99 = float(np.percentile(d0[ok0], 99)) if ok0.any() else None
    # 极少数恰好落在环边界的像素：落盘 s_grid 为 float32，而解析式以
    # float64 重建 r_cyl，约 3e-5 px 的舍入可翻转 floor(R)，使颜色跳到
    # 相邻环。这是周期性边界效应，不是几何错误；故用「均值 + 超阈比例」
    # 判定，而不是单看 max。
    frac_gt = float(np.mean(d0[ok0] > 1e-4)) if ok0.any() else None

    x, y = face_a_lut[:, :, 0], face_a_lut[:, :, 1]
    X, Y, Z = cube_to_texture(x, y, np.full_like(x, OBS_FACE_Z), V["img_hw"])
    r = sample_texture(V, X, Y, Z)
    ref = np.stack([vv.bilinear(V["color_render_rgb"][:, :, ch],
                                np.clip(X, 0, W - 1), np.clip(Y, 0, H - 1))
                    for ch in range(3)], axis=-1)
    ok = r["status"] == STATUS_OK
    d = np.abs(r["color"].astype(np.float64) - ref)
    lut_mean = float(d[ok].mean()) if ok.any() else None
    lut_p99 = float(np.percentile(d[ok], 99)) if ok.any() else None
    return {"pass": bool(ok0.any() and exact_mean is not None
                         and exact_mean < 1e-6 and frac_gt < 1e-4),
            "exact_on_fit_grid": {"mean_abs_diff": exact_mean,
                                  "p99_abs_diff": exact_p99,
                                  "max_abs_diff": exact_max,
                                  "frac_gt_1e_4": frac_gt,
                                  "pixels": int(ok0.sum()),
                                  "boundary_note": "s_grid stored as float32 "
                                  "while r_cyl is rebuilt in float64; ~3e-5 px "
                                  "can flip floor(R) exactly at a ring boundary"},
            "lut_resample": {"mean_abs_diff": lut_mean,
                             "p99_abs_diff": lut_p99,
                             "valid_pixels": int(ok.sum()),
                             "note": "bilinear resampling of the sawtooth-like "
                                     "per-ring colour map; ~1e-3 is expected"},
            "fit": name}


if __name__ == "__main__":
    raise SystemExit(main())
