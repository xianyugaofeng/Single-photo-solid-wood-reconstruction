"""作者硬编码切面/面 LUT 的复刻与校验（纯几何，不读任何反演结果）。

所有样本共用同一张表；不按 CT 或照片估计平面位姿。
"""
import numpy as np

from .config import (COORD_HI, COORD_LO, CUT_OFFSET, CUT_SHIFT, CUT_SLOPE,
                     CUT_TYPES, DATASET_HWD, FACE_FIXED_AXIS_SIGN)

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
