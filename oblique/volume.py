"""把单张照片的反演结果装配为 cube_vol[z,x,y]，并按切面 LUT 采样虚拟切面。

复用 COMMON 的低层查询（跨环 LUT、Sec 3.4 版本）与 data_utils.fields
的共享双线性采样；本模块不重复实现拟合阶段的公式。
"""
import numpy as np

from COMMON.board_orientation import SEC34_VERSION
from COMMON.color_texture import lut_lookup_np
from data_utils.fields import bilinear

from .config import (COORD_HI, COORD_LO, CUBE_AXIS_ORDER, DEFAULT_CUBE_SIZE,
                     DEFAULT_Z_CHUNK, LAMBDA_Z_PX, MU_EARLY, MU_LATE,
                     OBS_FACE_Z, STATUS_GEOM, STATUS_INVALID, STATUS_NAMES,
                     STATUS_OK, STATUS_RING)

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
    dq = bilinear(V["d"], Xq, Yq)
    valid_at_xy = bilinear(V["valid_fit"].astype(np.float64), Xq, Yq) > 0.5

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
