"""斜切面评测的全部冻结常量（单一真源）。

平面 LUT 参数、cube_vol 契约、材质系数、状态编码都在此处定义；
所有模块只从本文件读取，禁止在别处复制第二套数值。
"plane_spec() 把这些常量导出到报告，便于逐位核对。
"""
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
