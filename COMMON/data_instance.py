"""单张面照片的数据容器：图像、相位、曲线、板位、形变、颜色。"""
import numpy as np

from data_utils.image_io import load_gray_01
from data_utils.npz_io import load_npz, save_npz


class DataInstance:
    def __init__(self, name, photo_path=None, gray=None, fields=None):
        self.name = name
        self.photo_path = photo_path
        self.gray = gray
        self.fields = dict(fields or {})

    # ---- 构造
    @classmethod
    def from_photo(cls, name, photo_path, image):
        gray = load_gray_01(photo_path, size=(image.width, image.height))
        return cls(name, photo_path=photo_path, gray=gray)

    @classmethod
    def from_init(cls, name, init_path):
        z = load_npz(init_path)
        fields = {k: z[k] for k in z.files}
        gray = np.asarray(fields["J"], dtype=np.float64) if "J" in fields else None
        return cls(name, gray=gray, fields=fields)

    # ---- 访问
    def get(self, key, default=None):
        return self.fields.get(key, default)

    def require(self, key):
        if key not in self.fields:
            raise KeyError(f"[{self.name}] missing field {key!r} in npz")
        return self.fields[key]

    @property
    def shape(self):
        if self.gray is not None:
            return self.gray.shape
        return tuple(self.fields["J"].shape)

    # ---- 落盘
    def _write(self, path, keys):
        payload = {k: self.fields[k] for k in keys if k in self.fields}
        payload.setdefault("name", np.asarray(self.name))
        save_npz(path, **payload)
        return path

    def save_init(self, path):
        keys = [
            "J", "J_phi", "J_mag", "I_re", "I_im", "valid",
            "curve_xy", "curve_off",
            "cos_t", "sin_t", "across", "tangent",
            "pith", "pith_x", "pith_y", "x_translation",
            "ring_width", "d_init", "sec34_version", "ann_sens", "ann_prec",
            "phase_def", "H", "W",
        ]
        return self._write(path, keys)

    def save_polished(self, path, **extra):
        self.fields.update(extra)
        return self._write(path, ["d_opt", "ring_w", "init_rmse",
                                  "final_rmse", "name"])

    def save_color(self, path, **extra):
        self.fields.update(extra)
        return self._write(path, [
            "c_lut_rgb", "color_render_rgb", "c_lut", "color_render",
            "transitions", "latewood", "d", "pith", "ring_w", "name",
            "J_phi_resolved", "s_grid", "valid_phase", "across",
            "x_translation", "sec34_version",
        ])
