#!/usr/bin/env python3
"""Stage 3: Sec 3.6 phase polish + Eq.6/7 color -> polished/color npz."""
import argparse
import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from COMMON.color_texture import ColorReconstructor  # noqa: E402
from COMMON.data_instance import DataInstance  # noqa: E402
from COMMON.growth_field import PhasePolisher  # noqa: E402
from COMMON.params import ColorParams, PolishParams  # noqa: E402
from data_utils.paths import INFER_DIR, color_npz_path, polished_npz_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Nindel 2023 growth field + color")
    ap.add_argument("--init", required=True, help="<NAME>_init.npz")
    ap.add_argument("--out", default=INFER_DIR)
    ap.add_argument("--data", default=".", help="directory containing RGB photo")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--color-iters", type=int, default=400)
    ap.add_argument("--n-t", type=int, default=48)
    a = ap.parse_args()

    name = os.path.basename(a.init)
    if name.endswith("_init.npz"):
        name = name[:-9]
    os.makedirs(a.out, exist_ok=True)
    inst = DataInstance.from_init(name, a.init)
    PhasePolisher(PolishParams(iters=a.iters, lr=a.lr),
                  a.device).polish(inst)
    inst.save_polished(polished_npz_path(a.out, name))
    ColorReconstructor(ColorParams(iters=a.color_iters, n_t=a.n_t),
                       a.device).reconstruct(inst, data_dir=a.data,
                                             out_dir=a.out)
    inst.save_color(color_npz_path(a.out, name))
    print(f"[3_infer_growth_field] {name}: "
          f"{polished_npz_path(a.out, name)} + {color_npz_path(a.out, name)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
