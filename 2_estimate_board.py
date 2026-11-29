#!/usr/bin/env python3
"""Stage 2: Sec 3.4/3.5 board placement -> augment <NAME>_init.npz"""
import argparse
import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from COMMON.board_orientation import BoardEstimator  # noqa: E402
from COMMON.data_instance import DataInstance  # noqa: E402
from data_utils.paths import init_npz_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Nindel 2023 board estimation")
    ap.add_argument("--init", required=True, help="<NAME>_init.npz")
    ap.add_argument("--out", default=None, help="output npz (default in-place)")
    a = ap.parse_args()

    name = os.path.basename(a.init)
    if name.endswith("_init.npz"):
        name = name[:-9]
    out = a.out or init_npz_path(os.path.dirname(a.init) or ".", name)
    inst = DataInstance.from_init(name, a.init)
    BoardEstimator().estimate(inst)
    inst.save_init(out)
    print(f"[2_estimate_board] {name}: pith=({float(inst.fields['pith_x']):.1f},"
          f"{float(inst.fields['pith_y']):.1f}) "
          f"T={float(inst.fields['ring_width']):.1f}px -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
