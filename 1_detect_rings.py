#!/usr/bin/env python3
"""Stage 1: Sec 3.2/3.3 + Sec 3.4/3.5 -> <NAME>_init.npz"""
import argparse
import os
import sys

# 限制 BLAS 线程：逐 patch 数峰会扇出多进程，避免与 OpenBLAS/MKL 线程超订。
for _k in ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from COMMON.params import GaborParams, ImageParams, WalkParams  # noqa: E402
from COMMON.pipeline import InferencePipeline  # noqa: E402
from data_utils.paths import INIT_DIR, infer_name, init_npz_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Nindel 2023 ring detection")
    ap.add_argument("--img", required=True, help="RGB face photo")
    ap.add_argument("--name", default=None, help="<BLOCK><FACE>, default inferred")
    ap.add_argument("--out", default=INIT_DIR)
    ap.add_argument("--p", type=int, default=80)
    ap.add_argument("--q", type=int, default=80)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    name = a.name or infer_name(a.img)
    os.makedirs(a.out, exist_ok=True)
    pipe = InferencePipeline(
        image=ImageParams(), gabor=GaborParams(p=a.p, q=a.q),
        walk=WalkParams(), device=a.device)
    inst = pipe.detect(name, a.img)
    path = init_npz_path(a.out, name)
    inst.save_init(path)
    print(f"[1_detect_rings] {name}: {len(inst.fields['curve_off']) - 1} "
          f"curves -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
