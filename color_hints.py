#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""color_hints.py -- frozen shared color hints, observed faces ONLY.
Protocol: hints come from the six observed faces (A-F) of a block, shared by
all methods; the target oblique cut is never read. Enforced by filename
allowlist: only ^<BLOCK>[A-F]\\.png$ (plain photos) and their _arl ground
truth are accepted; any other file with this block prefix -- including any
future oblique-cut photo -- is refused with exit code 3.

Hint definition (frozen v1): per-face earlywood ~= p85 brightness (bright),
latewood ~= p15 (dark); plus block-global medians. Methods map these onto
their own colormaps; they MUST NOT recompute color from the target cut.
Usage: python color_hints.py --block H18 --data ./data --out ./color_hints
"""
import argparse
import json
import os
import re
import sys

try:
    from PIL import Image
except ImportError:
    print("ERROR: pillow required", file=sys.stderr)
    sys.exit(2)

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="./color_hints")
    a = ap.parse_args()
    # Two accepted naming schemes for the SAME thing (Mokume cube dir vs ImagePairs):
    #   <BLOCK><F>.png            e.g. H18A.png          (ImagePairs, processed)
    #   <F>_col.png               e.g. A_col.png         (Mokume cube dir)
    # Allowed companions (eval-only / never used for color):
    #   <BLOCK><F>_arl*.png, <F>_ann.png, <F>_arl-unet.png
    # Anything else in the directory (an oblique-cut photo, an extra render,
    # an unknown file) is REFUSED with exit 3, so hints can never leak from
    # the target cut.
    pat_block = re.compile(rf"^{re.escape(a.block)}[A-F](_arl(-unet)?|_ann)?\.png$")
    pat_face = re.compile(r"^[A-F]_(col|ann|arl(-unet)?)\.png$")
    faces = {}
    for fn in sorted(os.listdir(a.data)):
        ext = os.path.splitext(fn)[1].lower()
        if ext not in (".png", ".jpg", ".jpeg"):
            continue                       # volumes/weights: not observations
        mb = pat_block.match(fn)
        mf = pat_face.match(fn)
        if not (mb or mf):
            print(f"REFUSED (not an observed face / unknown image): {fn}",
                  file=sys.stderr)
            sys.exit(3)
        face = mb.group(0)[len(a.block)] if mb else fn[0]
        is_color = fn.endswith(f"{face}.png") if mb else fn.endswith("_col.png")
        if not is_color:
            continue                       # ann / unet: eval-only, no color from it
        img = np.array(Image.open(os.path.join(a.data, fn)).convert("L"),
                       dtype=np.float64) / 255.0
        faces[face] = {
            "early": float(np.percentile(img, 85)),
            "late": float(np.percentile(img, 15)),
            "median": float(np.median(img)),
        }
    if len(faces) != 6:
        print(f"ERROR: need 6 faces A-F, found {sorted(faces)}", file=sys.stderr)
        sys.exit(4)
    es = [v["early"] for v in faces.values()]
    ls = [v["late"] for v in faces.values()]
    out = {"block": a.block, "version": 1, "source": "observed faces A-F only",
           "faces": faces,
           "global": {"early": float(np.median(es)), "late": float(np.median(ls))}}
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, f"{a.block}_hints.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"wrote {p}: global early={out['global']['early']:.3f} "
          f"late={out['global']['late']:.3f}")


if __name__ == "__main__":
    main()
