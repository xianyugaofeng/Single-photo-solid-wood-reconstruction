"""冻结的观测面颜色提示（斜切面评测协议）。

提示只来自一个木块的六个观测面 A-F；目标斜切面从不读取。文件名白名单
拒绝任何其它同前缀图像（包括未来可能出现的斜切面照片），退出码 3。
命令行入口仍为仓库根的 color_hints.py。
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", required=True)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="results/eval/color_hints")
    a = ap.parse_args(argv)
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
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {p}: global early={out['global']['early']:.3f} "
          f"late={out['global']['late']:.3f}")


if __name__ == "__main__":
    main()
