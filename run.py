#!/usr/bin/env python3
"""统一入口：detect / board / infer / all / eval。

对应论文三阶段：
  detect  -> 1_detect_rings.py   (Sec 3.2/3.3)
  board   -> 2_estimate_board.py (Sec 3.4/3.5)
  infer   -> 3_infer_growth_field.py (Sec 3.6)
  all     -> 三阶段串行
"""
import argparse
import os
import subprocess
import sys

# 逐 patch 数峰的多进程与 BLAS 线程分离，避免远端多核机器超订。
for _k in ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS",
           "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from COMMON.pipeline import InferencePipeline  # noqa: E402
from data_utils.paths import infer_name, init_npz_path  # noqa: E402


def _pipeline(a):
    return InferencePipeline(device=a.device)


def cmd_detect(a):
    name = a.name or infer_name(a.img)
    os.makedirs(a.out, exist_ok=True)
    pipe = _pipeline(a)
    inst = pipe.detect(name, a.img)
    inst.save_init(a.init or init_npz_path(a.out, name))
    return 0


def cmd_board(a):
    name = a.name
    if name is None:
        name = os.path.basename(a.init)
        if name.endswith("_init.npz"):
            name = name[:-9]
    pipe = _pipeline(a)
    inst = pipe.board(name, a.init)
    inst.save_init(a.out_npz or a.init)
    return 0


def cmd_infer(a):
    name = a.name
    if name is None:
        name = os.path.basename(a.init)
        if name.endswith("_init.npz"):
            name = name[:-9]
    from COMMON.data_instance import DataInstance
    inst = DataInstance.from_init(name, a.init)
    _pipeline(a).infer(inst, data_dir=a.data, out_dir=a.out)
    return 0


def cmd_all(a):
    name = a.name or infer_name(a.img)
    _pipeline(a).run(name, photo_path=a.img, out_dir=a.out,
                     data_dir=a.data, detect=True)
    return 0


def cmd_eval(a):
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "eval_table1.py")
    return subprocess.run([sys.executable, script, *a.rest]).returncode


def build_parser():
    ap = argparse.ArgumentParser(description="Nindel 2023 unified runner")
    sp = ap.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", default="auto")

    p = sp.add_parser("detect", parents=[common], help="Sec 3.2/3.3 + 3.4/3.5")
    p.add_argument("--img", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--init", default=None)
    p.add_argument("--out", default="init_fields")
    p.set_defaults(func=cmd_detect)

    p = sp.add_parser("board", parents=[common], help="Sec 3.4/3.5")
    p.add_argument("--init", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--out-npz", dest="out_npz", default=None)
    p.set_defaults(func=cmd_board)

    p = sp.add_parser("infer", parents=[common], help="Sec 3.6")
    p.add_argument("--init", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--data", default=".")
    p.add_argument("--out", default="c_out")
    p.set_defaults(func=cmd_infer)

    p = sp.add_parser("all", parents=[common], help="完整三阶段")
    p.add_argument("--img", required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--data", default=".")
    p.add_argument("--out", default="c_out")
    p.set_defaults(func=cmd_all)

    p = sp.add_parser("eval", help="Table 1 evaluation")
    p.add_argument("rest", nargs=argparse.REMAINDER)
    p.set_defaults(func=cmd_eval)
    return ap


def main():
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
