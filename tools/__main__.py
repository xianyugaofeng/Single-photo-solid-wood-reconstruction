"""工具统一入口：python -m tools <group> [subcommand] [args]。

group:
  data     obs/eval 隔离 + 训练/验证/测试划分
  report   Table-3 感知指标 + 方法示意图
  eval     Table-1 年轮检测口径评测
  volume   体积一致性验证（Sec 4.2）
  oblique  虚拟斜切面渲染 + 对比 + 对齐自检
  hints    观测面颜色提示（eval-only）

每个 group 暴露 main(argv=None)，自行解析剩余参数；本文件只按名字分发。
"""
import argparse

from . import data as data_mod
from . import report as report_mod
from . import eval as eval_mod
from . import volume as volume_mod
from oblique import cli as oblique_cli, hints as oblique_hints

GROUPS = {
    "data": data_mod.main,
    "report": report_mod.main,
    "eval": eval_mod.main,
    "volume": volume_mod.main,
    "oblique": oblique_cli.main,
    "hints": oblique_hints.main,
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", choices=tuple(GROUPS))
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    return GROUPS[a.group](a.rest)


if __name__ == "__main__":
    main()
