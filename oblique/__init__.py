"""斜切面（oblique cut）评测子系统。

把单张照片反演出的 solid texture 装配为 cube_vol[z,x,y]，用作者硬编码的
切面 LUT 采样虚拟斜切面，与真实 cut 照片对比，并做对齐自检。

分层（只向下依赖，不反向引用上层脚本）：
  config    冻结常量与 spec（单一真源）
  luts      作者硬编码 LUT 的复刻与校验
  volume    反演结果 -> cube_vol -> 虚拟切面采样
  compare   真实 cut 照片读取、差异统计、确定性产物落盘
  verify    索引往返 / 轴序 / depth-0 闭环自检
  cli       命令行编排入口
  metrics   DISTS / VGG-SWD2 / VGG-style 感知指标（惰性 import torch）

命令行入口仍为仓库根的 cube_volume_align.py；它只转发到 cli.main()。
"""
from . import config, luts, volume, compare, verify, discover  # noqa: F401

__all__ = ["config", "luts", "volume", "compare", "verify", "discover"]
