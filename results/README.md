# results/ 产物布局

所有脚本生成的运行结果都放在本目录下（入口脚本的默认 `--out` 已指向对应子目录）。

| 子目录 | 内容 | 生成脚本 |
| --- | --- | --- |
| `init/` | `<NAME>_init.npz`（曲线、相位、板位、`d_init`） | `1_detect_rings.py` / `run.py detect` |
| `infer/` | `<NAME>_polished.npz`、`_color.npz`、`_recon.png`、`_colormap.png` | `3_infer_growth_field.py` / `run.py infer,all` |
| `eval/` | Table 1/3 指标、体积报告与历史验证快照 | `python -m tools eval` / `python -m tools report table3` / `python -m tools volume` |
| `oblique/` | 虚拟斜切面、坐标 LUT、对齐自检报告 | `python -m tools oblique` → `oblique/cli.py` |
| `figs/` | `_gabor_phase.png`、`_detected_rings.png` | `python -m tools report figs` |
| `data/obs_eval/` | 观测面 / 评测资产隔离 | `python -m tools data isolate` |
| `data/splits/` | `train/val/test_blocks.txt`、`split_report.json` | `python -m tools data splits` |
| `recon/`、`regression/`、`diag/` | 早期复现与里程碑产物（只读历史） | — |

`results/` 内文件均为生成物；改动入口脚本的 `--out` 可覆盖默认位置。
