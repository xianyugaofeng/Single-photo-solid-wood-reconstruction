# 单照片实木年轮与生长纹理反演

本仓库复现 **Nindel et al., 2023**（arXiv:2302.01820v2）第 3.2–3.6 节的单照片反演流程：
从一张木块外表面照片出发，检测年轮、估计板材位置、求解径向生长场，并重建逐环颜色纹理。

该方法完全确定性：曲变 Gabor 滤波、相位引导的环行走、板材定位、相位抛光与逐环颜色图，
**不训练也不使用任何机器学习权重**。

## 方法摘要

给定一张木块面照片，流程分为三阶段：

1. **年轮检测（Sec. 3.2–3.3）**：在局部方向场上构造曲变 Gabor 核，对所有像素的弯曲图块
   累加复数响应得到相位场 `I_φ`；在 `I_φ ≈ +π/2`（亮度负向过零，即真实环边界）处播种，
   沿方向场双向行走，得到年轮曲线。
2. **板材定位与初始形变（Sec. 3.4–3.5）**：由检测曲线的环阶梯找到树心投影、中位环距与
   x-translation，再用 Huber IRLS 拟合逐环偏移剖面，得到初始径向形变场 `d_init`。
3. **相位抛光与颜色重建（Sec. 3.6）**：固定板材，逐像素优化径向位移场 `d`，使模型相位
   逼近 `J_φ`；随后冻结 `d`，拟合逐环颜色图 `c_k(q_r)`（Eq. 6–7），生成纯模型渲染。

## 代码运行方式

### 环境配置

- Python 3.10+
- PyTorch 2.x（阶段 1 需要 CUDA；阶段 3 可用 CPU 但较慢）
- numpy、scipy、Pillow

```bash
pip install -r requirements.txt
# 按服务器驱动安装 CUDA 版 torch，例如：
# pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 系统流程

**Step 0：数据隔离（评测资产不得进入拟合目录）**

```bash
python -m tools data isolate --src <数据集根目录> --dst obs_eval --copy-eval
# obs_eval/obs/<BLOCK>/[A-F]_col.png   -> 拟合输入
# obs_eval/eval/<BLOCK>/...            -> 标注、斜切面、CT（仅评测）
```

**Step 1：年轮检测 + 板材定位**

```bash
python 1_detect_rings.py --img obs_eval/obs/H18/A_col.png \
       --out results/init --device auto
# 输出 results/init/H18A_init.npz
```

**Step 2（可选）：仅重做板材定位**

```bash
python 2_estimate_board.py --init results/init/H18A_init.npz
```

**Step 3：相位抛光 + 颜色重建**

```bash
python 3_infer_growth_field.py --init results/init/H18A_init.npz \
       --data obs_eval/obs --out results/infer --device auto
# 输出 results/infer/H18A_polished.npz、H18A_color.npz、H18A_recon.png、H18A_colormap.png
```

**Step 4：一键运行完整流程**

```bash
python run.py all --img obs_eval/obs/H18/A_col.png \
       --data obs_eval/obs --out results/infer --device auto
```

**Step 5：评测**

```bash
# Table 1：年轮检测（3 px 口径）
python run.py eval --data-dir obs_eval/eval/H18 --init-dir results/init \
       --init-prefix H18 --faces A

# Table 3：感知指标
python -m tools report table3 --mode face --f1 results/init --color-npz-dir results/infer \
       --faces-rgb obs_eval/obs --device auto --out results/eval/table3.txt \
       --csv results/eval/table3.csv

# 体积一致性
python -m tools volume --name H18A --init results/init --color results/infer --out results/eval/volume
```

**Step 6：可视化**

```bash
python -m tools report figs --npz results/init/H18A_init.npz \
       --col obs_eval/obs/H18/A_col.png --outdir results/figs
```

## 项目结构

```text
COMMON/                 论文各阶段的类实现
  params.py             参数 dataclass
  data_instance.py      统一数据容器与 npz 读写
  ring_detection.py     Sec 3.2/3.3：曲变 Gabor + 环行走
  board_orientation.py  Sec 3.4/3.5：树心、环阶梯、d_init
  growth_field.py       Sec 3.6 Stage 1：相位抛光
  color_texture.py      Sec 3.6 Stage 2：逐环颜色图
  pipeline.py           三阶段编排
oblique/                斜切面评测子系统
  config.py             冻结常量与 spec（单一真源）
  luts.py               作者硬编码切面/面 LUT 复刻与校验
  volume.py             反演结果 -> cube_vol -> 虚拟切面采样
  compare.py            真实 cut 照片、差异统计、确定性产物
  discover.py           数据集资产枚举与结果定位
  verify.py             索引往返 / 轴序 / depth-0 自检
  metrics.py            DISTS / VGG-SWD2 / VGG-style 感知指标
  hints.py              观测面颜色提示（eval-only）
  cli.py                命令行编排入口
data_utils/             图像、npz、路径、曲线等底层工具
results/                全部运行产物（见 results/README.md）
1_detect_rings.py       阶段 1 入口
2_estimate_board.py     阶段 2 入口（可选）
3_infer_growth_field.py 阶段 3 入口
run.py                  统一 CLI
tools/                  后处理工具包（python -m tools <group>）
  data.py               obs/eval 隔离 + train/val/test 划分
  report.py             Table 3 指标 + 方法示意图
  eval.py               Table 1 年轮检测评测
  volume.py             体积一致性验证（Sec 4.2）
  __main__.py           统一 CLI 入口





test_blocks.json        权威测试块列表（38 块）
```

## 输出契约

| 文件 | 主要内容 |
| --- | --- |
| `<NAME>_init.npz` | `J`、`J_phi`、`J_mag`、`valid`、`curve_xy`、`curve_off`、`cos_t`、`sin_t`、`across`、`pith`、`x_translation`、`ring_width`、`d_init` |
| `<NAME>_polished.npz` | `d_opt`、`ring_w`、`init_rmse`、`final_rmse` |
| `<NAME>_color.npz` | `c_lut_rgb`、`color_render_rgb`、`c_lut`、`color_render`、`transitions`、`latewood`、`d`、`s_grid`、`J_phi_resolved` |
| `<NAME>_recon.png` | 纯模型渲染的颜色纹理 |
| `<NAME>_colormap.png` | 拟合得到的逐环颜色图 |

## 文档

- [RUN.md](RUN.md)：安装、数据布局、命令行与输出说明
- [TRAINING_MANIFEST.md](TRAINING_MANIFEST.md)：数据划分、调参记录、防泄漏与论文一致性
- [AUDIT_3.2-3.6.md](AUDIT_3.2-3.6.md)：论文逐节核查
- [CHANGELOG.md](CHANGELOG.md)：实现历史与分支取舍

## 引用

Nindel et al., 2023. arXiv:2302.01820v2. 本文档中的节号均指该预印本。
