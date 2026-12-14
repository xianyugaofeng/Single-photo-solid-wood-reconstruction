# 单照片实木年轮与生长纹理反演

本仓库复现 **Nindel et al., 2023**（arXiv:2302.01820v2）第 3.2–3.6 节的单照片反演流程，
面向实木年轮与生长纹理的三维重建。

该方法完全确定性：曲变 Gabor 滤波、相位引导的环行走、板材定位、相位抛光与逐环颜色图。
**不训练也不使用任何机器学习权重。**

---

## 1. 方法总览

| 阶段 | 论文 | 实现 | 设备 |
| --- | --- | --- | --- |
| 曲变 Gabor 响应 | Sec. 3.2 | `COMMON/ring_detection.py` | GPU（必需） |
| 环行走检测 | Sec. 3.3 | `COMMON/ring_detection.py` | CPU |
| 板材定位 / 环阶梯 | Sec. 3.4 | `COMMON/board_orientation.py` | CPU |
| 初始形变场 `d_init` | Sec. 3.5 | `COMMON/board_orientation.py` | CPU |
| 相位抛光 | Sec. 3.6（Stage 1） | `COMMON/growth_field.py` | GPU / CPU |
| 逐环颜色图 | Sec. 3.6（Stage 2，Eq. 6–7） | `COMMON/color_texture.py` | GPU / CPU |

关键设置与论文一致：`p = q = 80`、逐像素锚点（`stride = 1`）、工作分辨率 `750 × 735`、
环边界取 `I_φ = +π/2`（亮度负向过零点）、500 次 Adam 迭代（`lr = 0.03`）、无正则项，
且形变优化与颜色优化严格分离。

---

## 2. 仓库结构

```text
.
├── COMMON/
│   ├── params.py             # Image/Gabor/Walk/Board/Polish/Color 参数类
│   ├── data_instance.py      # DataInstance：图像、相位、曲线、板材、形变、颜色
│   ├── ring_detection.py     # RingDetector：曲变 Gabor（3.2）+ 环行走（3.3）
│   ├── board_orientation.py  # BoardEstimator：树心、环阶梯、d_init（3.4/3.5）
│   ├── growth_field.py       # PhasePolisher：相位抛光（3.6 Stage 1）
│   ├── color_texture.py      # ColorReconstructor：逐环颜色图（3.6 Stage 2）
│   ├── pipeline.py           # InferencePipeline：三阶段编排
├── oblique/                  # 斜切面评测子系统（见 README）
│   ├── config.py             # 冻结常量与 spec（单一真源）
│   ├── luts.py               # 作者硬编码 LUT 复刻 + 校验
│   ├── volume.py             # 反演结果 -> cube_vol -> 虚拟切面采样
│   ├── compare.py            # 真实 cut 照片 + 差异统计 + 确定性产物
│   ├── discover.py           # 数据集资产枚举
│   ├── verify.py             # 索引 / 轴序 / depth-0 自检
│   ├── metrics.py            # DISTS / VGG-SWD2 / VGG-style
│   ├── hints.py              # 观测面颜色提示（eval-only）
│   └── cli.py                # 命令行编排
├── results/                  # 全部运行产物（见 results/README.md）
├── data_utils/               # 图像、npz、路径、曲线、常量等底层工具
├── 1_detect_rings.py         # 检测 + 板材定位 -> <NAME>_init.npz
├── 2_estimate_board.py       # 仅重做板材定位
├── 3_infer_growth_field.py   # 抛光 + 颜色 -> polished/color npz
├── run.py                    # 统一 CLI：detect | board | infer | all | eval
├── tools/                    # 后处理工具包：python -m tools <group>
│   ├── data.py               # obs/eval 隔离 + train/val/test 划分
│   ├── report.py             # Table 3 指标 + 方法示意图
│   ├── eval.py               # Table 1 年轮检测评测
│   ├── volume.py             # 体积一致性验证（Sec 4.2）
│   └── __main__.py           # 统一 CLI 入口





├── test_blocks.json          # 权威测试块列表（38 块）
├── requirements.txt
├── README.md                 # 项目总览
├── RUN.md                    # 本文件
├── TRAINING_MANIFEST.md      # 数据划分、调参记录、论文一致性
├── AUDIT_3.2-3.6.md          # 论文逐节核查
└── CHANGELOG.md
```

---

## 3. 环境安装

```bash
pip install -r requirements.txt
# 按服务器驱动安装 CUDA 版 PyTorch，例如：
# pip install torch --index-url https://download.pytorch.org/whl/cu121
```

阶段 1 需要 GPU（批量 FFT 相关与 `grid_sample`）。阶段 3 可在 CPU 上运行，但速度较慢。
`--device auto` 会在可用时选择 CUDA，否则回退到 CPU。

---

## 4. 数据布局

一个木块（block）包含六个正交面的照片：

```text
<数据集根目录>/<BLOCK>/
├── A_col.png ... F_col.png     # 正交面照片（拟合输入）
├── A_ann.png ... F_ann.png     # 人工年轮标注（仅评测）
├── cut1_col.png, cut2_col.png  # 斜切面照片（仅评测）
└── vol_ct.npz                  # CT 体积真值（仅评测）
```

每个木块只用一张面照片进行反演（默认 A 面）。标注、斜切面与 CT 资产**只用于评测**，
不得进入拟合目录。`python -m tools data isolate` 负责建立隔离目录：

```bash
python -m tools data isolate --src <数据集根目录> --dst results/data/obs_eval --copy-eval
# results/data/obs_eval/obs/<BLOCK>/[A-F]_col.png   -> 拟合输入
# results/data/obs_eval/eval/<BLOCK>/...            -> 评测资产
```

所有图像在检测前统一用 LANCZOS 缩放到论文工作分辨率（`750 × 735`，长边 750）。

---

## 5. 快速开始

```bash
# 一张面跑完整流程
python run.py all \
    --img results/data/obs_eval/obs/H18/A_col.png \
    --data results/data/obs_eval/obs \
    --out results/infer \
    --device auto

# 或分阶段运行
python 1_detect_rings.py --img results/data/obs_eval/obs/H18/A_col.png --out results/init --device auto
python 3_infer_growth_field.py --init results/init/H18A_init.npz \
       --data results/data/obs_eval/obs --out results/infer --device auto

# 仅重做板材定位（默认就地写回）
python 2_estimate_board.py --init results/init/H18A_init.npz

# Table 1 评测（data-dir 是包含 <FACE>_ann.png 的目录；
# --init-prefix 用于拼出 "<BLOCK><FACE>_init.npz"）
python run.py eval --data-dir results/data/obs_eval/eval/H18 --init-dir results/init \
       --init-prefix H18 --faces A

# 出图
python -m tools report figs --npz results/init/H18A_init.npz \
       --col results/data/obs_eval/obs/H18/A_col.png --outdir results/figs
```

输出：

```text
results/init/<NAME>_init.npz
results/infer/<NAME>_polished.npz
results/infer/<NAME>_color.npz
results/infer/<NAME>_recon.png
results/infer/<NAME>_colormap.png
results/figs/<NAME>_gabor_phase.png
results/figs/<NAME>_detected_rings.png
```

---

## 6. 流程细节

### 6.1 年轮检测（Sec. 3.2–3.3）

1. 对灰度照片做高通，用结构张量估计局部方向场（`st_orientation`）。
2. 在弯曲法向剖面上数峰，得到逐像素环周期（`estimate_patch_freq_field`，`p = q = 80`）。
3. 对所有像素的弯曲图块累加复数 Gabor 响应（`curved_gabor_accumulate`），取
   `I_φ = arg(I_re + i·I_im)`。
4. 在 `I_φ ≈ +π/2` 处播种，沿局部方向场双向行走（`walk_rings`），再合并碎片、过滤短曲线。

相位定义与论文一致：`P' = P * K`（卷积），`K_re = cos`、`K_im = sin`，无相位偏移。
环边界即 `I_φ = +π/2` 处的亮度负向过零点。

### 6.2 板材定位与 `d_init`（Sec. 3.4–3.5）

`BoardEstimator` 由检测曲线构建环阶梯，在最宽环距之间定位树心投影，用中位环距估计径向尺度，
再在初值邻域内暴力搜索径向尺度与 x-translation。随后用 Huber IRLS 拟合逐环偏移剖面 `o(k)`，
得到初始形变场 `d_init`。

### 6.3 相位抛光与颜色重建（Sec. 3.6）

- **Stage 1（`PhasePolisher`）**：固定板材，逐像素优化全分辨率径向位移场 `d`，目标为
  `E = mean wrap(I_φ − J_φ)²`（500 次迭代，Adam，`lr = 0.03`，无正则项）。
- **Stage 2（`ColorReconstructor`）**：冻结 `d`，在原 RGB 照片上拟合逐环颜色函数
  `c_k(q_r)`（Eq. 6–7），输出 `c_lut_rgb`、纯模型渲染以及早材/晚材过渡。

因此阶段 3 必须通过 `--data` 提供原始彩色照片；init npz 中的灰度 `J` 不足以重建颜色。

---

## 7. 输出契约

`<NAME>_init.npz`

| 分组 | 字段 |
| --- | --- |
| 图像 / 相位 | `J`、`J_phi`、`J_mag`、`I_re`、`I_im`、`valid`、`phase_def`、`H`、`W` |
| 曲线 | `curve_xy`、`curve_off` |
| 方向场 | `cos_t`、`sin_t`、`across`、`tangent` |
| 板材 / 形变 | `pith`、`pith_x`、`pith_y`、`x_translation`、`ring_width`、`d_init`、`sec34_version` |

`<NAME>_polished.npz`：`d_opt`、`ring_w`、`init_rmse`、`final_rmse`、`name`。

`<NAME>_color.npz`：`c_lut_rgb`、`color_render_rgb`、`c_lut`、`color_render`、
`transitions`、`latewood`、`d`、`pith`、`ring_w`、`J_phi_resolved`、`s_grid`、
`valid_phase`、`across`、`x_translation`、`sec34_version`、`name`。

曲线以扁平 `curve_xy` + 偏移 `curve_off` 保存，可用
`COMMON.ring_detection.unpack_curves` 还原为曲线列表。

---

## 8. 评测

### Table 1：年轮检测（Sec. 4.3）

`python -m tools eval` 从每个 init npz 读取最终曲线，用 `mask_from_curves` 栅格化，并与人工标注
在工作分辨率下按 3 px 容差比较：

- 灵敏度：`sens@1pt`（论文口径）、`sens@8pts`、`sens@all`、`sens@pix`；
- 精确率：`pre@comp`（连通分量命中率）、`pre@pix`；
- 可选 `--space ann` 在标注空间评测。

```bash
python run.py eval --data-dir results/data/obs_eval/eval/H18 --init-dir results/init \
       --init-prefix H18 --faces A
```

### Table 3：感知指标

`python -m tools report table3` 计算 DISTS、VGG-SWD2 与 VGG 风格指标，并可用 `--csv` 导出完整 Table 3 行。
离线评测时用 `--vgg-weights` 指定本地权重。

### 体积一致性

`python -m tools volume` 检查重建体积与拟合曲面模型是否一致；`python -m tools oblique` 提供
立方体与 CT 的对齐工具。

---

## 9. 可复现性与环境

- `--device auto` 为默认值。阶段 1 在无 CUDA 时会给出明确错误并立即终止。
- 入口脚本在导入 NumPy 前将 `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、
  `MKL_NUM_THREADS` 设为 `1`，避免多核服务器上的线程超订。
- 代码中没有硬编码绝对路径。如需限制读写根目录，可设置
  `DENDRO_ALLOWED_ROOT=/abs/path`；未设置时不限制。
- 测试块列表以 `test_blocks.json` 为准。拟合过程不得读取 `cut*`、`vol_ct*` 或 `*_ann`
  资产；`python -m tools data isolate` 在目录层面保证隔离。
- 在相同输入图像与代码版本下，结果可复现；优化阶段使用固定迭代次数与学习率。

---

## 10. 常见问题

| 现象 | 原因 / 处理 |
| --- | --- |
| `estimate_patch_freq_field 需要 GPU ...` | 阶段 1 仅支持 GPU；换到 CUDA 机器或安装 CUDA 版 PyTorch。 |
| `[board] tree-center search failed` | 合法曲线太少（图像质量差、面选错或检测失败）。检查 `curve_xy` 或重跑检测。 |
| `no COLOUR face photo under ...` | 阶段 3 需要原始 RGB 照片；把 `--data` 指向包含 `<BLOCK>/<FACE>_col.png` 的目录。 |
| `... is L (grayscale)` | 颜色参考必须是 RGB；不要传标注图或灰度图。 |
| OpenBLAS 内存分配错误 | 在启动 shell 中导出 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`。 |
| 颜色 npz 缺字段 | 重跑 `3_infer_growth_field.py`；下游脚本会拒绝不完整的 npz。 |

---

## 11. 相关文档

- `README.md`：项目总览与快速入口。
- `TRAINING_MANIFEST.md`：数据划分、调参记录、防泄漏控制与论文一致性。
- `AUDIT_3.2-3.6.md`：论文逐节核查。
- `CHANGELOG.md`：实现历史与分支取舍。

## 12. 引用

Nindel et al., 2023. arXiv:2302.01820v2. 本仓库中的节号均指该预印本。
