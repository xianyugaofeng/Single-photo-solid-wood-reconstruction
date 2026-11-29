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
- numpy、scipy、Pillow、opencv-python

```bash
pip install -r requirements.txt
# 按服务器驱动安装 CUDA 版 torch，例如：
# pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 系统流程

**Step 0：数据隔离（评测资产不得进入拟合目录）**

```bash
python split_obs_eval.py --src <数据集根目录> --dst obs_eval --copy-eval
# obs_eval/obs/<BLOCK>/[A-F]_col.png   -> 拟合输入
# obs_eval/eval/<BLOCK>/...            -> 标注、斜切面、CT（仅评测）
```

**Step 1：年轮检测 + 板材定位**

```bash
python 1_detect_rings.py --img obs_eval/obs/H18/A_col.png \
       --out init_fields --device auto
# 输出 init_fields/H18A_init.npz
```

**Step 2（可选）：仅重做板材定位**

```bash
python 2_estimate_board.py --init init_fields/H18A_init.npz
```

**Step 3：相位抛光 + 颜色重建**

```bash
python 3_infer_growth_field.py --init init_fields/H18A_init.npz \
       --data obs_eval/obs --out eval_out --device auto
# 输出 eval_out/H18A_polished.npz、H18A_color.npz、H18A_recon.png、H18A_colormap.png
```

**Step 4：一键运行完整流程**

```bash
python run.py all --img obs_eval/obs/H18/A_col.png \
       --data obs_eval/obs --out eval_out --device auto
```

**Step 5：评测**

```bash
# Table 1：年轮检测（3 px 口径）
python run.py eval --data-dir obs_eval/eval/H18 --init-dir init_fields \
       --init-prefix H18 --faces A

# Table 3：感知指标
python measure_table3.py --mode face --f1 init_fields --color-npz-dir eval_out \
       --faces-rgb obs_eval/obs --device auto --out table3.txt --csv table3.csv

# 体积一致性
python volume_validate.py --name H18A --init init_fields --color eval_out --out verify
```

**Step 6：可视化**

```bash
python render_figs.py --npz init_fields/H18A_init.npz \
       --col obs_eval/obs/H18/A_col.png --outdir figs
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
  contours.py           OpenCV 轮廓后处理/绘制
data_utils/             图像、npz、路径、曲线等底层工具
1_detect_rings.py       阶段 1 入口
2_estimate_board.py     阶段 2 入口（可选）
3_infer_growth_field.py 阶段 3 入口
run.py                  统一 CLI
eval_table1.py          Table 1 评测
render_figs.py          方法示意图渲染
volume_validate.py      体积一致性验证
measure_table3.py       Table 3 感知指标
cube_volume_align.py    立方体 / CT 对齐工具
split_obs_eval.py       拟合/评测数据隔离
gen_splits.py           训练/验证/测试块划分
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
