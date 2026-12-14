# 训练与评测协议

本文档定义 **Nindel et al., 2023**（arXiv:2302.01820v2）复现实验的数据划分、调参记录、
防泄漏控制与论文一致性说明。仓库中报告的数值均以本文件为准。

> **范围说明**：年轮提取器**没有学习权重**。曲变 Gabor 滤波器组是解析核，所有适配都是
> 逐木块的单样本优化。因此，下文所说的“训练”指在训练集上确定性地选择超参数，
> 而不是梯度拟合。

---

## 1. 方法摘要

| 组件 | 是否学习 | 是否逐块适配 |
| --- | --- | --- |
| 曲变 Gabor 滤波器组（Sec. 3.2） | 否（解析核） | 否 |
| 环行走检测（Sec. 3.3） | 否 | 否 |
| 板材定位（Sec. 3.4） | 否 | 是（逐面） |
| 初始形变场 `d_init`（Sec. 3.5） | 否 | 是（逐面） |
| 相位抛光（Sec. 3.6） | 否 | 是（逐面） |
| 逐环颜色图（Sec. 3.6） | 否 | 是（逐面） |

---

## 2. 数据集与划分

一个木块（block）包含六个正交面的照片。测试块的判定规则是：木块目录中存在斜切面照片
（`cut*_col.png`）。

| 划分 | 规则 | 数量 | 用途 |
| --- | --- | ---: | --- |
| **测试集** | 含 `cut*_col.png`，并列入 `test_blocks.json` | 38 | 仅报告 |
| **训练集** | 其余木块，按树种（块名前缀）分层 | 116 | 超参数选择 |
| **验证集** | 按树种分层留出 20% | 36 | 超参数验证 |

统计口径：共 191 个木块目录，其中 190 个为有效木块，`New folder` 一个目录被跳过。
`train ∪ val ∪ test` 三者互不相交。

生成划分文件：

```bash
python -m tools data isolate --src <数据集根目录> --dst obs_eval --copy-eval
python -m tools data splits --src <数据集根目录>
# -> train_blocks.txt、val_blocks.txt、test_blocks.txt、split_report.json
```

`test_blocks.txt` 会与 `test_blocks.json` 校验；以 JSON 文件为权威。

### 测试块列表（38）

```text
B08  B10   BW02 BW06  CH04 CH06  CN01 CN03
H01  H06   H11  H14   IC04 IC06  K04  K08
KR01 KR07  MP04 MP07  MZ03 MZ08  N01  N07
NR04 NR10  P06  P10   RO03 RO09  S02  S08
SG03 SG06  SG15 SG16  TC04 TC05
```

---

## 3. 超参数调优记录

仅使用训练集木块。调参是一次性开发成本，**不计入**逐块适配时间。

| 项目 | 参数 | 使用木块 |
| --- | --- | --- |
| 幅度门限 / 行走 | 相位平滑 sigma、种子幅度分位、行走宽限 | H18E、H17C、H03A |
| C 阶段平衡 | 幅度分位、迭代次数（无 TV、全分辨率场） | H18E、H03A |
| 运行时脚手架 | 单照片推理与计时 | H18（训练块） |

> 历史说明：早期版本的调参曾误用 2 个测试块的面，相关数值已作废，未被本仓库任何结果引用。

固定为论文参数（未调优）：

| 参数 | 取值 |
| --- | --- |
| Gabor 图块尺寸 | `p = q = 80` |
| 锚点步长 | `1`（逐像素） |
| 工作分辨率 | `750 × 735`（长边 750，LANCZOS） |
| 环边界目标 | `I_φ = +π/2`（负向过零点） |
| 相位定义 | `P' = P * K`，`K_re = cos`，`K_im = sin`，无偏移 |
| 抛光迭代 / 学习率 | `500` / `0.03` |
| 颜色迭代 / 学习率 | `400` / `0.05` |
| 正则项 | 无 |
| 形变场 | 全分辨率、直接优化 |
| 颜色阶段 | 形变与颜色分离优化 |

---

## 4. 防泄漏控制

拟合路径只能看到六个正交面的彩色照片。以下资产**仅用于评测**：

- `cut1_col.png`、`cut2_col.png`：斜切面照片；
- `vol_ct.npz`：CT 体积真值；
- `A_ann.png … F_ann.png`：人工年轮标注。

控制措施：

1. `python -m tools data isolate` 将 `obs/<BLOCK>/[A-F]_col.png` 与 `eval/<BLOCK>/...` 分离，
   拟合只指向 `obs/`。
2. `1_detect_rings.py` / `run.py` 只读取显式传入的单张图像路径，不存在可能误扫评测资产的
   隐式目录遍历。
3. 标注只由 `python -m tools eval` 在推理完成后读取。
4. `python -m tools data splits` 校验训练/测试、验证/测试互不相交。

任何报告数值都必须由评测脚本读取**评测目录**产生，禁止在这些资产上调参。

---

## 5. 计时协议

- **学习时间**：`0 s`，不训练任何权重。
- **适配时间**：按面、按阶段分别计时。代码本身不落盘计时文件，建议在外部包装：

  ```bash
  /usr/bin/time -v python 1_detect_rings.py --img <照片> --out results/init --device auto
  /usr/bin/time -v python 3_infer_growth_field.py --init <npz> --data <目录> --out results/infer --device auto
  ```

请分别报告两个阶段。检测阶段是瓶颈（`p = q = 80` 时需对所有像素累加曲变 Gabor）。

---

## 6. 与论文的一致性

| 方面 | 论文（Nindel 2023） | 本仓库 |
| --- | --- | --- |
| 学习权重 | 无 | 无 |
| Gabor 图块 | `p = q = 80` | `p = q = 80` |
| 锚点采样 | 逐像素 | `stride = 1` |
| 环边界 | `I_φ = π/2`，负向过零 | `I_φ = +π/2`，无偏移 |
| 相位二义性 | 固定取向；越过投影树心后翻转 180°；以“最年轻环在底部”兜底 | 全局符号 + 半环偏移（`resolve_phase_sign`） |
| 板材定位 | 树心投影、中位环距、局部暴力搜索 | `BoardEstimator`（Sec. 3.4） |
| 初始场 | 逐环偏移剖面 | 环阶梯上的 Huber IRLS（Sec. 3.5） |
| 抛光 | 全分辨率直接优化、相位残差、无正则 | 相同（`polish`，500 次，lr 0.03） |
| 颜色 | 逐环 `c_k(q_r)`，形变冻结 | 相同（`reconstruct_color`，Eq. 6–7） |
| 标注使用 | 仅评测（Table 1） | 仅评测（`python -m tools eval`） |
| 救援 / 回退分支 | 论文中不存在 | 本实现已删除 |

逐节证据见 `AUDIT_3.2-3.6.md`。

---

## 7. 用于报告的输出产物

| 产物 | 生成脚本 | 用途 |
| --- | --- | --- |
| `<NAME>_init.npz` | `1_detect_rings.py` | 曲线、相位、板材、`d_init` |
| `<NAME>_polished.npz` | `3_infer_growth_field.py` | 抛光后的 `d_opt` |
| `<NAME>_color.npz` | `3_infer_growth_field.py` | 颜色图、渲染、晚材过渡 |
| `<NAME>_recon.png` | `3_infer_growth_field.py` | 纯模型渲染 |
| `<NAME>_colormap.png` | `3_infer_growth_field.py` | 逐环颜色图 |
| `*_gabor_phase.png`、`*_detected_rings.png` | `python -m tools report figs` | 方法示意图 |
| Table 1 指标 | `python -m tools eval` | 年轮检测 |
| Table 3 指标 | `python -m tools report table3` | 感知指标 |
| 体积报告 | `python -m tools volume` | 体积一致性 |

---

## 8. 引用

Nindel et al., 2023. arXiv:2302.01820v2.
