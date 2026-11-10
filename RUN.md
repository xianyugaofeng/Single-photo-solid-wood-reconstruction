# Nindel 2023 复现 — 远程运行指南（3×GPU，简化版）

> 服务器 **2×RTX 4090 + 1×RTX 3090**。算法细节（stride=1、p=q=80、iters=500、tv=0、直接全分辨率 3D 场、两阶段形变/颜色分离）**保持不变**；加速只来自 GPU 化热点 + 跨 3 卡并行 + 已算结果缓存跳过。

## 0. 常用命令速查

```bash
cd /home/gast/pjj/Automatic_inference && conda activate mokume

# 一次性准备（每个数据集做一次）
python split_obs_eval.py --src MokumeDataset --dst obs_eval --copy-eval
python gen_splits.py --src MokumeDataset

# 训练/验证（只读观测面，不碰测试集；3 GPU 并行）
GPUS="0 1 2" bash run_pipeline.sh --blocks-file train_blocks.txt
GPUS="0 1 2" bash run_pipeline.sh --blocks-file val_blocks.txt --out val_out

# 测试集协议（38 斜切块）两步：单照片反演 → Table 1 检测打分
GPUS="0 1 2" bash run_test.sh    # 每块默认 A 面；FACE=C 可改选照片
bash run_eval.sh                 # 仅检测-vs-标注打分（Table 1）

# 抛光 + 渲染（从已有/新 init npz 出发；npz 已存在且健康则【跳过检测+板位】）
GPUS="0 1 2" bash run_polish_render.sh H11A H11B H11C   # 若干面
GPUS="0 1 2" bash run_polish_render.sh H18              # 整块六面

# 合成自检
bash run_c.sh                    # 或 python phase_c.py --synth

```

> ⚠️ **重跑任何阶段前先删旧 init**（见 §5）：`rm -f init_fields/*_init.npz`（eval 打分用 `eval_init/*_init.npz`）。

## 1. 一次性准备（协议划分）

- `split_obs_eval.py`：拆出 `obs/`（仅 6 观测面）与 `eval/`（标注 + 斜切/CT；标注用于 Table 1 打分，斜切/CT 数据保留但当前流程不再消费）。**必须先于** `gen_splits`。
- `gen_splits.py`：TEST = 有斜切面照片的块；其余按材种（块号字母前缀）分层划 train/val。产出 `test_blocks.txt(38) train_blocks.txt(116) val_blocks.txt(36) split_report.json`。
- 协议自检：train/test、val/test 必须为空（否则 WARNING）。

**协议要点（论文 Sec 4，代码层强制）**

- 每块只用**一张观测面照片反演一个 3D 模型**（默认 A 面，`FACE` / `--face` / `--faces` 可改）；**标注（ann）只参与 Table 1 打分**，绝不进拟合。
- 颜色取自观测面，所有方法共用；不从目标斜切面读颜色（Stage 2 由观测面自身重建）。
- 数据学习（调参）与逐块适配分开计时：learning=0s（确定性方法），adaptation 按面计时。
- 方法（Nindel [5]）：单张照片 → 曲变 Gabor 检测 → Sec 3.4 板位 → Sec 3.6 相位抛光 + 颜色图两阶段分离 → **单一 3D 模型**。**无选面步骤**（2026-11-07 删除 `select_block.py`，同时删除 `refine_by_phase` 的 (pith,T) 无界重拟合）；斜切面查询流程亦已移除。

## 2. 训练 / 验证（run_pipeline.sh）

每个块由 `main.py` 编排三阶段（零改动算法源码，按 1→2→3 调用）：

1. **detect**（`detect_init.py` 弯曲 Gabor 检测 + 初场，Sec 3.2–3.5）— GPU
2. **board_place**（`board_place_paper.py` 板位/树心，Sec 3.4/3.5）— CPU，快
3. **phase**（`phase_c.py` 相位抛光 + 颜色重建，Sec 3.6）— GPU

每面一个 `main.py` 进程钉一张卡，以 3 面为一波交错；6 面块 ≈2 波。单阶段可单独跑：`python main.py --samples H11A --phase 1 2 3`。

**产物**：`init_fields/*_init.npz`、`c_out/*_polished.npz`、`c_out/*_color.npz`、`c_out/<BLOCK>_timing.json`。

|                                        |   |                                                                    |
| -------------------------------------- | - | ------------------------------------------------------------------ |
| **缓存**：已存在且健康的 `*_init.npz` 自动跳过；退化初场（ | d | p50 接近图像尺寸）自动 `--force` 重建。要强制全量重算：`rm -f init_fields/*_init.npz`。 |

## 3. 测试 / 评估（run_test.sh → eval_out/）

`run_test.sh` 对每个测试块执行 Nindel 协议（两步）：

1. **单照片反演**：`run_pipeline.sh --blocks-file test_blocks.txt --out eval_out --no-check`（每块默认 A 面 → 一个模型；标注/斜切面不参与拟合）。
2. **Table 1 检测-vs-标注打分**：`run_eval.sh`（`detect_init.py --ann-dir`，3px 工作分辨率匹配 → 灵敏度/精度）→ `eval_scores.txt`。

**Table 1 评测流程（论文 §4.3 / Table 1 口径，3px）**

- 数据：`run_eval.sh` 从 `obs_eval/obs/<BLOCK>/<F>_col.png` 读照片、从 `obs_eval/eval/<BLOCK>/<F>_ann.png` 读标注（**嵌套目录 `{blk}/{f}_ann.png`，已由 `--ann-dir` 修正**）；缺标注的面自动跳过。
- 打分：`detect_init.py` 用 `--ann` 跑与拟合**完全一致**的检测（带通选通朝向 + 去 ACF + 追踪环中位间距定 T），再用 `score_ann_table1` 在 3px 内匹配：sen = 命中 GT 环数 / GT 环数，pre = 命中检出分量 / 检出分量数，结果写入各面 `*_init.npz` 的 `ann_sens`/`ann_prec`。
- 聚合：`run_eval.sh` 末尾汇总所有面 → `eval_scores.txt`（每面等权 mean sens / mean prec）。
- 细粒度复核：`eval_table1.py`（独立脚本，从 `*_init.npz` 的 `J_phi` 重检）额外给 sen@1pt/sen@8pts/sen@all、pre@comp/pre@pix 与每环距离，用于诊断（如"图乱"= pre@comp 偏低）。

> 注：`run_eval.sh` 内嵌聚合与 `eval_table1.py` 都严格按论文"每环一个代表点 + 3px 容差"；`eval_table1.py` 另给更严的 8pts/all 与像素级口径。3px 在**检测工作分辨率**（长边 750）下与论文同量纲。

方法输出写 `eval_out/`（**不是**训练 `c_out/`），保持训练目录泄漏门控干净；测试输出本含测试块 ID，故传 `--no-check`（属汇报非调参）。

## 4. 斜切渲染 / 查询流程（已删除，2026-11-01）

`eval_oblique.py` / `render_oblique.py` / `orient_from_photo.py` / `check_render_consistency.py` 已移除；测试集协议不再含"斜切面查询/渲染"。仅保留 `measure_table3.py`（DISTS/VGG-SWD2/VGG-style 指标工具 + Table 3 全列表数据，被 `phase_c.py`/`main.py`/`run_pipeline.sh` 复用，作通用指标而非斜切渲染）。2026-11-09 起一次运行即可同时算出三个感知指标与完整 Table 3 行（`--csv` 导出行数据、`--vgg-weights` 离线权重），详见 CHANGELOG (o)。

## 5. 排错与守卫（精简）

**显存守卫（三运行器一致）**

- `torch.cuda.is_available()` 为 False → 硬 exit 8（必须挂 GPU，否则静默退化到 CPU ~90min/面）。
- 空闲显存守卫非致命：`MIN_FREE_GB=6`，只 drop 明显忙的卡；全忙则 best-effort 沿用 `GPUS` 并告警，不再 exit 8。每 wave 前重检；某波 OOM 失败重试同一窗口（最多 5 次）。共享节点不再误 FATAL。

**常见错误 / 处理**

- `FATAL: cuda not available` → `nvidia-smi` 确认 GPU。
- `argument --device: invalid choice: 'cuda:0'` → 旧运行器给 detect_init 传 `cuda:0`（其只接受 auto/cuda/cpu）；2026-10-19 已修为 `--device cuda`。
- 作业失败（rc≠0 / npz 没写出）→ 运行器不再立即退出，先重选卡重试同一 wave（最多 5 次，仍失败 exit 6），并指向 `_pipeline_timing.txt` 每面 rc。
- `PROTOCOL VIOLATION` → 拟合目录混入了 `cut*`/`vol_ct*`/`*_ann`，跑 `split_obs_eval.py` 挪到 `eval/`。
- `DEGENERATE d_init` → 初场退化（跨种子/相位符号解算失败）；确认输入是观测面且 `--max-size` 长边已压到 750。

**⚠️ 重跑前必须删旧 init（历史教训汇总）**

detect 把健康的 `ring_width` 写进 init npz，board_place 再读它；缓存会跳过"看似健康"的旧 npz。以下任一修复后重跑都**必须先删**再重算，否则旧坏值被静默复用：

- 750px 上二值相位退化（旧 sanity gate 漏判 127px 为健康）→ 需重新 detect。
- 旧 `board_place` 把坏 T(1–3px) 写回 `ring_width` 键覆盖 detect 健康值 → 必须重新 detect。
- eval 旧 `eval_init/*_init.npz` 会虚增 faces 计数 → 重跑 eval 前删。

```bash
rm -f init_fields/*_init.npz      # 训练/反演重跑
rm -f eval_init/*_init.npz        # 检测打分重跑
```

## 6. 历史关键修复摘要

| 日期    | 问题                                                                                                                                                                                                                                                                                      | 修复（文件）                                                                                                                                                                                                                                                                                                                                                        | 重跑前动作                   |
| ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------- |
| 10-19 | 750px 上二值相位（SIGMA_ACROSS 太窄）+ 字面梯度场在细环抵消 + ST 符号相消 → 初场退化 127px                                                                                                                                                                                                                         | 结构张量+高通 + 全局符号解算 + 自适应 σ + 局部频率场（detect_init）                                                                                                                                                                                                                                                                                                                 | 删 init 重 detect         |
| 10-19 | 靶相位用 `len(rings)` 选错（实测标注在 +π 而非 ±π/2）                                                                                                                                                                                                                                                  | 候选扩为 {−π/2,+π/2,+π,0}、改 `median\|I\|` 无标注准则（main）                                                                                                                                                                                                                                                                                                             | 重传 detect_init          |
| 10-20 | 打分用原始 trace 掩码（含 ~55% 伪片段）→ precision 虚低                                                                                                                                                                                                                                                | 用 merge/filter 后干净环重建掩码重打分                                                                                                                                                                                                                                                                                                                                    | 删 eval_init 重跑          |
| 10-20 | board_place 环梯崩溃（碎片间距 1–2px → T 崩到 2px）                                                                                                                                                                                                                                                 | detect 的 `ring_width` 锚定 ladder 容差 + 尺度搜索初值 + T≥5px 守卫（board_place_paper）                                                                                                                                                                                                                                                                                     | 删 init 重 detect         |
| 11-01 | 频率估计被 45° 锯痕劫持（结构张量朝向 55° vs 真值 5°，ACF 取到锯痕周期 ~33px，T 系统性偏小 1.6×）                                                                                                                                                                                                                       | 朝向场先 `bandpass_ring` 选通年轮频段(22–120px)；删 `estimate_frequency_field`(ACF)，Gabor 改单全局频率 `freq0`(径向谱峰)；恢复论文 3.4：T 来自追踪环中位间距（删 `s0=T_det` 覆盖）（detect_init）                                                                                                                                                                                                         | 删 init 重 detect         |
| 11-01 | 跑完检测+板位+QC 全 OK 却崩 `KeyError: 'n_ann'`，npz 未落盘                                                                                                                                                                                                                                          | `score_ann_table1` 补 `n_ann` 键 + 占位 dict + 打印 `get` 兜底 + `n_det` 改 `len(rings)`（detect_init）                                                                                                                                                                                                                                                                  | 重传 detect_init          |
| 11-01 | A/B 最小补丁（两级置信门 + 多级淡环恢复）H01D/A/E 复验                                                                                                                                                                                                                                                     | **A 两级门验证通过**（sen 三面不变，pre +0.011/+0.081/H01D 持平）已默认启用；**B 多级恢复三种实现全部失败**（碎片级去重/交付级 rescue/间隙拼接：H01D sen 均原地 0.273，拼接版 pre 0.818→0.643 崩溃）。实测漏检根因：环以碎片检出（dall=0、d8≤2px），缺口恰在 GT 弧中点且集中在图像边界+低置信竖带(x≈280-300)，0.88 宽层级也只救回 2-3 环 → 默认出厂单层级+两级门，多级关（`RING_COS_LEVELS=(0.96,)`，实验常量可显式开）；附带修 `detect_rings` 返回 name 而非入参 method                                  | 已部署 /tmp/patch 验证，待用户同步 |
| 11-01 | 缺口修复两方案对比：S1 Hermite 端点桥接 / S2 径向剖面兜底(per-ray) / σ=2.0 弱区增强                                                                                                                                                                                                                             | **S2+close1 胜出**（sen +0.045/0/+0.066 三面不降，senall 全 1.000，H01A pre +0.022 反升）；S1 实测零桥接（端点对距离 p5=93px——真实缺口是渐灭端非断开端）；σ=2.0 证伪（H01A −0.142/H01E −0.134）。实现落 detect_init：`bridge_ring_gaps`/`rings_from_radial_profile`（跟踪法归环，解缠 k 基准漂移已证伪）。调试教训：掩码构建必须 np.round（截断曾致 n_comp 38→144 全套失真）、ray 折线需弧长密化（虚线化 n_comp 202）                                             | 未接线 main，待全 12 面确认      |
| 11-02 | 接线：deliver_rings_rescue 成为唯一事实来源（main/render_figs/eval_table1 三方对齐），闭运算在掩码级 + 从闭后掩码重提取曲线（skeleton+贪心有序化），curve_xy/渲染/评分逐位一致                                                                                                                                                             | **验证通过**：三面 consistency diff=0px（n_comp 相等）；H01A sen 0.571=、pre 0.444→0.483；H01D sen 0.273→0.318、pre 0.816→0.787；H01E sen 0.867=、pre 0.760→0.633（ray 并集成本，RING_RESCUE_FRAC 为调优旋钮）。修复 n_raw UnboundLocalError（rescue 分支未赋值）。CLI：--ring-rescue(默认1) --ring-close(默认1) --weak-gabor(默认0)                                                                         | 已验证，待用户同步部署             |
| 11-02 | H01D 低置信竖带诊断 + 弱区 Gabor 二遍累积 v1（sig_y×2 + max-blend，--weak-gabor 1）A/B 实测                                                                                                                                                                                                               | **诊断**：x∈[265,315] 条带 |I| 中位 2.8 vs 全图 5.1（减半），带内局部环周期 52-76px 正常 → 幅度赤字而非周期错；但 GT 环几乎不穿该带（0/27 环像素占比≥30%），漏检实际散布左上区域，旧"竖带漏检"归因需修正。**v1 证伪**：带内幅度 2.8→5.2(+86%) 但 sen 0.273→0.227、pre 0.816→0.780、相位质量 0.401→0.294，且 phase-refine 树心分叉（基线(378,106) vs weak(464,369)）——max-blend 升级了 98% 像素（545k/556k）等于全局换核，宽 sig_y 把相邻环相位卷糊。改进方向：幅度归一化接受判据/相干度择优/仅弱区缩放核宽     | 已验证，待用户同步部署             |
| 11-02 | **v2 弱区 Gabor**（--weak-gabor 2：局部相干度择优 coh=|G(I)|/G(|I|) σ=4 + √2 幅度归一化）固定 A/B 协议验证（预注册：3面 sen1 不降 且 H01D sen/pre 有升 且 质量降≤0.02 且 树心偏移<20px；样本 H01A/D/E × {base, v2}，cuda，pjj_work/wg2）                                                                                                 | **v2 证伪，KEEP v1-off**。升级像素占比降至 28-30%（v1=98%，判据机制生效），但：H01D sen1 0.273→0.227、pre 0.816→0.786；H01A pre 0.516→0.469；H01E pre 0.704→0.600、质量 0.326→0.305；**树心偏移 60/301/852px**（phase-refine 假设单一环模型，混核场破坏相干圆拟合）。结论：**弱区幅度赤字不能在场级用双核混拼修复**——board/相位精化阶段需要场内核响应同质；正确出路是主累积阶段就让弱区核正确（局部频率/局部 sigma 的单次累积，或论文 3.2 的per-patch 频率）。v1/v2 代码保留（默认关），--weak-gabor 0 为出厂 | 已按预注册规则自动判定             |
| 11-02 | **v3 论文 3.2 per-patch 局部频率**（--local-freq：estimate_local_period_field 沿带通后图像局部环法向 ACF 取峰 -> 逐锚点 f，σ_x=0.25/f 连续自适应，**单次累积单核族**；含 3 个修复：剖面形状(n_pts,2L+1)、上采样坐标/stride、有效对加权 ACF+阈值随 lag 缩放+迭代近邻填充、倍周期消歧(窗口≤1.6×T_ref)、分组量化 2 位小数+多频率模式 chunk≤512 防 OOM）固定 A/B（base=--local-freq 0 vs v3） | **判定 KEEP global freq0**：H01E 显著改善（sen1 0.800→0.933、pre 0.704→0.750、senall 1.000）但 H01D sen/pre 双降（0.273→0.227/0.816→0.681）、H01A sen 降（0.571→0.429）、三面树心偏移 44-592px、质量 −0.01~−0.03。局部周期场经消歧义后贴近全局峰（H01D 58.4 vs 55.7）但仍有 p05/p95 散布 → 逐面差异可能由树心-周期耦合主导。--local-freq 默认 0（出厂），1 留作实验                                                                           | 已验证，待用户同步               |
| 11-02 | **平行年轮 polish 失败根因修复**：① board_place.refine_by_phase 粗搜网格被 max(0,·)/min(w-1,·) 夹在图内，平行面真树心在图外数百~上千 px 够不着（H01B 停 y=-16.5、H01C 图外 24px、H11A 图外 24px）→ 解除夹紧；② phase_c 把 pith_x<0 当"无树心"哨兵，H01B/E/F、H11E 的合法图外负坐标树心被丢弃、抛光退化到 linear-coord → 改为仅缺键/(-1,-1)/非有限判无；③ detect_init 清理：删 bridge_ring_gaps/_hermite_bridge/weak-gabor v1v2 及常量（两轮证伪+死代码），顺带修 _endpoint_tangent 二次定义遮蔽（merge_fragments 防假连线的端点切向 11-02 起被拿反） | **验证**：H01C 树心 766→11178px 图外、coh ×2.33；H11A →1983px、coh ×2.11；H01B →图外467px ×1.68（CPU 重跑 refine，npz 只读）。单测 27/27。待 GPU 重跑受影响面 polish | 已验证 refine 级，polish 级待复跑 |
| 11-02 | **论文 3.2 逐 patch 数峰频率上线（唯一频率来源）**：新增 `estimate_patch_freq_field`（弯曲 patch 法向剖面数峰 -> 中位峰间距 -> 局部周期场，切向 5 条平行剖面平均抑噪）；**删除**全局单频 freq0(方位平均谱峰) 与 `estimate_local_period_field`(ACF 倍周期歧义) 及 `--patch-freq/--local-freq` 开关，`curved_gabor_accumulate` 强制要求 freqs_field | **A/B（H11A）**：phaseQ 0.342→0.335（无改善）、sens 0.444=、prec 0.262→0.289、pith (−319,112)→(1996,677) 更合理；**相位细胞化真因诊断**：相位奇点密度 0.000、局部有序度 0.93（低纹理区同样 0.93）-> 相位场拓扑干净，"细胞"是弱信号区缓变相位的等值线形态，非频率错；残余误差属检测(3.3)与弱信号，非频率来源 | 单测 27/27；待 GPU 重跑受影响面 |

> 完整根因叙述见 `AUDIT_3.2-3.6.md`（逐节对照论文）与 `CHANGELOG.md`（运行相关的"修了什么 + 为什么 + 重跑步骤"）；本表仅列运行相关的"修了什么 + 重跑前必须做什么"。

## 7. 文件清单 & 时长预期（精简）

**上传到远程的代码**（remote/ 只含论文复现相关）


`detect_init.py` `board_place_paper.py` `phase_c.py` `render_figs.py`（方法核心：检测 / 板位 / 抛光 / 渲染；`select_block.py` 选面工具 2026-11-07 删除）· `split_obs_eval.py` `check_leakage.py` `gen_splits.py` `color_hints.py`(可选)（协议隔离）· `eval_table1.py` `phase_diag.py`(诊断)（评价：Table 1 打分 + 诊断）· `measure_table3.py`（通用指标 DISTS/VGG-SWD2/VGG-style + Table 3 全列，被 phase_c/main 复用）· `run_pipeline.sh` `run_test.sh` `run_eval.sh` `run_c.sh` `run_polish_render.sh`（运行器）· `test_blocks.json` `RUN.md` `TRAINING_MANIFEST.md` `AUDIT_3.2-3.6.md`（配置/文档）。

> 已删除：`eval_oblique.py` `render_oblique.py` `orient_from_photo.py` `check_render_consistency.py`（斜切渲染/查询流程，2026-11-01）。旧 `eval_vs_ann`（ann 二值化 + 降采样 256 匹配）此前已删除，代码与文档均不再引用。

**时长（论文尺度，长边 750px）**

- 单面 detect（GPU）≈1–3min；phase 抛光（GPU,500 iters）≈0.5–1min。
- 6 面块在 3 GPU ≈ 5–10min/块。单卡（`GPUS="0"`）约 ×3。
- 瓶颈：弯曲 Gabor 逐像素累积（论文字面 stride=1×p=q=80），已用 GPU + 批量 FFT/chunk 优化。

## 8. 抛光与渲染流程（render_figs + phase_c）

> 这两条与「训练/测试协议」解耦：你拿到一份 `*_init.npz`（无论来自 `run_pipeline.sh`
> 还是手工 detect）后，可独立地**抛光**它、**渲染**示意/结果图，且**不触碰检测与板位**。
> `run_polish_render.sh` 把所有步骤串成一个带缓存-skip 的驱动器。

### 8.1 render_figs.py — 两张方法示意图

读一份 init npz，重算检测（与 `deliver_rings_rescue` **完全一致**，保证"图 == 检测器输出 == 评分掩码"），出两张图：

| 图 | 文件 | 内容 |
| --- | --- | --- |
| Gabor 相位响应 | `<tag>_gabor_phase.png` | 论文风格：PAPER_LUT 上色（灰蓝→紫→酒红→鲑红）+ 顶部 **−π/0/π 色条** + 黑色**虚线环边界**。可选 `--plain-phase` 改纯 HSV（相位→hue，幅度→value）。 |
| 年轮检测叠加 | `<tag>_detected_rings.png` | 检测到的年轮曲线（彩色）叠加在彩色照片上；无 `--col` 或路径无效时**退化为灰度底图**（J 鲁棒分位数归一化）。 |

- 关键参数：`--npz`（必填）、`--col`（彩色照片底图，可选）、`--outdir`、`--tag`、`--ring-method {auto,iso,walk}`（默认 `auto`=iso，与交付链一致）。
- **`--ring-target RAD`（2026-11-03 新增）**：试运行/对齐标注时改追踪层级。默认 `+π/2`（论文的
  负零交叉）；实测本数据集的人工标注压在**晚材带中心**（`φ=π`），要与旧标注对齐可传 `--ring-target 3.14159`。
- **相位定义（2026-11-03 修正）**：`J_phi` = 论文式(1)-(4) 的原始相位（`P'=P*K` **卷积**、`K_re=cos` 偶 / `K_im=sin` 奇），**没有任何偏移**；环边界即 `I_φ=+π/2`（亮度负向过零）。旧 npz 没有 `phase_def` 标记 → `render_figs`/`eval_table1` 会打印 WARN（其环边界层级差 π/2，须重跑 detect）。
- 与检测口径一致性：`render_figs` 直接调 `detect_init.deliver_rings_rescue()`（base 等值线 + per-ray 救援 + 掩码闭运算 + 从闭后掩码重提取曲线），**不另起一套检测**。

```bash
python render_figs.py --npz init_fields/H11A_init.npz \
    --col obs_eval/obs/H11/A_col.png --outdir figs --tag H11A
# -> figs/H11A_gabor_phase.png  figs/H11A_detected_rings.png
```

### 8.2 phase_c.py — npz 抛光 + 颜色重建 + recon.png（+ 可选 polish.png）

读 init npz（`J_phi` 参考相位 **强制必须**、`d_init` 初场、`pith`、`ring_w`），分两阶段（论文 Sec 3.6，**严格分离形变与颜色**）后渲染：

1. **Stage 1 抛光（polish）**：以相位损失 `E = mean wrap(I_phi − J_phi)²` 直接优化逐像素径向位移场 `d`（Adam lr=0.03、iters=500、**无正则项**——论文明确 TV/单调/高斯平滑均无帮助，已删除 `tv` 旋钮）。
   - 产物 `c_out/<NAME>_polished.npz`：`d_opt`, `ring_w`, `init_rmse`, `final_rmse`, `foldfrac`, `roughfrac`, `basin_jump`, `param="direct-field"`；前三个质量指标仅作诊断，论文未规定阈值，选面已取消。
2. **Stage 2 颜色重建（reconstruct_color）**：**`d` 固定**（函数入口 `d.detach()`），按五步走：
   `(1) r=(s+d)/T` → `(2) k=floor(r), q_r=r−k` → `(3) 查第 k 环的 1D LUT c_k(q_r)（相邻控制点线性插值）` → `(4) MSE+颜色图平滑 → 只反传/只更新 c` → `(5) 相位循环损失在 Stage 1 的 polish()`，本阶段刻意不含（论文两阶段分离）。
   - 产物 `c_out/<NAME>_color.npz`：`c_lut`（`(n_rings, n_t)` 每环一条 `c_k`）, `transitions`, `color_render`（纯颜色图重建的灰度生成图）, `latewood`（晚材壳体积结构）, `d`, `pith`, `ring_w`, `name`。
   - 产物 **`c_out/<NAME>_recon.png`**：重建图本体（8-bit 灰度，`HxW`）。**无条件产出**——走 PIL 而非 matplotlib，因此 `--no-fig` 批量模式下也有图；与 `_polish.png`（四联调试图，需 `--figs`）互不依赖。
3. **渲染 `_polish.png`**：若 matplotlib 可用，存 `c_out/<NAME>_polish.png`（4 面板：原始照片 / 由 `d_opt` 生成的 render / 晚材壳 / `d_opt` 色图）。此步**可选**——若 matplotlib 不可用或 `imshow/savefig` 崩溃（历史坑：某环境会 EXIT=127 无 traceback），自动跳过且**不掀掉整个样本**。可选用 `--ann` 对抛光后的晚材壳按 Table 1 口径自评分。
   - **`--no-fig`（批量必用）**：不只是"跳过出图"，而是让 `_mpl_usable()` 在子进程探测之前就短路返回——批量跑几十个面时省掉每个进程一次 matplotlib 子进程启动。`main.py` **默认**向 phase_c 传 `--no-fig`；需要 `_polish.png` 时给 `main.py` 加 `--figs`。
   - 保留那个子进程探测的理由：`import matplotlib` 成功、`imshow/savefig` 时**硬崩溃**（EXIT=127 无 traceback）无法被 `try/except` 捕获，会连累整个多样本串行流程；探测放在子进程里跑，崩溃只死子进程。探测结果 `_MPL_OK` 进程内缓存，故每进程只付一次。

```bash
# 单面（要 polish.png）：不传 --no-fig 即可
python phase_c.py --samples H11A --init init_fields --data obs_eval/obs \
    --out c_out --iters 500 --quiet
# -> c_out/H11A_polished.npz  c_out/H11A_color.npz  c_out/H11A_recon.png  c_out/H11A_polish.png

# 批量（不要四联图、也不探测）：加 --no-fig —— 重建图 _recon.png 仍然产出
python phase_c.py --samples H11A H11B H11C --init init_fields --out c_out --quiet --no-fig
# -> 两份 npz + 每面一张 _recon.png
```

> `J_phi` 缺失会 `RuntimeError`；阶段间显存严格释放（多样本串行时第二个样本才不 OOM）。
> `--base_mode` 现只有三条有效路径：`radial`（默认，用板位拟合的 o(r)）/ `zero`（从 d=0 起步）/ `polyfit`（重拟合 2D 低阶多项式）。旧 `inpaint` 分支与 `--base_sigma`、`--hints` 已删除（2026-11-03）。

### 8.3 run_polish_render.sh — bash 级「有 npz 就跳过检测+板位」

驱动器把 8.1/8.2 与缓存-skip 串起来，是"拿到 init npz 后只想抛光+出图"的省时入口：

- **skip 判定（bash 层）**：对每个面先查 `<INIT>/<NAME>_init.npz` 是否"完整健康"——
  `d_init` 有限且 `|d|p50 < 0.3·min(H,W)`（退化初场判据，与 `main.py` 一致）**且** `pith_model==1` 或 `pith_x` 已写（板位已落盘）。
  - **npz 就绪** → 只跑 `main.py --phase 3`（抛光）+ `render_figs`（跳过 detect 与 board）。
  - **npz 缺失/不完整** 或 `--no-skip` → 跑 `main.py --phase all`（detect → board → polish）+ `render_figs`。
- **用法**
  ```bash
  GPUS="0 1 2" bash run_polish_render.sh H11A H11B H11C   # 若干面（H18 -> 六面）
  bash run_polish_render.sh H11A --no-skip                # 强制重算
  bash run_polish_render.sh H11A --out c_out --figdir figs
  ```
- **产物**：`c_out/<NAME>_polished.npz / _color.npz / _recon.png / _polish.png`、`figs/<NAME>_gabor_phase.png / _detected_rings.png`。
  （驱动器两次 `main.py` 调用都带 `--figs`，所以 `_polish.png` 照旧产出；如果只要 npz、不要四联图，去掉 `--figs` 就会连 matplotlib 子进程探测一起省掉。）
- 与 `main.py` 的双重保险：`main.py` 的 `phase_detect`/`phase_board` 也已各自内置同样的缓存-skip（`--no-skip` 强制重算），所以即便直接 `main.py --phase all` 也不会在 npz 健康时重做检测/板位。

> ⚠️ 重跑前删旧 init 的告诫（见 §5）对"强制重算"同样适用：改了 detect/board 逻辑后，必须 `rm -f init_fields/*_init.npz` 再 `--no-skip`，否则旧坏值被静默复用。
