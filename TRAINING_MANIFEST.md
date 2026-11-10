# TRAINING MANIFEST（生长带提取器训练样本清单，协议要求公开并与测试块核对）

> **代码审查提示**：运行器已统一为 `run_pipeline.sh`（+ `run_test.sh`/`run_eval.sh`/`run_c.sh`）。
> 下方「2026-10-18 各批」是**历史修订记录**，其中提到的早期单块脚本 `run_h11.sh`/`run_block.sh`
> 已被并入 `run_pipeline.sh` 并删除，勿再去寻找这两个文件。

本方法**无学习权重**：生长带提取 = 确定性弯曲 Gabor 滤波器组（解析核，无训练）；  
逐块适配 = 单样本优化（初场 + 相位抛光），不跨样本共享参数。

## 超参 tuning 清单（视为"数据学习"，仅 train 块）

| 时间       | 内容                           | 使用样本（train）                                  |
| -------- | ---------------------------- | -------------------------------------------- |
| Phase 1a | mag 门限 p55→p20、行走 grace、相位平滑 | H18E、H17C、H03A（另有 2 个测试块面曾被误用调参，现相关数字已作废，见下） |
| Gate 1   | 初场 validated vs `_arl`       | 同上                                           |
| C-sweep  | magpct、TV、iters（直接 3D 场；cgrid/poly 低秩近似已弃用） | H18E、H03A                                    |
| harness  | 单照片反演/计时                     | H18 全块（train）                                |

## 测试块（38 个，`test_blocks.json`，自动生成自 `ImagePairs/test_data`）

B08/B10、BW02/BW06、CH04/CH06、CN01/CN03、H01/H06/H11/H14、IC04/IC06、  
K04/K08、KR01/KR07、MP04/MP07、MZ03/MZ08、N01/N07、NR04/NR10、P06/P10、  
RO03/RO09、S02/S08、SG03/SG06/SG15/SG16、TC04/TC05。

**上报任何数字前必须跑**：`python check_leakage.py --scan <产物目录>`，  
命中测试块 ID 即泄漏（exit 1），数字作废。

## 计时口径

- learning：0.0s（无训练；tuning 属一次性开发成本，不计入逐块）。
- adaptation：`run_pipeline.sh` 按面记录 `detect_time`/`phase_time` 到 `<OUT>/_pipeline_timing.txt`（learning=0 与 adaptation 分开列）。`select_block.py` 与 `<BLOCK>_timing.json` 随选面逻辑于 2026-11-07 删除。

## H11 / 斜切面（oblique cut）隔离协议（关键）

H11 是 38 个测试块之一。其目录除 6 个正交切面 `A_col.png..F_col.png`（拟合输入）外，  
还包含**仅用于评估**的资产，**绝不可进入拟合/训练**：

- `cut2_col.png` —— 斜切面照片（oblique cut，破坏性取样）
- `vol_ct.npz` —— CT 体素真值（体积重建评估目标）
- `A_ann.png..F_ann.png` —— 人工年轮标注（Table 1 灵敏度/准确率评估真值）

论文方法**完全自动、不使用任何标注 / CT / 斜切面做推断**（无学习权重，单样本优化），  
拟合阶段只读取 6 个切面照片。以下为已落地的**代码层硬隔离**（不靠人手）：

1. `split_obs_eval.py`：把每个块拆成 `obs/<BLOCK>/`（仅 `[A-F]_col.png`）与  
   `eval/<BLOCK>/`（cut\*/vol_ct/\*\_ann）。拟合只指向 `obs/`，永不直接指向 `eval/`。  
   远程先跑（默认把 eval 资产移出源目录）：  
   `python split_obs_eval.py --src MokumeDataset --dst obs_eval`  
   若想保留源数据集原样，加 `--copy-eval`（复制而非移动）。
2. `detect_init.py`：相位目标（符号）选择**写死为论文的 I_φ=+π/2**（`--paper-target` 已于
   2026-11-03 删除；此前 `default=True` 的开关是死开关，写死  
   追踪目标 `I_φ = -π/2`，即复 Gabor 共轭下论文负零交叉 `π/2` 的对应项），**不再使用**任何  
   `median(mag)` 经验搜索；`--ann` 仍仅用于事后报告检测指标（sens/prec），**不进 score**。  
   （2026-10-27：删除了 4 候选 `{-π/2,+π/2,π,0}` 的 `median(mag)` 经验搜索，across 全局符号钉死  
   `across[0]≥0` 也一并移除，改由论文式全局消解 `resolve_phase_sign` 兜底；详见文末 fidelity 对照，现已全部 ✅ 同构。）
3. **启动前守卫**（现已并入 `run_pipeline.sh`）：若拟合数据目录里出现  
   `cut*_col.png` / `vol_ct*.npz` / `*_ann.png` 立即 `exit 9` 拒绝，并提示先跑 split。  
   （早前的单块脚本 `run_h11.sh`/`run_block.sh` 已被本守卫并入 `run_pipeline.sh` 并删除，见文件头。）
4. 测试块拟合（`run_pipeline.sh --blocks-file test_blocks.txt`）不再向 `detect_init` 传 `--ann`（测试块拟合不接触任何真值；`--ann` 仅 `run_eval.sh` 事后打分用）。
5. 评测超参与论文对齐（2026-10-18）：`detect_init` 默认 `--p/--q=80`（论文 p=q=80）；  
   所有运行脚本 `--iters 500`（论文 500 epochs）；相位歧义消解改为论文式**全局消解**  
   `resolve_phase_sign`（全局符号由"youngest-at-bottom"固定，判据是相位场竖直梯度方向；  
   半环 180° 偏置整幅图取一个 `off∈{0,π}`）。**逐像素 π 翻转已于 2026-11-03 删除**：  
   它拿 φ0 去逐像素选相位，等于把参考相位改写成待拟合斜坡，(pith,T) 误差被静默吸收，  
   且等距处跳变会造出半环阶跃——与论文的几何规则不符。  
   （注：此处的"相位歧义消解"指论文 Sec 3.6/4.3 的 180° 翻转，本就与论文同构；  
   真正偏离论文的是 Sec 3.2/3.3 的**环边界检测目标选择**——见文末「相位符号/环检测  
   选择策略」fidelity 对照。）  
   另：`run_pipeline.sh` 已确保每面完整跑 `detect_init`+`board_place`+`phase_c` 三步（此前单块脚本缺步会直接失败），  
   数据目录改为 `data/<BLOCK>/`（cube-dir，与 `split_obs_eval` 产出一致）。
6. **3.2 弯曲 Gabor 严格复现（2026-10-18 第二批）**：`detect_init` 改为**完整 2D 各向异性  
   Gabor**（Eq.2–4，沿环向窄振荡、沿垂直向宽高斯）+ **逐像素累加所有 patch**（散射加回图像  
   坐标 → `I_f=(I_re,I_im)`），取代原先的"中心点响应+zoom"。**最终朝向场取自相位图本身**  
   字面梯度平均法（`orientation_from_gradient`，2026-11-03 已删除）此前误用响应实部。
7. **3.2 朝向场字面化 + 累加噪声修复（2026-10-18 第三批）**：
   - 朝向场 = 论文字面「平滑 Scharr → 矩形邻域平均梯度 → 旋转 90° → 归一化」（**弃用结构张量**）；  
     ±180° 符号歧义不全局摊平（同心径向场为 winding ±1 涡旋，数学上不可单值化），在行进处用局部连续性消解。
   - **共轭抵消修复**：无木心的切向几何下中心参照播种会使左右 patch 响应互为共轭相消；改为  
     `resolve_across_seeds` 光栅序邻域传播（行内 cumprod + 行间对齐），条纹合成图相干性 0.12→0.984。
   - **边界截断修复**：越界样本记入 `inside` 掩码（填 0=无信息），频率估计/DC 去除/散射只用可观测样本。
   - **环宽检测修复**：环计数器 `floor((unwrap−π/2)/2π)` 跳变（每环一次），修复包裹相位 signbit  
     双触发（13px/真值 18px）与 unwrap 后 signbit 只触发一次（回退 26px）两个真 bug。
   - **d_init 符号鲁棒**：Gabor 相关响应是图像相位共轭（实测一致性 0.96），主流程试 ±φ 按物理先验取小者。
   - 合成端到端验证：ring_w 18.00/18.00（0.0% 误差）、d_init 与真值相关 0.72、累加一致性 0.95–0.98。
8. **3.6 防 fold = 论文最终方法 + 变形/颜色两阶段（2026-10-18 第二/三批）**：`--tv` 默认 **0**（论文  
   最终方法**无正则**；平滑来自直接场的平滑初值，**非损失惩罚、非低秩参数化**）。  
   **d(q) 改为全分辨率 3D 失真场直接优化**（`phase_c.polish` 逐像素 Adam，lr=0.03、500 iters，  
   弃用 `cgrid`/`poly` 低秩近似——2026-10-18 第三批）。新增 **Stage 2 `reconstruct_color`**：固定 d，  
   按 (环号 k, 环内归一化坐标 q_r) 重建**逐环早/晚材颜色图 c_k(q_r)**（LUT 相邻控制点线性插值），每环提取早→晚材过渡 t\*，重建图落盘 `<NAME>_recon.png`，  
   严格实现"颜色与变形分离优化"。颜色由观测切面自身重建（论文忠实），不再依赖 `color_hints`。  
   运行器（`run_pipeline.sh` / `run_c.sh`）已去掉 `--hints`、显式加 `--tv 0`、去掉 `--poly`/`--cgrid`（颜色来自 Stage 2 重建，不再依赖 color_hints）。
9. **逐像素采样（2026-10-18 第三批）**：`run_*.sh` 的 detect 调用显式 `--stride 1`（论文按每像素采样弯曲区域），  
   并先 `conda activate mokume`（远程服务器预装环境，勿另建）。

> 注：`color_hints.py` 仍保留作可选覆盖，但默认流程已不再调用它——颜色来自 Stage 2 重建。

上传到远程后的标准流程（训练 / 验证 / 测试三条链路，3-GPU 并行）：

```bash
cd /home/gast/pjj/Automatic_inference
python split_obs_eval.py --src MokumeDataset --dst obs_eval --copy-eval  # 隔离 obs/eval
python gen_splits.py --src MokumeDataset    # -> train/val/test_blocks.txt + split_report.json

# —— 训练 TRAIN（调参）：仅 train 块，只读 obs 观测面，绝不碰测试块/斜切/CT/标注 ——
GPUS="0 1 2" bash run_pipeline.sh --blocks-file train_blocks.txt
# —— 验证 VAL：分层留出块，校验超参（独立输出目录）——
GPUS="0 1 2" bash run_pipeline.sh --blocks-file val_blocks.txt --out val_out
# —— 测试 TEST：38 个斜切面块；每块单照片反演一个模型，斜切面只评价 ——
GPUS="0 1 2" bash run_test.sh                # -> eval_out/ + eval_scores.txt + oblique_scores.txt
# 斜切面/CT/标注（obs_eval/eval/<BLOCK>）只在评估阶段读取，绝不与拟合混用
```

`run_pipeline.sh` 是**唯一**的运行器（早前的单块 `run_h11.sh`/`run_block.sh` 已并入并被删除，
避免双份维护）：以「3 个面一波」detect→board→phase，每面钉一张卡（`CUDA_VISIBLE_DEVICES`），
6 面块 ~2 波而非 6 次串行；训练结束自动跑 `check_leakage.py`（确认测试块 ID 没进调参产物）。

验证：已对全数据集 `--dry` 跑过 split，191 块 0 violation（所有文件都落入 obs 或 eval 规则），  
含斜切面的 38 块与 `test_blocks.json` 完全一致；对真实 `MokumeDataset/H11` 跑守卫会拒绝并列出  
`cut2_col.png / vol_ct.npz / A_ann.png..F_ann.png`。

## 论文输入尺度归一化（2026-10-18 第四批）

论文 Sec 4/5 实现细节：方法运行在**目标纹理分辨率 750×735**（NVIDIA RTX 2080）。Zenodo 原始
cube-face 照片为 ~1880×1880（部分样本如 H18 为 3752×3761 的更高分辨率版本）。

`detect_init.py` 新增 `--max-size`（默认 **750**）：读图后若长边超过该值，先 LANCZOS 下采样到
长边 750 再做检测。理由（论文细节）：
- Sec 3.2 弯曲区域 p=q=80、step=1px、**每像素**采样——这是论文设定，但计算量随 anchor 数
  (=像素数) 线性增长。3752² 图上 stride=1 即 1410 万 anchor × 161×161 区域 ≈ 3660 亿采样点，
  单面 detect 就要一天以上；而论文从未在此尺度上运行该方法。
- 环宽等几何量都以像素计；在原图尺度上跑等于把所有几何量放大 2–5 倍，偏离论文的像素尺度。

缩放因子写入 npz 的 `img_scale` 字段（需要映射回原图坐标时用）。`run_pipeline.sh`
无需传参，默认即论文尺度；传 `--max-size 0` 可关闭（仅调试用）。

`curved_gabor_accumulate` 另加 chunk 级进度打印（~20 行/面，含 elapsed/ETA）：CPU 上 750²
stride=1 单面 detect 约 30–90 分钟（远程 H18 3752² 即因无进度输出 + 高分辨率表现为"卡死"）；
GPU 化后单面约 3 分钟（见下节），进度打印保留以便远程观察 ETA。

## GPU 化（2026-10-18 第五批，用户要求：远程测试必须调用 GPU）

远程节点有 2×4090 + 1×3090；论文 Sec 4 在 RTX 2080 上运行。管线 GPU 使用：

| 阶段 | 设备 | 说明 |
|---|---|---|
| `detect_init` 弯曲 Gabor 累加 | **GPU（新增）** | patch 采样（grid_sample）、batched FFT 相关、scatter-add 三热点（实测占 79%/18%/1%）移到 GPU；频率估计（scipy find_peaks）与朝向场**有意保留 CPU**，保证数值行为逐位不变 |
| `phase_c` 相位抛光 | GPU（原有） | 直接全分辨率 3D 场 Adam 优化，默认 `--device cuda:0`，现增加设备打印 + 无 GPU 时报错退出（exit 8） |

实现要点（`detect_init.py`）：
- `--device auto|cuda|cpu`（默认 **auto** = 有 GPU 就用）。GPU 路径 `build_curved_patches_t` /
  `_batched_conv_t`（2026-11-03 由 `_batched_corr_t` 改为卷积，见相位定义修正） / `_sample_field_t`：双线性 grid_sample
  （align_corners=True，像素中心约定与 `map_coordinates` 一致）、同尺寸 FFT 相关、index_add_
  散射；越界样本 padding zeros（对应 CPU 的 constant/cval=0 + inside 掩码）。
- 数值等价性（本地 RTX 5060 验证，300² 合成图 5625 anchor）：相位相干性 0.9897 vs 0.9897；
  内圈（去 40px 边框）I_re mean diff 0.0044（相对 0.016%）；差异仅集中在最外圈——少数边界
  样本的 round/掩码舍入被小 cnt 放大，对相位图无实质影响。频率估计 0/5625 翻转。
- 性能：本地 5060 Laptop 750² 单面 detect **~3 分钟**（CPU 89 分钟，约 30×）；远程 4090 更快。
- GPU 路径自动把 chunk 提到 ≥1024（摊薄 160 步行进的 kernel launch 开销），并缓存各频率组
  内核的 rfft2。
- 三个 `run_*.sh` 新增 GPU 守卫：`torch.cuda.is_available()` 为假立即 exit 8，绝不静默回退 CPU。

## GPU 并行 + 训练/测试拆分（2026-10-19 第六批，用户要求：利用 2×4090+1×3090）

### GPU 路径等价性修复（真实纹理上初场退化的根因之一）

`detect_init._sample_field_t`（GPU 孪生采样）此前把坐标 clamp 到 `W-1`，边界列/行由
`grid_sample` 读 border 值；而 CPU 参考实现 `np.clip(…, w-1.001)` 始终把采样点约束在
`[0, n-1]` 内（右/下邻恒有效）。这一像素级的边界差异在**逐像素聚合**时足以翻转全局
across-seed / 相位符号解算，导致**真实纹理（非合成图）上 GPU 路径产出退化 d_init**
（|d|p50 ~ 图像尺寸；合成图因边界贡献小、`inner` 掩码几乎全真而未触发，前几批的 300²
等价性验证未能暴露）。

- 修复：`_sample_field_t` 与 CPU 逐像素对齐（clamp 到 `W-1.001 / H-1.001`）。
- 新增 `detect_init.main` **退化初场守卫**：`|d|p50 > 0.3·min(h,w)` 时打印
  `DEGENERATE d_init` 警告（而非静默写坏 npz），提示不要信任该 init。
- 新增 `--force`（强制重建 npz）与 npz 已存在时的幂等跳过。
- **待远程真实块首跑验证**（合成端到端已通过；按用户要求不在本地跑真实数据）。

### 3-GPU 并行运行层（不改任何算法参数：stride=1 / p=q=80 / iters=500 / tv=0 / 直接 3D 场）

- `run_pipeline.sh`（训练/拟合）：每波 `GPU_COUNT` 个面，detect→board→phase，每面
  `CUDA_VISIBLE_DEVICES=${GPU_ARR[slot]}` 钉一张物理卡；每块只用一张照片，启动前由
  `guard_obs_dir` 拦 eval-only 资产（`check_leakage.py` 是独立审计工具，需显式调用），选模已取消。
  支持 `GPUS="0 1 2"` 显式选卡（默认三张）。已有健康 `*_init.npz` 自动跳过；检测到退化 init 自动
  `--force` 重建。
- `run_eval.sh`（测试）：仅对 `test_blocks.json` 的 38 个块做 `detect_init --ann` 检测-vs-标注
  打分（论文 Table 1 协议），聚合 `eval_scores.txt`；**不跑 board_place/phase_c**，
  保证测试集不泄漏进调参。
- `gen_splits.py`：从 `MokumeDataset` 减 `test_blocks.json`（38 个斜切面块）→ `train_blocks.txt`（其余按材种分层 train/val）。
- `RUN.md`：完整运行指南（准备 / 训练 / 测试 / 排错）。

### 远程 GPU 选卡（与 3-GPU 并行层一致）

- 拓扑：**2×RTX 4090 + 1×RTX 3090**；750px 单面 detect/phase 仅占 **~1–2GB**，空闲卡绰绰有余。
- **空闲显存守卫是非致命的**（run_pipeline.sh / run_test.sh / run_eval.sh 一致）：默认尊重
  `GPUS`，自动丢弃明显繁忙的卡、在空闲卡上重跑该波；可直接 `GPUS="0 1"` 只跑空闲两张起步，
  不必先清理他人进程。
- 若登录 shell 默认 `CUDA_VISIBLE_DEVICES=2`，脚本每个子命令显式重设该变量，`GPUS` 仍真正生效。

## 数据划分与评价协议（2026-10-19 第七批，论文 Sec 4 标准）

**测试集 = 有斜切面照片的木块；其余按材种分层划训练/验证。** 已由 `gen_splits.py` 落到代码
（本数据集实测：190 个有效块，跳过 1 个非块目录 "New folder"）：

| 集合 | 规则 | 规模 | 用途 |
|---|---|---|---|
| **TEST** | 块目录含 `cut*_col.png`（斜切面照片） | **38**（== `test_blocks.json`） | 只汇报，不调参 |
| **TRAIN** | 其余块按**材种**（块号字母前缀，17 个材种）分层抽样 | **116** | 超参/数据学习 |
| **VAL** | 同上分层留出（默认 20%，每材种 train/val 均非空） | **36** | 校验超参 |

`gen_splits.py` 断言 train/test、val/test、train/val 交集为空（泄漏即报错），并打印每材种
train/val 配比；`test_blocks.txt` 与 `test_blocks.json` 不一致会 WARNING（以斜切面为准）。

**评价与数据使用规则（代码层强制执行）**：
1. **每块只用一张观测面照片反演；斜切面照片只参与评价**——`split_obs_eval.py` 把 `cut*`/`vol_ct`/
   `*_ann` 移到 `eval/`，拟合只指向 `obs/`；`run_*.sh` 启动守卫见 eval-only 资产即 `exit 9`。
2. **数据学习与逐木块适配分开计时**——learning=0.0s（确定性，无训练权重）；adaptation 直接由
   `run_pipeline.sh` 的 `_pipeline_timing.txt` 按面记录 detect/phase 时间（选面汇总已取消）。
3. **生长带提取器按木块划分"训练"**（确定性 Gabor，此处"训练"= 超参选定）；训练样本清单
   （`train_blocks.txt`）与测试块核对：`check_leakage.py` 命中测试块 ID 即失败。
4. **颜色取自观测面、所有方法共用，不从目标斜切面读颜色**——Stage 2 `reconstruct_color`
   由观测切面自身重建逐环早/晚材颜色图；`color_hints` 仅作可选外部覆盖，默认不用。
5. **Nindel [5] 单照片反演（2026-11-07 起严格执行）**：每个木块只用【一张】观测面照片
   （默认 A 面）反演出【一个】3D 模型，即最终交付结果。**不存在选模步骤**——
   六面分别初始化 + 按观测面误差（`folddfrac<0.01` 下最小 `final_rmse`）挑最优是
   为适配 Mokume 数据集引入的工程折中，已连同 `select_block.py` 删除；两者都
   不是论文方法，且 `final_rmse→0` 是构造性的、对场质量无信息量。斜切面 /
   CT / 标注仍为 EVAL-ONLY，绝不进入拟合。

**斜切面位置查询的数据限制（诚实记录）**：`cut*_col.png` 与 `vol_ct.npz`（原始 CT 体，如 H11
126×130×131 int16）均**不含斜切面相对六面的朝向**。无此朝向无法把重建 3D 环位置投影到斜切面
2D 像素，故 `eval_oblique.py` 现仅报告可用真值、把位置对齐误差标 **PENDING**（不编造），并预留
`set_oblique_plane()` / `score_positional()` 接缝：补入每块斜切面朝向后即可完成位置查询。

## 相位符号 / 环检测选择策略：与 Nindel 2023 的 fidelity 对照（2026-10-27）

> 背景：本轮逐字核对了 Nindel et al. 2023 arXiv v2 关于「相位符号 / 环检测选择」的原文，
> 确认复现的**"无标注驱动"忠实于论文**，但**"消歧机制"并不与论文同构**。本节作为严格
> 复现的偏差基线（与上方第 5 点的「歧义消解」互补：那段是 3.6/4.3 的同构部分，本节补全
> 3.2/3.3 的检测目标选择部分）。

### A. 论文原文逐字（Sec 3.2 / 3.3 / 3.6 / 4.3，已二次核对）

- **Sec 3.2 Curved Gabor filters**（定位树轮边界 + 声明符号歧义）：
  > "From the phase information, we can estimate the location of tree ring boundaries at where I_φ(x,y)=π/2, the location of the signal's negative zero crossing."
  > "The phase image contains a sign ambiguity that we resolve later (Sections 3.6, 4.3)."
- **Sec 3.3 Ring detection**（播种准则）：
  > "To detect a growth ring, we seed the algorithm at any point p=(x,y) where I_φ(x,y)≈π/2, and walk along the local orientation field into both positive and negative directions."
- **Sec 3.6 Polishing the initial deformation field**（歧义如何消解）：
  > "The phase ambiguity on the reference image can be resolved by assuming a fixed orientation, and flipping the phase values by 180° beyond the projected tree center, given it is visible in the image."
- **Sec 4.3 Dendrochronology**（无树心时的固定朝向先验）：
  > "The phase sign ambiguity is resolved by assuming an image orientation with the youngest rings at the bottom of the image."

### B. 论文的真实策略拆解

论文的检测/选择链**从不让标注参与**（标注只在 Table 1 评测当真值）。它由两条**领域知识
驱动的写死规则**组成：

1. **负零交叉写死（检测目标）**：环边界一律取 `I_φ = π/2`（信号的负零交叉），这是一个
   固定常量目标，不是"哪种响应强就选哪种"。
2. **树心几何翻转（180° 符号歧义消解）**：剩余的符号翻转用**几何 / 朝向先验**随位置消解 ——
   树心可见时"越过投影树心翻转 180°"，dendro 场景（无树心）时"最年轻年轮在底部"。这是
   **空间上随位置变化**的翻转，不是全局钉死的单一符号。

### C. 物理解释：为什么"负零交叉 = 晚材锐沿"

弯曲 Gabor 是一个**正交（解析信号）带通匹配滤波器**，调谐到年轮空间频率。其复数响应的
相位 `I_φ` 编码了局部条纹相对滤波器参考的**亚像素位置**；实部 `I_re` 是奇对称响应，在条纹
中心附近过零。

年轮的物理结构是一个**不对称边缘**：一个生长周期 = 早材（亮、宽、渐变）→ 晚材（暗、窄、锐利）。
晚材是一条窄而深的暗线，其过渡 **晚材→早材是锐利的下降沿**，而早材→晚材是平缓的上升沿。
对去直流后的带通响应：

- **负零交叉**（`I_φ = +π/2`，实部由正到负）落在**锐利的下降沿 = 晚材暗线**；
- 另一族零交叉（`I_φ = −π/2`，实部由负到正）落在**平缓的上升沿 = 早材渐变沿**。

因此**固定取负零交叉 = 在所有年轮上一致地选中"锐利晚材线"**，给出统一的环边界定义。这是
木材信号的**固定物理属性**（与数据无关），所以论文把它**写死**，而非数据驱动地搜索。

### D. 复现 `detect_init.py` 实际做法（1108–1253 行，2026-10-27 起论文同构）

- **默认即论文同构**：追踪目标**写死**为论文的 I_φ=+π/2（`--paper-target` 已于 2026-11-03
  删除），写死追踪目标  
  `I_φ = -π/2`（复 Gabor 共轭下对应论文负零交叉 `π/2`），**整段 4 候选 `{-π/2,+π/2,π,0}` 的  
  `median(mag)` 经验搜索已删除**（原 1243–1251 行 else 分支移除，见 1244 行注释）；
- 选择**无标注**（`score_ann_table1`(论文 Table 1 口径) 仍仅 post-hoc 报 sens/prec，不进 score）；
- across（年轮法向）的全局符号**不再钉死**：删除了 `across[0] ≥ 0` 的全局符号钉死  
  （1225–1238 行注释），剩余 180° 符号歧义交由论文式全局消解 `resolve_phase_sign`  
  （越过投影树心逐像素 π-flip；pith 缺失回退 youngest-at-bottom）消解，与论文 3.6/4.3 一致；
- 候选集不再含 `π`、`0` 极值候选（论文本就不用来找边界）。

（旧实现曾把"深色晚材线落在相位极值 ≈π"当注释，与论文"边界在零交叉 π/2"表面相反；  
2026-10-27 已按论文同构修正为写死 -π/2。）

### E. 同构 / 偏离对照表

| 维度 | 论文 Nindel 2023 | 复现 detect_init.py | 是否同构 |
| --- | --- | --- | --- |
| 标注参与选择 | 否（仅 Table 1 评测） | 否（score_ann_table1 仅 post-hoc） | ✅ 忠实 |
| 环边界取哪族 | 写死：负零交叉 `π/2`（领域知识） | 写死 `I_φ=-π/2`（共轭下对应论文 `π/2`） | ✅ 同构（2026-10-27） |
| 候选集 | 只零交叉族（`π/2` 系） | 单一写死目标，无候选搜索 | ✅ 同构 |
| 180° 符号翻转 | 固定取向 + 越过树心投影翻 180° | `resolve_phase_sign`：youngest-at-bottom 定符号，半环 `off∈{0,π}` 整幅图取一个 | ✅ 同构（2026-11-03 删除逐像素 π 翻转；它用 φ0 选相位=自证，且会造半环阶跃） |
| 选择判据 | "负零交叉 = 晚材锐沿"的物理解释 | 同一律写死目标（无经验强度准则） | ✅ 同构 |

> **可调和点**：复现的 Gabor 响应相位是图像相位的**共轭**（`I_φ = −φ_img + const`，工作记忆
> 已确认，实测一致性 0.96），且检测用等值线追踪。在"相位整体取负 / 偏移一个象限"的滤波器
> 约定下，**零交叉与极值只是一族相位变量的 ±π/2 平移**——两者定位到的物理边沿可以是同一批
> 晚材线。故**最终画出来的环可能重合，分歧在"怎么选出来"的机制上，不在"画了什么"**。

### F. 一个反差：教育版 demo 反而更贴论文

本地 `claude-papers/.../code/curved_gabor_ring_detection_demo.py`（标注为"教育版复现"）反而
**更忠实**：
- `TRACE_TARGET = -np.pi/2`（58 行），注释直接写"论文 Sec 3.2：年轮边界 = I_phi = π/2，即
  负零交叉；对早材亮/晚材暗的木材，负零交叉对应锐利的晚材过渡沿"；
- **没有 4 路 median(mag) 搜索**。
即**同一工程内部两个实现不一致**：教育版守论文，工程版 `detect_init.py` 改成了经验强度搜索。

### G. 结论与诚实注记

- "无标注驱动" = 符合论文（论文检测/选择从不碰标注，复现也守住；`check_leakage` / `exit 9`
  硬隔离进一步保证）。
- "消歧策略"（**旧实现**）曾 ≠ 同构：论文 = 负零交叉写死 + 树心几何翻转；旧复现 = 4 候选 median(mag)  
  数据驱动搜索（还含论文不用的极值），在真实 Mokume 上把 H11D 敏感度从 0.39 拉到 0.81（经验更优  
  但偏离论文）。**2026-10-27 已修正**：4 候选经验搜索删除、默认走 `--paper-target` 论文同构路径、  
  `across[0]≥0` 全局钉死移除，复现现已与论文在 3.2/3.3 检测目标选择与 3.6/4.3 符号翻转**全部同构**（见下方「已实施」）。
- **若要做严格同构复现**：应以教育版 demo 的 `TRACE_TARGET = -π/2`（论文负零交叉）替换
  `detect_init` 的 4 路 median-mag 搜索，并把 180° 翻转改成"越过投影树心逐像素翻转"（论文
  3.6）；pith 缺失面回退 youngest-at-bottom（论文 4.3）—— 与本 manifest 第 57–59 行的
  `resolve_phase_sign` 描述一致（那段描述的正是 3.6/4.3 的歧义消解；逐像素 π 翻转已于
  3.2/3.3 检测目标选择的对照）。
- **已实施（2026-10-27）**：`detect_init.py` 的 `--paper-target` 现**默认开启**（`default=True`），  
  写死追踪目标 `I_φ = -π/2`（复 Gabor 共轭下对应论文负零交叉 `π/2`）；**整段 4 候选  
  `{-π/2,+π/2,π,0}` 的 `median(mag)` 经验搜索已删除**；across 全局符号钉死 `across[0]≥0` 一并  
  移除，改由论文式全局消解 `resolve_phase_sign` 兜底。`main.py` 透传该开关（现已是默认行为，  
  无需显式传参）。故复现现已**与论文在 3.2/3.3 检测目标选择与 3.6/4.3 符号翻转两条链上全部同构**；  
  此前 H11D 经验搜索带来的 0.39→0.81 敏感度提升属经验偏离，现已让位给论文同构路径。

## 2026-11-03 (5)：相位定义归位（与论文式(1)-(4) 完全一致）

- **`P' = P * K` 是卷积**：旧实现把核翻转 180° 做互相关，`K_re=cos` 不受影响但 `K_im=sin`
  是奇函数 → 取负 → 响应共轭（`I_φ=-φ0`）。改卷积后 `I_φ=+φ0`，单测
  `_diag/test_phase_definition.py` 覆盖（核对称性 / 响应相位 / `I_φ=+π/2` 为负向过零）。
- **删除 `PHASE_OFFSET=-π/2`**：相位不再有任何偏移，`I_φ=+π/2` 字面就是论文的"负零交叉"。
- **实测（H18D）**：人工标注线压在**晚材带中心**（φ=π，中位偏差 0.29 rad / 73% 环）；
  论文的 +π/2 位于早材中部（距标注约 T/4 = 6.5px）。下游 ann-F1：π 0.321 vs +π/2 0.317
  （打平），而 −π/2 仅 0.143 —— 极性选择是实质性的。需要与旧标注对齐时用 `--ring-target pi`。
- **删除**：`orientation_from_gradient` / `ORIENT_BOX`、`_radial_profiles_cpu`、
  `_batched_corr`（numpy）、`--paper-target`（死开关）。
- **修复**：`walk_rings` 曾被截断（无 `return`），已按备份恢复并做函数级比对。
