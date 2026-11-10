# 复现保真度审计 — Nindel 2023 方法 Sec 3.2–3.6

> 对照论文原文（Nindel et al. 2023, arXiv v2 `arxiv.org/html/2302.01820v2`；本地副本见 `claude-papers/papers/nindel-2023-automatic-inference-solid-wood-texture/`，含 paper 提取文本与参考代码 `code/curved_gabor_ring_detection_demo.py`）逐条核查 `D:\data\texture\remote` 下的复现代码。
> 结论：**方法骨架与论文一致**。2026-10-18 第二/三批修订已完成：
>
> - 3.2 朝向场：论文**字面**形式是「平滑 Scharr → 矩形邻域平均梯度 → 旋转 90° → 归一化」，但复现代码**实际用结构张量**（`detect_init.st_orientation`）实现——因为细密环上梯度每半环翻转 ±180°，字面平均法在 750px 真实图上错误率约 50%；结构张量对梯度平方求和，λ_min 特征向量即符号稳定的切向。字面法 `orientation_from_gradient` 已保留为**死代码**（未被流水线调用）。±180° 符号歧义由 `resolve_sign` 全局统一，同心径向场的 winding 在行进处用局部连续性消解；
> - 3.2 弯曲 Gabor = 完整 2D 复 Gabor + **逐像素（stride=1）累加所有 patch**，含边界截断掩码与全局一致 across 种子（防共轭抵消）；
> - 3.6 = 论文最终方法（无正则 tv=0）+ 变形/颜色两阶段严格分离 + 逐环早/晚材颜色重建 + **2D 全分辨率场直接优化**（当前 `phase_c.polish` 仅在观测平面 (H,W) 优化逐像素径向位移 `u=d/ring_w`；第三轴 depth 分量由 `volume_validate` 以"沿切平面法向纯挤出" `rho=s+d` 或派生 κ（≈1/s_rings，Sec 3.4 派生，非自由）线性外推填充——**此为相对论文的欠实现**，忠实还原须拟合论文式 3D 失真场并让第三轴参与优化，见 A-2 / 2026-11-09 修正；单照片下第三轴失真仅 local-neighbourhood 可定，Sec 2.1 固有限制，须披露、不可消除）。**Sec 4.2 异质 α 现已用精确 Elek [ESZ17] Eqn.4 真实复现**（μt 用论文常数，α/μt 接入参与介质渲染器；详见 2026-11-09 下午修订）。  
>   合成数据端到端验证：ring_w 误差 0.0%、d_init 与真值相关 0.72、累加相位一致性 0.95–0.98。
> - **2026-10-19 第五批增补**：GPU 路径与 CPU 参考实现**逐像素对齐**——`_sample_field_t` 坐标  
>   裁剪由 clamp 到 `W-1` 改为 clamp 到 `W-1.001 / H-1.001`，与 CPU 孪生 `np.clip(…, w-1.001)`  
>   完全一致（此前边界列/行读 border 值，聚合相位偏移到足以翻转全局 across-seed / 相位符号解算，  
>   是**真实纹理上 GPU 初场退化（|d|p50 ~ 图像尺寸）的主因之一**）。`detect_init.main` 新增  
>   **退化初场守卫**（|d|p50 > 0.3·min(h,w) 或 NaN 即 `raise` 拒绝写出损坏的 npz，而非静默写坏文件；`--force` 不覆盖此守卫）  
>   与 `--force`、以及 npz 已存在时的幂等跳过。运行层改为 **3-GPU 并行**（`run_pipeline.sh`  
>   每面钉一张卡、`GPUS` 环境变量选卡）并把**训练/拟合**与**测试/评估**拆成两条互不污染的链路  
>   （`run_eval.sh` 仅在 38 个测试块上做检测-vs-标注打分）。**算法参数全部不变**。



## 一、逐节结论

| 论文节              | 内容                                  | 实现位置                                                                          | 结论                                                                                                                         |
| ---------------- | ----------------------------------- | ----------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| **3.2** 弯曲 Gabor | 朝向场（论文字面：Scharr→平滑→矩形邻域平均→旋转90） | `detect_init.st_orientation`（结构张量）                                      | △ **实现与论文字面偏离**：代码实际用结构张量而非梯度平均（后者在细密环上每半环翻转 ±180°，平均相消，750px 真实图错误率 ~50%；结构张量平方梯度得符号稳定切向，错误率大幅降低）。字面法 `orientation_from_gradient` 仍存在但**未被调用**（死代码）。符号由 `resolve_sign` 全局统一，同心径向场 winding 在行进处局部连续消解        |
| 3.2              | 弯曲区域 2p+1 轮廓×2q+1 采样，p=q=80         | `build_curved_patches_t`                                                        | ✓ 默认 **p=q=80**；越界样本记入 `inside` 掩码（填 0=无信息），频率估计/DC 去除/散射只用可观测样本                                                           |
| 3.2              | across 种子全局一致（防共轭抵消）                | `resolve_sign` + `build_curved_patches_t`                       | ✓ **光栅序邻域传播**（行内 cumprod + 行间对齐）：环法向是光滑无涡旋障碍的场，任一几何（同心/平行环）都得一致选择；中心参照仅作非网格锚点回退                                            |
| 3.2              | 局部环频率 = patch 内峰数                   | `estimate_patch_freq_field`（GPU-only，数峰在 CPU）                                             | ✓（可观测样本内取峰；有效占比 <50% 的 patch 丢弃）                                                                                           |
| 3.2              | 复 Gabor 卷积 K_re/K_im（Eq.2–4）        | `curved_gabor_kernel` + `curved_gabor_accumulate`                             | ✓ **完整 2D 各向异性 Gabor**（沿 across 振荡、沿 along 宽高斯包络），批量 FFT 相关                                                                |
| 3.2              | 累加 → I_f=(Ire,Iim) → 极坐标 I_mag/I_φ  | `curved_gabor_accumulate`                                                     | ✓ **逐像素累加所有 patch**（stride=1）→ I_f（散射加回图像坐标，只散可观测样本）                                                                       |
| 3.2              | 环边界 = I_φ=π/2（负零交叉）                 | `walk_rings`、`ring_width_from_phase`                                         | ✓ **环计数器** `floor((unwrap−π/2)/2π)` 跳变（每环一次）；修复了包裹相位 signbit 双触发（实测 13px/真值 18px）与 unwrap 相位 signbit 只触发一次（回退 26px）两个真 bug |
| 3.2              | 最终朝向场 = 同法处理相位图                     | `st_orientation(phi)`                                                         | ✓ **取相位图本身**（`st_orientation` 作用于相位图，非 `orientation_from_gradient`）                                                                                  |
| 3.2              | 副产物：曲率/节子检测（可选 side-effect）         | —                                                                             | ✗ **未实现**（论文称"also possible"，属可选能力，P2）                                                                                     |
| **3.3** 环追踪      | I_φ≈π/2 播种，沿朝向场双向行走，可跨小异常           | `walk_rings`                                                                 | ✓ 播种/行走算法 ✓；**2026-10-27 起论文同构**：`--paper-target` 默认开、写死 `I_φ=-π/2`（共轭下对应论文 π/2），4 候选 median(mag) 经验搜索已删除；`across[0]≥0` 全局钉死移除，符号翻转由 `resolve_phase_sign` 全局兜底 |
| **3.4** 板位估计     | 树心投影=间距最大两环之间，两侧单调递减                | `board_place.find_tree_center`                                                | ✓（单调性+均匀性打分，属实现者选择）                                                                                                        |
| 3.4              | 环尺度 = 中位环距                          | `ring_scale` / `ring_scale_from_ladder`                                       | ✓                                                                                                                          |
| 3.4              | x 平移 + 径向缩放：初值邻域暴力搜索                | `brute_force_scale`                                                           | ✓                                                                                                                          |
| 3.4              | x 平移符号歧义（已知）                        | 文档已声明                                                                         | ✓                                                                                                                          |
| **3.5** 初值变形场    | d = 观测环−理想环 → 径向 m_r·r̂             | `board_place.fit_offset_profile`+`build_field`；detect_init 现委托 board_place_paper（无本地 `build_init_field`） | ✓；d_init 符号鲁棒（Gabor 相关响应是相位共轭，主流程试 ±φ 取物理小者）                                                                               |
| 3.5              | 不用 m_t（平面歧义）                        | radial-only                                                                   | ✓                                                                                                                          |
| **3.6** 相位抛光     | 初值相位误差 < π/2                        | basin 检查（直接场 + 平滑初值）                                                          | ✓                                                                                                                          |
| 3.6              | 相位损失 E=(J_φ−I_φ)²                   | `phase_c.polish`                                                              | ✓                                                                                                                          |
| 3.6              | 渲染相位 = frac(径向坐标)×2π（**不重跑滤波器组**）   | `model_phi = 2π frac((s+d)/ring_w)`                                           | ✓✓ **比字面更贴近 final method**（论文核心 insight）                                                                                   |
| 3.6              | 相位差循环计算（±π 边界）                      | `(diff+π)%2π−π`                                                               | ✓                                                                                                                          |
| 3.6              | 相位歧义消解：固定朝向 + 越过树心投影翻 180°          | `resolve_phase_sign`                                                          | ✓ **全局消解**（2026-11-03 改）：全局符号由"youngest-at-bottom"固定（判据=相位场竖直梯度方向，吸收 Gabor 共轭关系）；半环 180° 偏置**整幅图取一个** `off∈{0,π}`。旧版的"按 pith 投影**逐像素**对齐 φ0(s)"已删除——它用 φ0 选相位等于把参考相位改写成待拟合斜坡（(pith,T) 误差被静默吸收），且等距处任意跳变会造出半环阶跃，与论文的**几何**规则不符 |
| 3.6              | 变形场与颜色图分两阶段优化                       | `phase_c.polish`(Stage1 优化 d) + `reconstruct_color`(Stage2 优化 c)              | ✓ **严格两阶段**                                                                                                                |
| 3.6              | 颜色图 c(q_r)：逐环早/晚材过渡                 | `reconstruct_color`                                                           | ✓ **完整颜色重建**：`r=(s+d)/T` → `k=floor(r), q_r=r−k` → 查第 k 环 1D LUT `c_k(q_r)`（相邻控制点**线性插值**，非硬分箱）→ MSE+颜色图平滑只更新 c；每环提取早→晚材过渡 t*，重建图无条件落盘 `<NAME>_recon.png`                                                                    |
| 3.6              | Adam, lr=0.03, 500 epochs           | `phase_c` (Adam, lr=0.03)                                                     | ✓ `--iters 500`                                                                                                            |
| 3.6              | 可微渲染/反向自动微分                         | torch 反向模式                                                                    | ✓（框架用 PyTorch 而非论文的 TensorFlow，等价）                                                                                         |
| 3.6              | 防 fold：论文试过单调约束/Gaussian 平滑但**已弃用** | `phase_c`                                                                     | ✓ **tv 默认 0**（论文最终方法无正则）；平滑来自直接场的平滑初值，非损失惩罚                                                                                |

## 二、与论文字面不符的偏差清单（按严重度）

**P0 — 必须修的流水线 bug（已修复 2026-10-18 第一/二/三批）**

- `detect_init` / `board_place_paper` 两步已纳入统一运行器 `run_pipeline.sh` 的 `main.py`（早前的 `run_block.sh` 已并入删除）→ 已就绪。
- **共轭抵消**（第三批）：无木心的切向几何（近平行环）下，中心参照播种使 across 在图中线两侧反向，左右 patch 的复 Gabor 响应互为共轭相消。修复：`resolve_sign` 光栅序传播。条纹合成图相干性 0.12→**0.984**。
- **边界截断**（第三批）：越界样本被 `mode="nearest"` 钳成边缘值并散射到边界像素、虚增覆盖计数。修复：`inside` 掩码 + 0 填充 + 只散可观测样本。
- **环宽双 bug**（第三批）：包裹相位 signbit 在 ±π 绕回处也触发（13px/真值 18px）；改 unwrap 后 signbit 又只触发一次（回退 26px，把 d_init 污染成 0.44x 斜坡）。修复：环计数器。合成图 ring_w 18.00/18.00（0.0% 误差）。
- **d_init 符号**（第三批）：累加相位是图像相位的共轭（I_φ=−φ_img+const，一致性 0.96 实测），直接喂 `build_init_field` 会得反射场 −(s_obs+s)（|d|~图像尺寸）。修复：主流程试 ±φ，按物理先验（失真为小扰动）取 |d| 中位小者。
- **GPU 初场退化**（第五批，2026-10-19）：GPU 孪生 `_sample_field_t` 坐标 clamp 到 `W-1`（边界列/行由 grid_sample 读 border 值），与 CPU 的 `np.clip(…, w-1.001)`（始终落在 [0,n-1] 内、右/下邻恒有效）不一致；单像素边界差在聚合时足以翻转全局 across-seed / 相位符号解算，导致**真实纹理（非合成图）上 GPU 路径产出退化 d_init**（B01 750² |d|p50≈155px；H11 260² 同类）。合成图因边界贡献占比小、`inner` 掩码几乎全真而未触发，故前几批的 300² 等价性验证未能暴露。修复：`_sample_field_t` 与 CPU 逐像素对齐（`W-1.001/H-1.001`）；并加退化守卫让此类退化**显式报警**而非静默落盘。**此项待远程真实块首跑验证**（合成端到端已通过，本地禁冒烟，按用户要求未在本地跑真实数据）。

**P1 — 影响与论文公平比较的偏差（全部已修复 2026-10-18）**

1. ~~patch 尺寸 p=q=30 vs 论文 p=q=80~~ → 默认 `--p 80 --q 80`，脚本显式传递。
2. ~~迭代次数 150 vs 500~~ → `--iters 500`。
3. ~~相位歧义消解简化~~ → `resolve_phase_sign` 全局消解（2026-11-03 起；逐像素 π 翻转已删除）。
4. ~~检测 stride=4 子采样~~ → **stride=1 逐像素**（脚本显式 `--stride 1`）。
5. ~~结构张量代替梯度平均+旋90~~ → **论文字面朝向场**（第三批）。
6. ~~低秩 cgrid/poly 近似 d(q)~~ → **2D 全分辨率场直接优化**（第三批，phase_c `polish` 逐像素 Adam；论文 3D 失真场 d(q) 的 axial depth 分量由 `volume_validate` 用 κ 外推，κ 符号单张照片不可定）。

**P2 — 工程折中 / 可选能力（可不改，但应记录）**  
7\. 节子/曲率异常检测未实现（论文称可选 side-effect）。  
8\. `ring_width_from_phase`（detect_init 的 `build_init_field` 已删，初值装配委托 board_place_paper） 沿主轴行/列剖面测量，环向与主轴夹角 θ 时按 across 分量缩放（一阶正确）；强同心（可见木心）时行剖面非单调，d_init 在木心附近退化——该情形由 board_place 的 pith 投影 + phase_c 径向模型承接。  
9\. Gabor 相关响应 = 图像相位共轭（全局符号任意，由 across 种子首锚点决定）——下游 `resolve_phase_sign` 与 d_init 双符号选择均已吸收，非偏差。

## 三、推荐修正（按优先级）

1. ~~修 `run_block.sh`（补 detect/board 两步）~~ → **已完成并并入 `run_pipeline.sh`**（原脚本已删除）。
2. ~~`--p/--q`=80、`--iters`=500~~ → **已完成**。
3. ~~论文式空间相位消解~~ → **已完成**。
4. ~~3.2 完整 2D Gabor + 逐像素累加 + 相位图最终朝向场~~ → **已完成**。
5. ~~3.6 无正则 + 两阶段 + 逐环早/晚材颜色重建~~ → **已完成**。
6. ~~朝向场字面化 / 去低秩 / stride=1~~ → **已完成**（第三批）。
7. ~~累加噪声（共轭抵消/边界/环宽/d_init 符号）~~ → **已完成**（第三批；合成端到端：ring_w 0.0% 误差、d_init 相关 0.72、相干性 0.95–0.98）。
8. 节子/曲率异常检测（P2-7）仍属可选能力，未实现，不影响主流程。
9. 真实数据（Mokume/ImagePairs）上的检测—抛光端到端指标待远程 GPU 运行后补录。运行层已就绪：  
   `split_obs_eval.py` → `gen_splits.py`（test=斜切面块；其余按材种分层 train/val）→  
   `run_pipeline.sh --blocks-file train_blocks.txt`（训练/验证，只读 obs 观测面）→  
   `run_test.sh`（测试：每块单张照片反演一个 3D 模型 + Table 1 检测打分）。
   **2026-11-07 修订**：本审计写作时的「六面反演 + 观测误差选模 + 斜切面查询」协议
   已取消——论文是从单张照片反演单一模型，没有选模步骤；`select_block.py`、
   `eval_oblique.py` 与 `refine_by_phase` 均已删除。斜切面查询因数据集缺少斜切面
   朝向元数据本就无法完成，该限制随查询流程一并移除。
   `run_pipeline.sh` 是唯一运行器（早前 `run_h11.sh`/`run_block.sh` 已并入删除）。首跑请盯
   `DEGENERATE d_init` 守卫输出。

---

*审计基于：Nindel et al. 2023 论文原文（arXiv v2）+ 本地 `claude-papers/papers/nindel-2023-automatic-inference-solid-wood-texture/`（paper 提取文本与参考代码）+ detect_init.py / board_place_paper.py / phase_c.py / volume_validate.py / npz_schema.py（新建，集中 npz 契约）/ color_hints.py / select_block.py / split_obs_eval.py / gen_splits.py / run_pipeline.sh / run_test.sh / run_eval.sh / eval_oblique.py。代码无训练权重（确定性方法），这一核心前提已正确复现。数据划分/评价协议（测试=斜切面块、材种分层 train/val、颜色取观测面、Nindel [5] 六面初始化+观测误差选模+斜切面查询）见 TRAINING_MANIFEST.md 第七批与 RUN.md。*

## 修订：2026-11-03 相位定义归位（P' 用卷积、去掉 PHASE_OFFSET）

| 项 | 旧实现 | 现实现（= 论文） |
| --- | --- | --- |
| 式(1) `P' = P * K` | 实现成**互相关**（`np.flip(K)` 后 FFT 相乘）。K_re=cos 偶对称不受影响，但 K_im=sin 是奇函数 → 取负 → **响应共轭**：`I_φ = -φ0` | 改回**卷积**（核不翻转）→ `I_φ = atan2(I_im, I_re) = +φ0` |
| 相位层级 | 额外乘 `PHASE_OFFSET = -π/2`，把"暗线中心(φ=π)"平移成 π/2，再令 `target=+π/2` —— 于是检测到的其实是**晚材带中心** | **无任何偏移**。`I_φ=+π/2` 字面等于论文的"负零交叉"= 环边界 |
| 理论依据 | 经验标定（ann F1 H18D 0.53→0.73） | 论文 Sec 3.2 原话 + 式(2)(3) 的偶/奇对称性 |

单测 `_diag/test_phase_definition.py` 锁定三件事：K_re 双轴偶对称、K_im 跨环轴奇对称且直流为零；
对 `I(u)=cos(2πfu+φ0)` 有 `I_φ=+φ0`（误差 <0.05 rad）；`I_φ=+π/2` 处亮度为正→负的过零。

同时删除的三项死实现：`orientation_from_gradient`（字面梯度平均法）、`_radial_profiles_cpu`
（逐 patch 频率的 CPU 参考路径，现 GPU-only）、`_batched_corr`（numpy 版相关，GPU 用
`_batched_conv_t`）；以及 `--paper-target` 开关（`default=True` 的死开关，其 False 分支早已不可达）。

---

## 修订：2026-11-09 四文件系统审查（detect_init / board_place_paper / phase_c / volume_validate）

本修订在 2026-11-03 相位归位基础上，逐文件核对四源码相对论文 Sec 3.2–3.6 的实现，并修正上文若干已过期断言（见行间：3D→2D 场、build_init_field 委托、trace_rings→walk_rings、resolve_across_seeds→resolve_sign、estimate_frequency→estimate_patch_freq_field、build_curved_patches→_t）。下面按用户要求分两类列清单。

### A. 偏离论文的设计（与论文字面 / 核心模型不符，多为有意的工程替换）

1. **朝向场：结构张量替代论文字面"梯度平均 + 旋 90°"（Sec 3.2，`detect_init.st_orientation`）**
   论文字面形式是「平滑 Scharr → 矩形邻域平均梯度 → 旋转 90° → 归一化」。复现代码实际对梯度张量平方求和、取 λ_min 特征向量作切向。理由：细密环上梯度每半环翻转 ±180°，字面平均法在 750px 真实图上错误率约 50%；结构张量符号稳定。字面法 `orientation_from_gradient` 已删除。这是**对论文方法的实质性替换**，但经实测验证、文档化、有充分理由，不属于 bug。

2. **3D 失真场 d(q) 的真实 3D 拟合 vs 复现当前的 2D 挤出（Sec 3.5/3.6 + `phase_c` / `volume_validate`）**
   论文把失真场定义为 3D 坐标 q 上的 d(q)（Eq.5），Sec 3.5 明确丢弃切向 m_t（平面投影歧义），保留径向 m_r(q)——但 **m_r 仍是 q 的 3D 函数**：Sec 3.6 把观测面 (x,y) 与轴向 z 纳入一个 3D 拟合框架，至少在局部 3D 邻域内联合估计失真场（论文 Sec 2.1 自陈：单照片下 3D 拟合只能在其 local neighborhood 近似）。即论文**在第三轴上也做失真优化**（深度方向失真可随 z 变化）。
   **复现当前状态（欠实现，非保留偏差，须升级）**：`phase_c.polish` 只在观测平面 (H,W) 优化逐像素径向位移 `u=d/ring_w`（`H,W=J_phi.shape`），**第三轴失真根本不进入优化**；第三轴由 `volume_validate.SolidWoodVolume` 以**纯挤出 `rho=s+d`** 或**派生 κ 线性外推**填充（已删 `geometry="fit"` 自由 κ；κ 现由 Sec 3.4 派生 ≈1/s_rings）。这是相对论文的**欠实现**，2026-11-09 修正：**不得**把它当作"刻意保留的偏差"，而须改为**拟合论文式 3D 失真场、让第三轴参与优化**。
   **🔒 保真度铁律（用户 2026-11-09 修正）**：忠实还原时**必须**拟合论文式 3D 失真场（丢弃 m_t、第三轴参与优化），**不得**用 "2D 场挤出 / 线性外推填充" 替代第三轴优化。唯一**不可消除、须披露**的偏差是：单照片只能约束 z=0 切片，第三轴失真即便在 3D 拟合下也仅在 local 3D 邻域可定（Sec 2.1 固有限制）——这不能靠派生 κ（或任何手段）消除，但**它绝不等于"不做第三轴优化"**；后者是欠实现、必须补上。

3. ~~**Sec 4.2 异质反照率 α 仅语义保留（`volume_validate`）**~~ → **已于 2026-11-09 下午改为真实复现，移出偏离清单**
   ~~`paper_constants.sec42_albedo` 只在报告里保留定义，`sec42_albedo_reproduced=False`（第 651 行）。论文的异质、波长依赖单次散射反照率未实际重建——颜色重建用的是逐环早/晚材 1D LUT，不含材种/方位依赖的 α。属"未复现项"，列入 `not_reproduced`。~~
   **现状（已复现）**：实现 Elek et al. [ESZ17] Eqn.4 表面→体积 α 映射（精确式，已逐字核验原文）：`surface_to_volume_albedo(R)` 为 Eqn.4 之逆 C→α（向量化二分根求解，单调），前向 `elek_forward_alpha_to_C(α)=Cs+(1−Cs)Σa_k α^{b_k}`（Cs=0.04526，5 项系数，η=1.5/g=0.4 为 Elek 打印树脂标定，Nindel 套用于木材属已披露建模近似）。逐环早/晚材 μt 用论文常数 `MU_EARLY=6.5`、`MU_LATE=16.0 mm⁻¹`（[SKSG18] 杉木）；`sec42_albedo()` 从恢复表面色（luma 代理）早/晚材均值导出 α，`veneer_backlit(...,albedo=albedo_map)` 将 α(λ)、μt 接入参与介质渲染器并回报 τ_a/τ_s；`paper_constants.sec42_albedo_reproduced` 由 `False`→`True`，冗余设计已删、仅留 `sec42`。**残留限制**：当前 color npz 仅存 luma，α 是**波长折叠的灰**估计；逐波长 α(λ) 需把 RGB 颜色图写入 npz 契约（列为工程缺口，非方法偏离）。

4. **可选 side-effect（节子 / 曲率异常检测）未实现（Sec 3.2 副产物）**
   论文称 "also possible"，复现未做（P2）。不影响主流程，但意味着无法用本管线产出论文提到的节子 / 曲率副产物。

5. **频率场与 Gabor 累积共享弯曲行走采样（Sec 3.2，`detect_init.estimate_patch_freq_field`）**
   论文把"局部环频率 = patch 内峰数"与 Gabor 累积作为相对独立的步骤描述；复现为性能复用同一个 `build_curved_patches_t` 行走采样。这是实现层合并，不改变数学含义，但属对论文步骤组织的偏离。

### B. 忠于论文设计但实现不够完善（算法方向一致，存在工程缺口 / 固有局限）

1. **per-patch 频率估计 GPU-only，无 CPU 回退（`detect_init.estimate_patch_freq_field`）**
   数峰本身在 CPU，但采样（`build_curved_patches_t` + `_batched_conv_t`）只在 GPU；代码第 420 行直接报错 "estimate_patch_freq_field is GPU-only"。无设备异常降级路径——GPU 不可用时该步直接失败，而 Gabor 累积同样 GPU-only。忠于论文算法，但鲁棒性不如论文"确定性方法可随处运行"的隐含预期。

2. **逐像素场是"恰好确定的"系统，loss→0 不反映质量（`phase_c.polish`）**
   每相位约束一个自由度，相位损失 `E=mean((model_phi−J_phi)²)` 在构造上可优化到 0（docstring 第 199–206 行自注）。因此**最终 loss 不能用于评判场质量**。2026-11-09 下午修订：原 `[WARN]` 级的 basin 检查（局部相位误差 < π/2，论文 Sec 3.6 收敛前提）已**升格为首要 pass/fail 闸门**——`resolve_phase_sign` 中 `resid=median|J_phi−phi0| ≥ π/2` 直接 `raise RuntimeError` 终止抛光（取代把 final MSE 当质量判据的旧做法）；`final_rmse` 打印标注 "informational; NOT a quality gate"。质量口径现以 basin（首要 pass/fail）+ `roughfrac`/`basin_jump`（解剖学合理性诊断）为准。这是忠于论文"逐像素直接优化"带来的固有局限，不是 bug，但意味着评估口径必须绕过最终 loss、以 basin 闸门为首要判据。

3. **`walk_rings` 是唯一 3.3 行走法，历史门控 / 启发式已删（`detect_init.walk_rings`）**
   复现只保留论文 3.3 的行走法（不再依赖 skimage.find_contours，第 73/138 行注释）；但早期存在的多项门控 / iso 变体已删。核心算法与论文一致，但比论文隐含的鲁棒性选项更少（例如对强噪声 / 断环的回退更单一）。`merge_fragments`/`finalize_curves` 仅做方向场桥接、无几何回退；`deliver_rings_rescue` 无形态学闭运算。

4. **深度方向依赖 κ 外推 → 3D 重建轴向歧义（`volume_validate`，与 A-2 同源）**
   即便 2D 拟合良好，axial 符号（深度凸/凹）单张照片不可定。2026-11-09 下午修订：κ 不再由 `--kappa` 自由给定（默认 -1），改由 Sec 3.4 板位估计派生（`kappa_from_board_location()` → `kappa_magnitude≈1/s_rings`），符号歧义作为**已披露固有限制**保留。这不是实现 bug，而是"单照片反演 3D"的固有无解歧义；论文的 d(q) 联合优化同样受此限制，但复现用挤出 + 派生 κ 而非联合优化，使该歧义更外显。

5. **朝向场符号由 `resolve_sign` 全局展平，无显式木心几何回退（`detect_init.resolve_sign`）**
   同心径向场的 winding 在行进处用局部连续性消解，跨大异常处的 ±180° 由全局 `resolve_sign` 统一。这与论文"固定取向 youngest-at-bottom"一致，但**不**做显式木心几何回退；强同心（可见木心）情形由 `board_place` 的 pith 投影 + `phase_c` 径向模型承接，而非在朝向场层修复。属接口 / 责任划分的偏离，非算法错误。

6. **`detect_init` 不再有本地 `build_init_field`，初值装配完全委托 `board_place_paper`（契约变化）**
   第 27/67 行注释：detect_init 内联的逐剖面解缠构造已删，初值（pith_x/pith_y/x_translation/sec34_version/ring_scale）改由 `board_place.find_tree_center`/`brute_force_scale`/`fit_offset_profile`/`build_field` 产出，npz 写入新契约字段。算法等价，但**旧脚本若依赖旧 npz 字段会失效**——属接口契约变化。2026-11-09 下午修订：该契约已集中固化到新建的 **`npz_schema.py`**——以 `sec34_version`（`bp.SEC34_VERSION`）为幂等标记，定义 `INIT_REQUIRED`（`pith_x,pith_y,x_translation,across,sec34_version,ring_width,ring_scale,d_init,valid,J`）与 `COLOR_REQUIRED`（`pith,ring_w,x_translation,s_grid,sec34_version,J_phi_resolved,valid_phase,d,c_lut,transitions,color_render,latewood`）；`validate_init`/`validate_init_obj`/`validate_color` 缺字段或版本不符 → 显式 `ContractError`（无兼容回退）；文件头 docstring 固化 **3.4→3.5→3.6 严格顺序依赖**（phase_c 必须消费 board_place 板位输出、不重估）。`phase_c.main` 已改用 `npz_schema.validate_init_obj(z)` 替换内联校验。

7. **相位歧义消解已对齐论文（`phase_c.resolve_phase_sign`，非偏离，仅说明现状）**
   作为对照：2026-11-03 删除的"逐像素 π 翻转"才是偏离；现 `resolve_phase_sign` 只做整幅图两次全局判定（youngest-at-bottom 定符号 + 半环 off∈{0,π}），与论文 3.6/4.3 一致。此项列为"已忠于论文"，不计入偏离。

### 小结（相对 2026-11-03）
- 真"偏离论文"集中在两点：**朝向场结构张量替换（有意、已验证）**；**单照片 3D 拟合的 local-neighbourhood 固有限制（论文 Sec 2.1，第三轴失真仅局部可定，不可消除、须披露）**。~~**3D d(q) 压成 2D + 派生 κ 挤出（轴向符号不可定）**~~ → 经 2026-11-09 修正：这**不是保留偏差**，而是相对论文的**欠实现**——复现当前仅优化 2D 场、第三轴靠挤出/派生 κ 填充；忠实还原须拟合论文式 3D 失真场（丢弃 m_t、第三轴参与优化），该升级项见 A-2。~~**Sec 4.2 异质 α 未复现**~~ → 已于 2026-11-09 下午用精确 Elek [ESZ17] Eqn.4 真实复现，移出偏离（仅剩"波长折叠灰估计"工程缺口）。
- "忠于论文但不完善"集中在工程缺口：**GPU-only 无回退**、**逐像素场 loss 无意义（basin 已升格为首要 pass/fail 闸门、final MSE 仅信息量输出）**、**行走法鲁棒选项精简**、**接口契约已由 `npz_schema.py` 集中固化（含 sec34_version 幂等守卫与 3.4→3.5 顺序依赖）**、**3D 失真场第三轴优化欠实现（当前 2D 挤出；须升级为论文式 3D 场拟合，第三轴失真在单照片下仅 local-neighbourhood 可定，Sec 2.1 固有限制，须披露、不可消除；κ 现派生非自由但非偏差消除手段）**。
- 其余 3.2–3.6 条目（弯曲 Gabor 完整 2D、逐像素累加、环计数器、两阶段颜色重建、无正则 tv=0、Adam lr=0.03×500）经核对仍为 ✅ 同构，本次仅修正了函数名 / 口径表述，结论未变。

---

## 修订：2026-11-09（下午）Sec 4.2 真实复现 + npz 契约集中化 + basin 升格

本修订落实用户第二批实现指令（挤出基线 / κ 派生 / Elek α 映射 / npz schema / basin 升格），并随后完成 Elek [ESZ17] Eqn.4 原文核验。所有改动仅触及 `volume_validate.py`、`npz_schema.py`（新建）、`phase_c.py`，**未动其他文件**（遵循"未提及操作不做"约束）。

### 1. `volume_validate.py` — 挤出基线 + κ 派生 + Sec 4.2 真实复现

- **删除越界扩展 `geometry="fit"` 与自由 `--kappa`**：`SolidWoodVolume` 现仅保留**纯沿切平面法向挤出** `rho = s + d` 作为唯一忠实基线，对应论文 Sec 2.1 "3D fitting can only be expected to approximate … in its local neighborhood" 的 local-neighbourhood 近似，不引入自由 κ。
  - 类 docstring 残留的 `fit : rho(x,depth)=s+d+kappa*depth` 已改为纯挤出描述。
  - 末尾 `print` 引用已删除的旧 `figs['fit']`/`figs['extrude']` 双几何循环 → 改为读取 `rep['fig6_extrude']`（否则运行时 `KeyError`）。
- **κ 由 Sec 3.4 板位估计派生**（非自由给定）：新增类方法 `kappa_from_board_location()`，返回 `kappa_magnitude ≈ 1/s_rings`（s_rings = 中位径向距离 / 环距）；深度凸/凹符号歧义作为**已披露固有限制**保留（实体 + 板位估计只缓解未消除）。
- **Sec 4.2 异质 α 现真实复现**（原"仅语义保留"项关闭，见 A-3 修订）：
  - 模块常量 `ELEK_CS=0.04526`、`ELEK_AK={0.065773,0.201198,0.279264,0.251997,0.201767}`、`ELEK_BK={1.569383,6.802855,28.61815,142.0079,1393.165}`、`ELEK_ETA=1.5`、`ELEK_G=0.4`（Elek 打印树脂标定；Nindel 套用于木材属已披露建模近似）。
    - `elek_forward_alpha_to_C(α) = Cs + (1−Cs)·Σ a_k·α^{b_k}`（Eqn.4 正向，供自洽校验）。
    - `surface_to_volume_albedo(R)` = Eqn.4 **逆** C→α（Nindel 实际用法：表面反射率→体积 α）；对 α∈[0,1] 严格单调，向量化二分根求解（48 次达 float64；R≤Cs→0，R≥1→1）。
  - 逐环早/晚材 μt 用论文常数 `MU_EARLY=6.5`、`MU_LATE=16.0 mm⁻¹`（[SKSG18] 杉木）。
  - `sec42_albedo()` 从恢复表面色（灰度/luma 代理）早/晚材均值经 `surface_to_volume_albedo` 得 α；`veneer_backlit(..., albedo=albedo_map)` 将 α(λ)、μt 接入参与介质渲染器，回报吸收/散射光学厚度 τ_a、τ_s。
  - `paper_constants.sec42_albedo_reproduced` 由 `False` → `True`；删除 fit/extrude 双几何循环，仅保留 `sec42` 设计（冗余设计已删）。
  - 已知限制：当前 color npz 仅存 luma，α 是**波长折叠的灰**估计；逐波长 α(λ) 需把 RGB 颜色图写入 npz 契约。

### 2. `npz_schema.py` — 新建集中契约（固化 3.4→3.5 顺序依赖）

- 以 `sec34_version`（`bp.SEC34_VERSION`）为幂等标记，集中定义规范字段集：
  - `INIT_REQUIRED`（board_place_paper 产物，Sec 3.4/3.5）：`pith_x, pith_y, x_translation, across, sec34_version, ring_width, ring_scale, d_init, valid, J`。
  - `COLOR_REQUIRED`（phase_c 产物，Sec 3.6）：`pith, ring_w, x_translation, s_grid, sec34_version, J_phi_resolved, valid_phase, d, c_lut, transitions, color_render, latewood`。
- `validate_init` / `validate_init_obj`（校验已加载对象）/ `validate_color`：缺字段或 `sec34_version` 不符 → 显式 `ContractError`（无兼容回退）。
- 文件头 docstring 固化 **3.4→3.5→3.6 严格顺序依赖**：phase_c 必须消费 board_place 板位输出，不重估。
- 经核验真实 init npz 含全部 `INIT_REQUIRED`：`detect_init` 写 `J/J_phi/J_mag/valid/ring_width/across/d_init`，`board_place_paper` 全量透传并补 `pith_x/pith_y/x_translation/ring_scale/sec34_version`。

### 3. `phase_c.py` — basin 升格为首要 pass/fail + 接入 schema

- `import npz_schema`；`main()` 用 `npz_schema.validate_init_obj(z)` 替换内联的 `sec34_version / pith_x / pith_y / across / x_translation` 校验；保留 `x_translation>=0`、`across` 有限、残留 `axis_*` 字段的 STALE 守卫。
- **basin 检查升格为首要 pass/fail 闸门**：`resolve_phase_sign` 中 `resid = median|J_phi−phi0| ≥ π/2`（论文 Sec 3.6 "local phase error < π/2" 收敛前提）由 `[WARN]` 改为 **`raise RuntimeError`**——违者判 FAIL 并终止抛光，取代把 final MSE 当质量判据的旧做法。
- `final_rmse` 打印注明 **"informational; NOT a quality gate"**（逐像素场构造上可优化到 0，对质量无信息量）；`roughfrac` / `basin_jump` 仍作解剖学合理性诊断保留。

### 4. Elek [ESZ17] Eqn.4 原文核验（2026-11-09 收尾）

- 本地 `claude-papers/papers` 无 Elek PDF；从 Nindel bibliography 定位确切引用（Elek et al., ACM TOG 36(6), Art.241, 2017, "Scattering-aware Texture Reproduction for 3D Printing"，被 Nindel 标 `[ESZ17], their Eqn. 4`），下载 low-res PDF 至 `D:/data/texture/_diag/elek2017_lowres.pdf`（PyMuPDF 抽取逐字核对）。
- 精确式已落地并数值核验：`C(0)=C_s=0.04526`、`C(1)≈1`；逆回环 `inverse(C(α))=α` 误差 ~1e-15；旧 `ω₀=2R` 近似在中等反射率严重低估（R=0.2 → 0.40 vs Elek 0.90），且对高-R 晚材退化成 1 并丢失界面修正——已被精确式替换。

### 5. 验证
- 三文件 `py_compile` 全 COMPILE_OK；`import npz_schema`（含 `import board_place_paper`）链路正常，`INIT_REQUIRED` 与真实 init npz 一致。
- `volume_validate` 数值测试：Elek 端点 / 逆回环 / 与旧近似对比均通过。

### 6. 对既有偏差清单的再分类（对应 A/B 节与小节的同步更新）
- **A-2（3D d(q)→2D+κ）**：保留为偏离，但口径更新——κ 现**派生**自 Sec 3.4（非自由），挤出基线为唯一忠实 3D 装配，fit 扩展已删；轴向凸/凹符号歧义仍是单照片固有限制。
- **A-3（Sec 4.2 α）**：从"偏离/未复现"**移出**——现已用精确 Elek Eqn.4 真实复现，仅剩"波长折叠灰估计"这一已知限制，列为工程缺口而非方法偏离。
- **B-2（final loss 无意义）**：保留为工程缺口，新增"basin 已升格为首要 pass/fail 闸门，final MSE 仅作信息量输出"。
- **B-4（深度轴向歧义）**：口径同 A-2 更新（派生 κ）。
- **B-6（契约变化）**：更新为"已由 `npz_schema.py` 集中契约固化，含 sec34_version 幂等守卫与 3.4→3.5 顺序依赖"。
- 文件清单补充 `volume_validate.py`、`npz_schema.py`。

