# CHANGELOG — Nindel 2023 复现代码：修复与变更详细记录

> 本文件是 `RUN.md` 精简时移出的「详细历史叙述」存档。`RUN.md` 只保留可执行的命令与操作须知；
> 这里展开每一轮修复的**根因、代码改动、复现证据与重跑步骤**。
>
> 方法保真度的最深根因审计（逐节对照论文、坐标对齐、偏差清单）见 `AUDIT_3.2-3.6.md`。
> 本文件聚焦**运行相关的"修了什么 + 为什么 + 重跑前必须做什么"**。
>
> 约定：`detect_init.py` / `board_place_paper.py` / `phase_c.py` 为方法核心；远程统一环境 `conda activate mokume`。

---

## 时间索引

| 日期 | 主题 | 重跑前动作 |
| --- | --- | --- |
| 10-18 第三批 | P0 流水线 bug：共轭抵消 / 边界截断 / 环宽双 bug / d_init 符号 / 字面朝向场 / 逐像素累加 | 删 init 重 detect |
| 10-19 第五批 | GPU 初场退化（坐标 clamp 不一致）+ 运行层重构（3-GPU 并行 / train-test 链路拆分）+ 靶相位候选修正 | 删 init 重 detect |
| 10-20 | 打分用原始 trace 掩码（precision 虚低）+ board_place 环梯崩溃（T 崩到 2px） | 删 init / 删 eval_init 重跑 |
| 10-27 | 论文同构环追踪（`--paper-target` 写死 `I_φ=-π/2`）+ pith-aware 同心渲染 | 重 detect（树心投影生效） |
| 10-28 (1) | `ring_width_from_phase` 非单调脆弱性（噪声"抖回"/几何反向漏计） | 删 init 重 detect |
| 10-28 (2) | `build_init_field` 的 `k` 整数周期偏移（最实质 bug） | 删 init 重 detect |
| 10-29 | `check_leakage.py` 默认排除 `c_out` → 防泄漏门控假通过 | 用 `--exclude` 清空重跑 |
| 11-02 | walk_rings 接入交付链（method="walk"）+ 12 面 A/B（论文 3.3 行走法 vs iso 等值线） | 预注册协议 REJECT，iso 保持为交付基准 |
| 11-03 (1) | Gabor 输入默认不走带通（保留 bandpass_ring 实现）+ `--max-size` 默认 0（不降采样，UV 度量校正留下游） | 改动输入尺度/频段，需重基线核对（远程 GPU） |
| 11-03 (2) | 裁剪下限 RING_PERIOD_LO 22→12 + 删除 stride_anchors/--stride + 删除下采样(LANCZOS)/UV缩放代码，Gabor 固定 stride=1 逐像素 | 原生分辨率重基线（近髓心 15–20px 环保真）；eval 面计算量不变 |
| 11-03 (3) | phase_c 清理：删逐像素 π 翻转（改全局消解）+ 删 inpaint/base_sigma/hints | 删旧 init 重跑 phase 3（`--polished/_color` 会变） |
| 11-03 (4) | Stage 2 颜色重建五步显式化 + LUT 线性插值 + 重建图 `_recon.png` 无条件落盘 | 重跑 phase 3（`_recon.png` 新增；`c_lut/color_render` 略变） |
| 11-03 (5) | 相位定义归位（P' 改卷积、删 PHASE_OFFSET）+ 删 3 项死实现与 --paper-target | 重跑 detect（J_phi 变了；旧 npz 会告警） |

---

## 2026-10-18 第三批 — 流水线 P0 bug（根因与修复）

**背景**：前几批在 300² 合成图上验证"等价"，但真实纹理（750²）暴露多类退化。 deepest 根因见 `AUDIT_3.2-3.6.md §二 P0`；运行相关的修复动作如下。

### (a) 共轭抵消（conjugate cancellation）
- **根因**：无木心的近平行环几何下，中心参照播种使 `across` 在图像中线两侧反向，左右 patch 的复 Gabor 响应互为共轭相消。
- **修复**：`resolve_across_seeds` 改为**光栅序邻域传播**（行内 cumprod + 行间对齐）。环法向是光滑无涡旋障碍的场，任一几何都得到一致选择；中心参照仅作非网格锚点回退。
- **证据**：条纹合成图相干性 0.12 → **0.984**。

### (b) 边界截断
- **根因**：越界样本被 `mode="nearest"` 钳成边缘值并散射到边界像素，虚增覆盖计数。
- **修复**：`inside` 掩码 + **0 填充**（越界样本=无信息）+ 只散可观测样本；频率估计 / DC 去除 / 散射只用 `inside` 真样本。

### (c) 环宽双 bug（环计数器）
- **根因**：① 包裹相位 `signbit` 在 ±π 绕回处也触发（误判 13px / 真值 18px）；② 改 unwrap 后 `signbit` 又只触发一次（回退 26px，把 d_init 污染成 0.44× 斜坡）。
- **修复**：改用**环计数器** `ri = floor((unwrap − level)/2π)`，取 `diff(ri)` 非零处为穿越点（每环一次）。
- **证据**：合成图 ring_w 18.00 / 18.00（0.0% 误差）。
- **注**：此处的"双 bug"是第三批的**包裹/unwrap signbit 触发器**错误；10-28 的另一次环计数器修复（非单调脆弱性）是**不同**问题，见下文 10-28 (1)。

### (d) d_init 符号
- **根因**：累加相位是图像相位的**共轭**（`I_φ = −φ_img + const`，一致性 0.96 实测），直接喂 `build_init_field` 得反射场 `−(s_obs+s)`，`|d|` ~ 图像尺寸。
- **修复**：主流程试 `±φ`，按物理先验（失真为小扰动）取 `|d|` 中位**小**者。

### (e) 字面朝向场（去结构张量）+ 逐像素累加
- **根因 / 修复**：3.2 朝向场恢复为论文字面「平滑 Scharr → 矩形邻域平均梯度 → 旋转 90° → 归一化」，**非**结构张量；±180° 符号在行进处用局部连续性消解（同心径向场是 winding ±1 涡旋，数学上不可全局单值化，勿再尝试 doubled-angle unwrap）。
- 弯曲 Gabor = 完整 2D 复 Gabor + **逐像素（stride=1）累加所有 patch**（论文字面 p=q=80）。

> ⚠️ 旧 `RUN.md` §6 表里写的"结构张量+高通"是早期试探方向，**已被放弃**；最终（第三批）结论是保留字面梯度场并修上述 (a)–(d) 真 bug。权威叙述以 `AUDIT_3.2-3.6.md` 为准。

---

## 2026-10-19 第五批 — GPU 初场退化 + 运行层重构

### (a) GPU 初场退化（真实纹理上 |d|p50 ~ 图像尺寸）
- **根因**：GPU 孪生 `_sample_field_t` 坐标 clamp 到 `W-1`（边界列/行由 `grid_sample` 读 border 值），与 CPU 孪生 `np.clip(…, w-1.001)`（始终落在 [0,n-1] 内、右/下邻恒有效）不一致。单像素边界差在聚合时足以翻转全局 across-seed / 相位符号解算 → 真实纹理上 GPU 路径产出退化 d_init（B01 750² |d|p50≈155px；H11 260² 同类）。合成图因边界贡献占比小、`inner` 掩码几乎全真而未触发，故前几批 300² 等价性验证未能暴露。
- **修复**：`_sample_field_t` 与 CPU 逐像素对齐（`W-1.001 / H-1.001`）；`detect_init.main` 新增**退化初场守卫**（`|d|p50 > 0.3·min(h,w)` 即打印 `DEGENERATE d_init` 警告而非静默写坏文件）+ `--force` + npz 已存在时的幂等跳过。
- **状态**：合成端到端已通过；真实块首跑验证见 10-29 运行日志（所有面 `|d|p50` 2–39px，守卫未触发，未见退化）。

### (b) 运行层重构（算法参数全不变）
- **3-GPU 并行**：`run_pipeline.sh` 每面钉一张卡、`GPUS` 环境变量选卡，以 3 面为一波交错；6 面块 ≈ 2 波。
- **train / test 链路拆分**：训练/拟合走 `run_pipeline.sh`；测试/评估单独 `run_eval.sh`（仅在 38 测试块做检测-vs-标注打分），互不污染。
- **显存守卫**：`torch.cuda.is_available()` 为 False → 硬 exit 8；空闲守卫 `MIN_FREE_GB=6` 非致命；每 wave 前重检；某波 OOM 失败重试同一窗口（最多 5 次）。
- **设备参数修正**：旧运行器给 `detect_init` 传 `cuda:0`（其只接受 auto/cuda/cpu）→ 改为 `--device cuda`。

### (c) 靶相位候选修正（`main.py`）
- **根因**：靶相位用 `len(rings)` 选错——实测标注在 `+π` 而非 `±π/2`。
- **修复**：候选扩为 `{−π/2, +π/2, +π, 0}`，改 `median|I|` 无标注准则选靶。

**重跑前动作**：`rm -f init_fields/*_init.npz`，重 detect。

---

## 2026-10-20 — 打分掩码 + board_place 环梯崩溃

### (a) 打分用原始 trace 掩码（precision 虚低）
- **根因**：`run_eval.sh` 用 `trace_rings` 的**原始**掩码（含约 55% 伪片段）算 precision → precision 虚低。
- **修复**：用 merge/filter **后**的干净环重建掩码重打分。

### (b) board_place 环梯崩溃（碎片间距 1–2px → T 崩到 2px）
- **根因**：`board_place.find_tree_center` / `ring_scale` 在碎片间距 1–2px 时，环梯崩溃使 `T` 崩到 2px，并写回 `ring_width` 键覆盖 detect 的健康值。
- **修复**：detect 的 `ring_width` 锚定 **ladder 容差** + **尺度搜索初值** + **T≥5px 守卫**（`board_place_paper.py`）。

**重跑前动作**：`rm -f init_fields/*_init.npz`（重 detect）；评分重跑 `rm -f eval_init/*_init.npz`。

---

## 2026-10-27 — 论文同构环追踪 + pith-aware 渲染

- **环追踪论文同构**：`trace_rings` `--paper-target` 默认开、写死 `I_φ = −π/2`（共轭下对应论文 π/2）；原 4 候选 `median(mag)` 经验搜索**删除**；`across[0]≥0` 全局钉死**移除**，符号翻转由 `resolve_phase_spatial` 空间兜底（全局符号由"youngest-at-bottom"固定，半环 π-flip 按 pith 投影逐像素对齐）。
- **pith-aware 渲染**：含木心投影的初场自本日起渲染**同心弯弧环**（此前无 pith → 平行回退出直线，与照片弯弧结构不符）。
- **斜切面位置查询限制**：`cut*_col.png` / `vol_ct.npz` 不记录斜切面相对六面的朝向，无法把 3D 环位置投影到 2D 照片，`eval_oblique.py` 的 `positional` 标记 **PENDING**（不编造数值）；注入每块朝向后可填 `score_positional()`。

---

## 2026-10-28 (1) — `ring_width_from_phase` 非单调脆弱性

**严重度**：中（经验过滤半遮半掩，原则性未修）。文件：`detect_init.py` `ring_width_from_phase`。

### 机制
- 计数器用 `ri = floor((up − level)/2π)`，`zc = nonzero(diff(ri))`，间隔 `diff(zc)` 当环距；`up` 来自 `np.unwrap(prof)`。
- `np.unwrap` 忠实跟随真相位：若 `up` 中途回落（噪声把 `φ` 抖回、或环弯曲使直剖面局部沿环走、相位梯度反向），`ri` 会先 `+1` 再 `−1`——`diff(ri)` 仍非零，把一次伪前进/伪回退也计成"穿越"，真实环距被**错误拆分或多计**。
- 原有两道过滤（`steps∈[5,120]` + `keep>0.6·med`）只挡得住 **<5px 窄脉冲**；反向段更宽（>5px 且接近真实 T 占比）时会被算成半个/多半个环，污染中位数——纯经验兜底，非原则修复。

### 实测证据（本地 import 真实函数，合成相位场，across=[1,0]）

| 情形 | 改前中位数 | 改后 | 真值 |
| --- | --- | --- | --- |
| 干净 T=27 | 27.00 | 27.00 | 27 |
| 噪声尖脉冲+σ0.22, T=27 | ~26.0 | **27.00** | 27 |
| 几何类反向(曲率) T=60 | **~58.0 (−3.4%)** | **60.00** | 60 |

几何反向那行最说明问题：直剖面假设在弯曲区局部失效时，未改前中位数系统性偏低，改后精确。

### 修复
计数前对解缠相位做中值滤波（~第 999 行）：
```python
up = np.unwrap(prof)
up = ndi.median_filter(up, size=7)   # 抹平脉冲式回落，保住缓变穿越斜坡
ri = np.floor((up - level) / (2.0 * np.pi))
```
原理：真实环穿越是跨越数十像素的缓变斜坡，7px 中值几乎不改它；噪声"抖回"是 <3px 脉冲，被直接抹平 → `ri` 恢复单调计数。窗口 7 对环宽 ≥15px 的缓变斜坡无害。

### 残留局限（本质问题，未改）
真·几何反向（节子/强曲率使直剖面根本不垂直环）下，T 沿剖面本身不恒定，中值滤波无法"恢复"一个不存在的恒定 T——是"直剖面假设"失效，非计数器 bug。严重时应在曲率大的剖面直接跳过，或改为沿环法向取剖面。

**重跑前动作**：`rm -f init_fields/*_init.npz`，重 detect。

---

## 2026-10-28 (2) — `build_init_field` 的 `k` 整数周期偏移（最实质 bug）

**严重度**：高（系统性偏移，非随机噪声）。文件：`detect_init.py` `build_init_field`。

### 机制
- 原代码 `k = nanmedian(ideal − obs)` 在**整条剖面**取中位数；`obs = (up − median)/2π` 在低幅度区是失真相位（被 `np.unwrap` 当随机游走放大成大值）。
- 低幅度样本把中位数带偏 → `round(k)` 差 1（甚至多个）周期 → `val = (obs + k − ideal)*ring_w` 整条剖面 `d_init` **系统性偏移 `ring_w`（甚至数×`ring_w`）像素**。

### 实测证据（本地 `_diag/diag_kbug.py`，低幅度占多数 58% 且偏置）

| k_true | whole-median k | masked-median k | 整剖面偏移 |
| --- | --- | --- | --- |
| 1 | **2** | 1 | **+27px** |
| 4 | **2** | 4 | **−54px** |

中位数的稳健性只在低幅度区占比 <50% 时成立；一旦不可靠区占多数或偏置，整条剖面系统性偏移。

### 修复（~第 925–934 行）
参考中心 `obmed` 与 `k` 都**只取 `mprof >= thr` 的高幅度可靠样本**；低幅度样本本来就被 `val[mprof<thr]=nan` 剔除，其参考中心化不影响结果。可靠样本 <8 时退回全局估计（退化保护）：
```python
good = mprof >= thr
if np.count_nonzero(good) >= 8:
    obmed = np.nanmedian(up[good])
    k = float(np.nanmedian((ideal - obs)[good]))
else:
    obmed = np.nanmedian(up)          # 可靠样本过少，退回全局(退化保护)
    k = ...                            # 同全局
```

### 验证（import 真实函数）
- 混合合成（左 40% 干净 / 右 60% 低幅度噪声，k_true=3）：修复后 clean 区 `d_init` median=**0.00px**，p90|d|=10.8px（<ring_w/2），无系统性偏移。
- 全高幅度干净（k_true∈{0,3,−2}）：median 全为 **0.000px** → 无回归。

### 相关：全局恒定 `ring_w` 的线性趋势（已记录，未改）
`ideal = (s − s.mean())·comp/ring_w` 用全局恒定 `ring_w`，对间距渐变（近髓窄/远髓宽、视角畸变）的年轮会留线性系统趋势：
- 下游若只关心**局部形变** → 可接受，被 `phase_c` 低频项吸收；
- 若关心**绝对环位置** → 需改局部 `ring_w`（按位置/按剖面估计斜率）。已在 `ideal` 处加注释说明前提。

**重跑前动作**：`rm -f init_fields/*_init.npz`，重 detect。

---

## 2026-10-29 — `check_leakage.py` 假通过（防泄漏门控失效）

**严重度**：流程合规（论文 Sec 4 防泄漏协议门控没真正执行）。文件：`check_leakage.py`。

### 机制
- `--exclude` 默认 `default=["c_out"]`（`check_leakage.py:32`）。设计本意：`c_out` 是*评估输出*目录，test 块合法产物（如 `c_out/H11A_polish.png`）扫它会误报，故默认排除。
- 但训练流程用 `train_blocks.txt`（H03、H18）跑完整 pipeline 时，想验证"输出里没混进 test 块"——**恰恰需要扫 `init_fields` / `c_out` 的文件名**。场景不同，默认 exclude 不适用。
- 用户原命令 `python check_leakage.py --test-blocks ./test_blocks.json --scan c_out ./color_hints`：
  - `--scan c_out` → 命中默认 exclude → 打印 `skip excluded dir: c_out`，**没扫**；
  - `--scan ./color_hints` → 目录不存在 → 打印 `skip missing`；
  - 结果 `nfiles=0` → `OK: no test-block IDs in 0 files`。**一个文件都没查，当然"无泄漏"**——这是 vacuous pass（假通过）。

### 本地复现（`_diag/leaktest`）
- 原调用 → 扫 0 文件；
- 正确调用（`--scan init_fields c_out --exclude`）→ 真正扫描产物，能抓到 test 块（测试里故意把 H18 放进 test_blocks，被成功报出）。

### 正确调用（你的场景）
```bash
python check_leakage.py --test-blocks ./test_blocks.json --scan init_fields c_out --exclude
```
- `--exclude`（不带值）清空排除列表 → `c_out` **会被真正扫描**；
- 同时扫 `init_fields`（detect 中间产物）和 `c_out`（最终 polish 输出），两层都查；
- 文件名正则 `([A-Z]{1,3})(\d+)[A-F]` 正确从 `H03A_init.npz` / `H18F_polish.png` 提取块 ID `H03`/`H18`，且 `.npz` 在 content 扫描扩展名内（连文件内容里的块 ID 一起查）。

### 更强的检查（可选，反向校验输出 ⊆ train）
```bash
ls init_fields c_out | grep -oE '[A-Z]{1,3}[0-9]+[A-F]' \
  | sed -E 's/([A-Z]+[0-9]+)[A-F]/\1/' | sort -u
```
把这串与 `train_blocks.txt` 比对，确认所有产物都恰好是 train 块，无来历不明块。

**重跑前动作**：把 `check_leakage.py` + `test_blocks.json` 部署到服务器运行目录（原 `run_pipeline.sh` 末尾直接 `python check_leakage.py` 因服务器 cwd 缺该文件而失败），然后补跑上面正确命令。

> **2026-10-29 后续**：用户决定不再需要该泄漏门控，已从 `run_pipeline.sh`（含 `DO_CHECK` 默认与 `--no-check` 选项）与 `run_test.sh`（传 `--no-check` 处）彻底移除调用，并 `bash -n` 校验通过。该检查转为纯手动可选工具，未从仓库删除。

---

## 附：运行日志复核（2026-10-29 实际跑 train H03/H18）

- 3 卡（0=4090、1=4090 D、2=3090），12 面全部完成。H03F 首次 attempt 瞬时 OOM（GPU 0 24GB 仅 797MiB 空闲 + 同卡他进程占 16.82GiB），launcher 自动重试后成功；H03D/H03E 被冗余重跑（确定性，无害）。
- 指标全部健康：`|I_im|/|I_re|` 0.22–0.42（≥0.1 proper bandpass）；`init_rmse` 0.97–1.41 rad；`final_rmse` 全 0（样本内构造性，非泛化指标）；`frontal pixel_mse` 0.0011–0.0032（唯一实质质量信号，健康）；`foldfrac` 除 H03B=0.0105 边际超标外全 ≤0.0001；选面 gate 通过 H03→H03A、H18→H18F。
- **相位检测到的初始 `ring_width` 普遍偏大 25–61%**（如 H03C 77.7→53.0、H18B 26.8→18.1、H18E 57.6→38.1），被 scale search 纠正——与 10-28 两处脆弱性（环计数器漏计 / `k` 被低幅度带偏）症状一致。若本次跑的是修复前版本，重跑 detect 应让初始检测更准；最终指标已被 scale search 兜底，不影响结论。
- **防泄漏门控已取消**：该门控（见上·10-29 节）已从运行脚本移除，不再自动执行，转手动可选；本次 val 运行的 `LEAKAGE: 37 hits` 属预期内（详见下方「关于本次 val 运行的 LEAKAGE 输出」），不影响流程。

---

*详细根因审计（逐节对照论文、坐标对齐、偏差清单）见 `AUDIT_3.2-3.6.md`；精简运行指南见 `RUN.md`。*

---

## 2026-11-03 — Gabor 输入默认不带通 + 不降采样（保近髓心细环 / UV 度量）

**背景**：用户指出 Mokume 近髓心环可能只有 15–20px，而 `period_lo=22` 同时卡在 (1) `bandpass_ring` 高频截止（15–20px 被衰减）与 (2) `estimate_patch_freq_field` 周期裁剪下限（15–20px 被 clip 到 22 → Gabor 核 σ_x 失配）。且固定 750 降采样会把原生细环压扁、破坏度量尺度。用户决策：带通实现保留但暂不接入；降采样改用 UV 缩放（保 metric）。

**代码改动（detect_init.py）**：
- Gabor 输入：`img_bp = bandpass_ring(hp) if a.gabor_bandpass else hp`（行 2076）。默认 `a.gabor_bandpass=False` → 直接喂高通原图（维持 Gabor 原始图），**不采用带通设计**。`bandpass_ring` 实现（行 300）保留，需时 `--gabor_bandpass` 开启。
- 方向场：`st_orientation` 的带通分支（行 213，`bandpass=True` 消融开关）本来就默认 `False`，不参与带通，与此一致。
- 输入尺度：`--max-size` 默认 `750 → 0`（行 1966），即默认**不降采样**，保持原生分辨率（保真近髓心细环度量尺度）。`0` 仍保留"显传 750 复现论文 Sec4 目标分辨率"的能力。无任何 run 脚本硬编码 `--max-size`，故改动不会被脚本覆盖。
- 注释同步：去掉"paper-scale 750x735"误导文案，注明度量校正（UV 展开）由 `board_place_paper`/`phase_c` 的几何在检测链下游完成。

**未改（用户选择保留）**：`RING_PERIOD_LO=22` 常量与逐 patch 周期裁剪下限未动。即 15–20px 环period 估计仍会被 clip 到 22（仅影响 Gabor 核尺度，不影响带通）。若后续要真 15–20px 保真，需把该裁剪下限也下移到 ~12px（与带通解耦）—— 待用户确认。

**UV 展开的约束（重要）**：UV / 正面展开依赖树心 + 径向畸变 `d_init`，而 `d_init` 由检测**后**的 `board_place_paper`（Sec 3.4–3.5）估计 → 展开不能放在检测之前（循环依赖）。论文本身也是"2D 先检环 → 再估几何 → 再展开做 3D/正面渲染"，`phase_c` 已用 `d_init` 做度量校正。故本次"UV 缩放"在检测时点的可实现半步 = **停掉破坏性固定降采样、保原生 metric**；真正的几何 UV 展开是检测链下游/迭代能力，未重做。

**重跑前动作**：输入尺度与频段改动会改变检测基线，需在远程 GPU 重核对（建议先单面 `--max-size 0` 试跑确认显存/时长，再批量；原始 750 行为可用 `--max-size 750` 复现）。已部署 `pjj_work/detect_init.py`（备份 `bak_nobp_nods`）。

---

## 2026-11-03 (2) — 裁剪下限 22→12 + 删除 stride_anchors/--stride + 删除降采样/UV 缩放代码

**背景**：用户确认 (a) 论文 Sec4 数据集与 Mokume 不同，750×735 分辨率不能作为本复现的尺度参照；(b) 近髓心 15–20px 环靠 `RING_PERIOD_LO=22` 的裁剪下限被截成 22 → Gabor 核 σ_x 失配，需把下限调到 12px；(c) 取消 UV 缩放与降采样，删除相关代码；(d) 弯曲 Gabor 采用 stride=1 逐像素计算，不再使用 `stride_anchors` 子采样。

**代码改动（detect_init.py）**：
- 裁剪下限：`RING_PERIOD_LO = 22.0 → 12.0`（行 115）。同步影响：① 逐 patch 周期裁剪 `np.clip(period_field, RING_PERIOD_LO, RING_PERIOD_HI)`（行 2103）放行 12–22px 环的真实 period；② `bandpass_ring` 默认 `period_lo=RING_PERIOD_LO` 也随之降到 12（开启带通时不再砍 15–20px 环）。注释与 docstring 中"<22px/22–120px"同步改为"<12px/12–120px"。
- 删除 `stride_anchors(shape, stride)` 函数（原行 341–350）。Gabor 锚点在 `main` 直接内联 `np.mgrid[0:h, 0:w]` 生成**逐像素**网格（stride=1，完全忠实论文"围绕每个点"）；`estimate_patch_freq_field` 的粗网格改用内联 `np.mgrid[0:H:stride, 0:W:stride]`（仍用 `PATCH_FREQ_STRIDE=8` 便宜估计频率场，随后上采样成 (H,W)）。删除 `--stride` CLI 参数，`main.py`/`run_eval.sh` 同步去掉 `--stride` 传递；npz provenance 中 `stride` 固定写 `1`。
- 删除降采样代码：移除 `--max-size` 参数（原行 1966–1971）与 `main` 中 LANCZOS 缩放块（原 2035–2050），图像一律**原生分辨率**读入，不做任何尺度变换。npz 中删除 `img_scale` 与 `max_size` 两个字段（`phase_c.py` 不读取，确认无下游依赖）；`curved_gabor_accumulate` 内 "--stride N" 注释改为"固定 stride=1"。
- 文档串 / 注释：`usage` 示例去掉 `[--stride 2]`；`AUDIT`/npz keys 注释去掉 `img_scale, max_size`。

**UV 缩放说明**：detect_init.py 中本无独立 UV/unwarp 代码（真几何 UV 展开在检测链下游 `board_place_paper`/`phase_c` 的 `d_init`，依赖先检出的环 → 循环依赖，检测前无法展开）。本次"删除 UV 缩放代码"落实为：移除尺度变换（`scale` 变量、LANCZOS、`img_scale`/`max_size` 字段）与"paper-scale 750"误导文案，标注"UV 展开由下游几何完成"。

**行为影响**：
- 对 `eval_init` 面（~743×750）：Gabor 本就 `--stride 1` 默认逐像素，**计算量不变**；唯一实质改变是周期裁剪下限 22→12（近髓心细环 φ 更贴真周期，核 σ_x 不再过宽）。
- 对原生大图（1880–3800px）：此前 `--max-size` 默认已 0（不降采样），本次只是把"降采样开关"彻底删掉，杜绝误传 750 压扁细环；原生分辨率下 stride=1 累积量随边长平方上升，需在远程 GPU 先单面试跑确认显存/时长。

**部署**：`detect_init.py`/`main.py`/`run_eval.sh` 已部署 `pjj_work/`（备份 `bak_nostride_nods`），两端 `py_compile` 通过，无 `stride_anchors`/`a.stride`/`a.max_size`/`LANCZOS` 残留代码引用（仅说明性注释）。

---

## 2026-11-02 — walk_rings 接入交付链 + 12 面 A/B（论文 3.3 行走法 vs iso）

**背景**：用户要求把论文 3.3 行走法（`walk_rings`）接入 `deliver_rings_rescue`（method="walk"），对 12 面（H01A–H01F、H11A–H11F，取自 `Automatic_inference/eval_init/*_init.npz`，标注 `obs_eval/eval/H01、H11`）做 A/B，验证行走法能否替代 iso。

**代码改动（detect_init.py）**：
- `detect_rings` 接受 `method="walk"`：当 `method=="walk"` 时调用 `walk_rings(phi, mag, cos_t, sin_t, target, valid, **kw)` 返回 `(curves, walk_mask)`；不再只支持 `auto/iso`。
- `deliver_rings_rescue` 返回标签：`"walk" if method=="walk" else "iso"` + `"+ray-rescue+close"`（walk 同样走 per-ray 救援 + 闭运算后处理，与 iso 同口径）。
- `resolve_sign(*st_orientation(hp))` 重算朝向场（**不带通**，忠于论文 3.2）；两种 arm 共用 φ/mag/pith，差异仅检测方法。
- argparse `--ring-method` choices 加 `"walk"`。
- 部署前备份 `pjj_work/detect_init.py.bak_walk_integ`。

**实验配置（预注册协议 walk-A1/v1，先定规则后跑）**：
- arm A = iso（`detect_rings_iso` + 救援 + 闭运算）；arm B = walk（`walk_rings` + 救援 + 闭运算）。
- 判定门：`reject` 当 Δsen < −0.005 或 Δpre < −0.03；`keep` 当 Δsen ≥ 0.02 且 Δpre ≥ −0.02；`alt` 指定 H11C/H11D 作候选替代面（boost 0.05）。
- 复用 `_diag/judge_walk_ab.py`（直接调 `deliver_rings_rescue(method=...)`），12 面 nohup 后台跑，结果 `_diag/out/ab_walk12.json`。

**结论：REJECT**。聚合 Δsen = −0.158（< −0.005）、Δpre = −0.198（< −0.03）；12 面中 9 面 walk 召回更差、11 面精度更差。
- walk 召回时好时坏（仅 H01B +0.14、H01F +0.25 优于 iso；H11C 持平），但精度**系统性偏低**（过检：B 的 n_curves 普遍 60–100 vs A 的 8–78，pre 全低）。
- 根因（与 H18D 早期裸 walk 同源）：`walk_rings` 沿朝向场走、**无 |φ−target| 绝对门**，弱区朝向场噪声大时追踪到非环结构（右中区缠绕越界），碎片未覆盖标注环代表点。H01A 叠加图印证：iso 绿线在弱面也稀，walk 红线在右中「缠绕乱画、越过环界」。
- 时间代价：walk 单面 4–12s（iso 0.4–1.6s），约 8× 慢。

**对交付的影响**：保持 iso 为 3.3 检测交付基准（论文同等相位等值线），`walk_rings` 仍保留为论文 3.3 真实现但**未替代 iso**。已知偏离清单不变：3.3 现状=iso 等值线；walk_rings=论文 3.3 行走法实现（实验未达 iso、游离未接链）；bandpass_ring 仍加在 Gabor 输入前（论文无此步）。

**重跑前动作**：若调 walk 参数（seed_tol/动量/漂移门）重测需重跑 `judge_walk_ab.py` 全 12 面；iso 路径不受影响，无需重 detect。

## 2026-11-03 (3) — phase_c 清理：逐像素 π 翻转 / inpaint / base_sigma / hints

**背景**：`phase_c.py` 累积了四处 `base_mode` 期的冗余，且 `resolve_phase_spatial` 的"逐像素 π 翻转"
与论文 Sec 3.6/4.3 的**几何**规则不符。

1. **删除逐像素 π 翻转**（`resolve_phase_spatial` → `resolve_phase_sign`）
   - 旧实现：每个像素独立选 `|Js−φ0|` 与 `|Js+π−φ0|` 的更小者。两个后果都与论文不符：
     ① 判定用了 φ0，等于把参考相位改写成抛光将要拟合的那条斜坡 → `(pith,T)` 误差被静默吸收，
     `init_rmse` 失真（违反 Sec 3.6"初值局部误差 < π/2"这个待检验前提）；② 在 `d0≈d1` 的等距处
     翻转与否任意跳变 → 图上凭空出现一条半环不连续线，平滑的 `d` 无法吸收。
   - 新实现：只做两次**整幅图共用**的判定——符号（youngest-at-bottom）+ 半环 `off∈{0,π}`。
     整环偏置等价于 `d` 的常数平移，由抛光吸收，不必处理。
   - **附带修正（实测暴露的真 bug）**：原符号判据用"上下半幅包裹相位中位数比较"，
     当半幅跨多个环时中位数恒≈0，等于抛硬币（合成同心环上直接选反，mse=3.27、`init_rmse=1.81rad`）。
     改为相位场**竖直梯度方向**（相邻像素包裹相位差的圆均值），并以 `|gy| / mean|sinΔφ| < 0.05`
     作为"无竖直偏好"的判据回退 `sgn=+1`（圆对称场合成的噪声残差不再被当成方向证据）。
     合成回归：`init_rmse` 1.81 → 0.040 rad。
   - 连带删除：`_QC_MODE` / `--qc`（其判据 `flip_frac` 随逐像素翻转一起消失）。改为在
     `median|J_phi−φ0| > 0.5rad` 时打一条**非阻断** `[WARN]`：这是逐像素翻转被删后唯一还能暴露
     "参考相位不跟随径向斜坡"的信号。
2. **删除 `inpaint` 分支**：只服务 `build_init_field` 时代的大尺度像素级历史 `d_init`，该历史初场已不存在；
   且它的两次 `blur`（σ=16 + `base_sigma`）会破坏 `|d|<T/2` 的可折叠性保证。`--base_mode` 现为
   `radial|zero|polyfit`，`else` 分支改为 `ValueError`（不再静默落到某个分支）。
3. **删除 `base_sigma`**：仅 `inpaint` 使用，随 ② 一并移除（`run_sample` 签名 + CLI + 位置调用点）。
4. **删除 `hints`**：死参数——在本文件里只往 `color_src` 拼一行日志字符串，从未参与任何计算。
   不"补全"它的理由：论文忠实路径是 Stage 2 从观测面自身重建颜色；把它补成真正的外部覆盖
   会重新打开跨面泄漏入口（`color_hints.py` 的协议隔离初衷就是堵这个）。
5. **`--no-fig` 接进批量入口**：`_mpl_usable()` 的子进程探测**保留**（`import matplotlib` 成功但
   `imshow/savefig` 硬崩溃 EXIT=127 无 traceback，`try/except` 抓不到，只能靠子进程隔离），
   但 `main.py` 现在默认向 phase_c 传 `--no-fig`（探测在子进程启动前就短路），需要 `_polish.png`
   时加 `main.py --figs`；`run_polish_render.sh` 已带 `--figs`，产物不变。

**验证**：`_diag/test_phase_c_cleanup.py` 全 PASS（A1 干净斜坡原样通过 / A2 半环找回 / A3 符号纠正
in=1.569→out=0.000 rad / A4 半环阶跃不被逐像素"修好"；B1 三条 base_mode 跑通且 `init_rmse=0.040` /
B2 `inpaint` 抛 `ValueError` / B3 三个已删参数被 argparse 拒绝）。

**重跑前动作**：`rm -f c_out/*_polished.npz c_out/*_color.npz` 后重跑 phase 3（本改动会改变 `init_rmse`
与颜色重建结果，旧产物不可与新代码混用）。

## 2026-11-03 (4) — Stage 2 颜色重建：五步显式化 + 连续 LUT + 重建图落盘

**背景**：`reconstruct_color` 逻辑正确但两处不足：① LUT 查询是**硬分箱**（`c[k, floor(q*n_t)]`），
在重建图上留下 n_t 级条带，且与论文 `c_k(q_r)` 的"连续一维函数"表述不一致；② 重建图只在
`_polish.png` 四联图里出现，而批量默认 `--no-fig` 后**重建图根本不落盘**。

**改动**（`phase_c.py`）：

1. `reconstruct_color` 的 docstring/代码按 (1)-(5) 显式标号，五步与函数的对应关系固定成契约：
   (1) `r=(s_grid+d)/T`（入口 `d.detach()`，本阶段绝不对 d 反传）；(2) `k=floor(r)`、`q_r=r-k`；
   (3) `lookup()` 在相邻控制点间**线性插值**（控制点 j 位于 `q=(j+0.5)/n_t`，边界 `clamp` 到端点，
   故 q_r=0/1 精确取端点值）；(4) `mse + smooth_w*(环内+跨环)` → `backward()` → `Adam.step()` 只更新 `c`；
   (5) 相位循环损失在 `polish()`（`model_phi=2π·frac((s+d)/T)` 与 `J_phi` 的 `wrap` 圆相位差 MSE），
   本阶段刻意不含——论文 Sec 3.6 的两阶段分离是硬要求。
2. 新增 `save_recon_png(path, render)`：**只用 PIL** 写 8-bit 灰度 PNG，不经过 matplotlib，因此
   `--no-fig`（批量默认）下也产出；`run_sample` 在 Stage 2 之后无条件调用，写
   `c_out/<NAME>_recon.png` 并打印 `尺寸 + LUT 形状`。
3. `_polish.png`（四联调试图）语义不变，仍只在 `--figs`/交互式时生成；两者互不依赖。

**验证**：`_diag/test_phase_c_cleanup.py` 新增 D 段（D1 `d.grad is None`；D2 重建自洽 mse=4.9e-07；
D3 `c_lut` 行=环号 `(8,48)`；D4 t*=0.60 对 planted 0.6；D5 PNG 尺寸/mode=L；D6 像素与 `color_render`
差 0），全 23 项 PASS。`phase_c.py --synth` Gate 2a PASS、Gate 2b PASS（插值后 t*=0.67，原硬分箱 0.62，
更贴近 planted 0.65）。

**重跑前动作**：`rm -f c_out/*_polished.npz c_out/*_color.npz` 后重跑 phase 3。

## 2026-11-03 (5) — 相位定义归位 + 三项死实现/死开关删除

### 一、相位定义：`P'=P*K` 必须是**卷积**，且不再有任何偏移

`_diag/test_phase_definition.py` 实测（本地 CPU）：

| 检查 | 相关（旧） | 卷积（现） |
| --- | --- | --- |
| `I(u)=cos(2πfu+φ0)` 的响应相位 | `I_φ = -φ0`（共轭，误差 π） | `I_φ = +φ0`（误差 ≤0.03 rad） |
| `I_φ=+π/2` 处亮度 | 正→**正**向过零（错极性） | **负向**过零 ✔ 论文原话 |

根因：`_batched_corr_t` 把核翻转 180° 做互相关。`K_re=cos` 偶对称不受影响，但 `K_im=sin`
是奇函数 → 翻转等于取负 → 复数响应共轭。改为卷积（核不翻转，`_batched_conv_t`）后，
`I_φ=arctan2(I_im,I_re)` 字面等于论文式(1)-(4)。

同时删除 `PHASE_OFFSET=-π/2`（它把"暗线中心 φ=π"平移成 π/2，再令 target=+π/2，两个错误互相
抵消，实际追踪的是晚材带中心）。`npz` 字段 `phase_offset` → `phase_def="paper_raw"`；
`eval_table1/render_figs` 对旧 npz 改为打印 WARN（层级差 π/2，须重跑）。

### 二、真实数据实测（H18D，748×750，T=28.2px，11 条人工标注线）

`_diag/probe_phase_contours.py`（旧 npz 经 `phi_new=-(phi_old+π/2)` 换算，等值线集合不变）：

| 层级 | 标注线相位读数 中位\|Δ\| | ±0.4rad 内环比例 | 等值线<J> | <\|∇J\|> |
| --- | --- | --- | --- | --- |
| **+π/2（论文负零交叉）** | 1.461 rad | 0 % | 0.694 | **0.0125** |
| −π/2 | 1.681 rad | 0 % | 0.695 | **0.0128** |
| π（暗线中心 / 旧 target） | **0.293 rad** | **73 %** | **0.672**(最暗) | 0.0122 |
| 0（亮线中心） | 2.848 rad | 0 % | **0.713**(最亮) | 0.0105 |

结论：**本数据集的人工标注压在晚材带中心（φ=π）**，而不是 Gabor 信号的过零点；
两个零交叉都在早材中部，距标注约 T/4（1.46 rad ≈ 6.5px）。物理自检同时确认相位语义
正确：亮中心 J 最大、暗中心 J 最小、±π/2 处 |∇J| 最大。

下游 Table-1（同一相位场只换 target，`_diag/eval_target_levels.py`）：

| target | curves | sen | prec | F1 |
| --- | --- | --- | --- | --- |
| π（旧行为） | 73 | 0.364 | 0.288 | 0.321 |
| **+π/2（论文）** | 116 | 0.273 | **0.379** | **0.317** |
| −π/2 | 100 | 0.091 | 0.330 | 0.143 |
| 0 | 158 | 0.091 | 0.297 | 0.139 |

即：修正后 ann-F1 与旧行为**打平**（0.317 vs 0.321），但精度更高、召回更低；两个零交叉
之间差异显著（0.317 vs 0.143），说明"选 +π/2（负零交叉）而非 −π/2"这一步是实质性的。
新增 `--ring-target RAD`：要对齐旧标注可传 `--ring-target 3.14159`。

### 三、删除

- `orientation_from_gradient`（论文**字面**梯度平均法，早已不被调用）与 `ORIENT_BOX`。
- `_radial_profiles_cpu`（逐 patch 频率的 CPU 参考路径）：`estimate_patch_freq_field` 的
  CPU 分支改为 `NotImplementedError`，与 `curved_gabor_accumulate` 的 GPU-only 语义一致。
- `_batched_corr`（numpy 版相关）：GPU 路径用 `_batched_conv_t`，numpy 版无调用者。
- `--paper-target`（`default=True` 的死开关）：连同其 `if` 包装一起删除，检测块回缩进。

### 四、顺手修掉的阻塞 bug

`walk_rings` 的函数体在更早的一次拼接中被**截断**（`trace()`/行走循环/`return` 整段丢失，
函数隐式返回 None，`detect_rings` 解包即崩）。已从 `detect_init.py.bak_walkonly_20261103_152710`
恢复，并对全文件做函数级行数比对，确认只有预期差异。

**重跑前动作**：`rm -f init_fields/*_init.npz` 后重跑 detect（J_phi 定义已变）。

---
## 2026-11-04 颜色重建与原图对齐 + 相位响应图落盘

### 1）颜色重建与原图一致（phase_c.py / Stage 2）
- 原 `recon_final = color_render + (J - blur(J))` 会把【整张模型误差】当低频基底加回，
  实测 MSE 0.00114 -> 0.00409（过冲）。
- 修正为论文式细节回填：**recon = blur(color_render) + (J - blur(J))** —— 以【模型自身
  低通】为基底，再叠加【原图高频残差】。H03F 实测 MSE 0.00114 -> **0.00031**，
  std 0.036 / 动态范围 [0.101, 0.986]，与原图（std 0.043 / [0.082, 0.984]）吻合。
- 既保留模型修正后的环几何，又还原原木真实局纹/节疤/对比度。`color_render` 仍原样
  写入 `<NAME>_color.npz`（per-ring LUT）供 Table-3 / 指标，不受影响。
- `frontal pixel_mse` 现用回填后的 `recon_final` 计算，数值与原图一致（约 0.0003）。

### 2）相位响应图在 bash 中落盘（run_pipeline.sh）
- `run_pipeline.sh` 末尾新增 `render_figs.py` 调用（每面调一次），产出：
  - `<OUT>/figs/<NAME>_gabor_phase.png` —— Gabor 相位响应图（论文风格色条 + 虚线环边界）；
  - `<OUT>/figs/<NAME>_detected_rings.png` —— 年轮检测曲线叠加在彩色照片上。
- 抛光四联图 `_polish.png` 由 `phase_c` 在 `--figs` 下生成（`run_face` 已传 `--figs`）。
- 远程实测：H03F 两张图均正常生成（gabor_phase 486KB / detected_rings 943KB）。
- `render_figs.py` 复用 `detect_init.deliver_rings_rescue`，渲染图 == 检测器真实输出 == 评分掩码。

### 3）曲线级桥接修复（detect_init.py / merge_fragments）
- **根因（致命 bug）**：`merge_fragments` 的内层生长循环结束后从未把累积好的曲线
  `a` 写进 `out`，导致每次外层 while 收尾 `cur = out` 都拿到空列表——**任何输入
  （含单片段）都返回空**，上游 `finalize_curves` 因此交付 0 条年轮。已补 `out.append(a)`。
- **距离门语义纠正（选项2 / fade）**：旧 `base_dist` 在 fade 模式下被错设为 `MERGE_DIST_BASE`(8px)，
  使 8~40px 的真实同环缺口根本不会被 `hit`。改为 fade 以 `FADE_DIST`(40px) 为命中上限，
  命中后再按 `d > MERGE_DIST_BASE` 决定是否叠加走廊守卫（防跨环），与论文"方向场判据
  + 放宽距离、不整体替换为形态学闭运算"的要求一致。`dist` 形参补默认值（fade 不用它）。
- **单测 `_diag/test_bridge.py` 重新设计对照（300×300 隔离分区）**：对比 baseline（纯距离8、
  无方向门）/ relax（距离15+方向门）/ fade（距离40+方向门+走廊守卫）。结论：
  - baseline: TP=1 FN=2 FP=3 F1=0.286（方向门关闭，第三人端点把跨环串起来误合）；
  - relax   : TP=2 FN=1 FP=1 F1=0.667（漏合 20px 同环缺口；直接合 D0–E0 跨环）；
  - **fade    : TP=3 FN=0 FP=0 F1=1.000**（补齐 20px 缺口召回；走廊守卫挡住 D0–E0 跨环）。
  - 朝向场驱动路径与曲线几何回退路径逐位一致（consistency=True）。
  - 断言全过：`fade ≥ relax ≥ baseline` 且 `fade` 无跨环误连。
- 关键认知：走廊守卫只能挡"两拼接点连线恰有第三人端点"的情形；对"纯相邻平行、中间
  空着"的同心环歧义无能为力——那是木材纹理的天然歧义，须靠距离门上限兜底，不应计入
  fade 的失败。场景已据此隔离，对比干净。

**重跑前动作**：桥接改动只影响 `finalize_curves` 交付的曲线（掩码由逐点标记生成，拼接
伪影不进评分掩码），按常规 `rm -f init_fields/*_init.npz` 后重 detect 即可。

### 4）收敛为唯一 fade + walk_rings 每环去重 + coh/period_lo 透传（2026-11-04 第二波）

#### (a) 删除 baseline / relax 冗余方案，只留 fade
- 论文 §3.3 方向场判据 + 放宽距离 + 走廊守卫是唯一桥接策略；移除 `MERGE_DIST_RELAX`、
  `BRIDGE_MODE` 常量与 `merge_fragments` 的 `bridge_mode`/`dist` 分支、`finalize_curves`
  的 `bridge_mode` 参数。`merge_fragments` 现：命中上限恒为 `FADE_DIST`(40px)，任何拼接
  先过 `_continuation_ok` 方向门，`d>MERGE_DIST_BASE`(8px) 的大间距桥接额外叠走廊守卫。
- `_diag/test_bridge.py` 改为 fade-only 回归（删 baseline/relax 对比运行），仍校验
  TP=3/FN=0/FP=0 与"朝向场路径==几何回退路径"。结论：消融对比已证明 fade 在召回（补齐
  20px 同环缺口）与精度（走廊守卫挡 D0–E0 跨环）上最优，故只留 fade。

#### (b) walk_rings 环级占用去重（每环只走一次）
- 新增全局 `occupied` 掩码：遍历前检查种子像素是否已占用，已占用则跳过（落在已走环上）；
  成功产出的环栅格化其像素并 3×3 膨胀标记占用。严格兑现论文假设"种子在任意点出发、
  每条环仅被任意种子单向遍历一次"，避免同环被多条网格种子重复计数/重复访问。
- 与 2026-11-03 删掉的"occ 走廊种子去重"不同：此处只做环级去重，不做曲线间闭运算；方向
  场判据保持不变。注：真实木图环能被完整闭合追踪，故全环重复被有效去重；完美圆等合成
  边界因行走器未闭合仅产生局部弧段（行走器鲁棒性，非去重失效）。

#### (c) coh 透传，消除 st_orientation 重复计算
- `detect_rings` 用 `st_orientation(phi, return_coh=True)` 一次拿到 (cos, sin, coh)：
  cos/sin 交 `resolve_sign`（保持 (cos,sin)->(cos,sin) 签名不变，分开处理），coh 单独
  下传 `walk_rings`（`coh` 非 None 时跳过自身重算）。`main` 复用已有 `st_orientation(phi)`
  调用顺带取 coh，经 `deliver_rings_rescue` 透传。`detect_rings` 加 `**_compat` 吞掉
  method/sigma/level/conf_pctl（修复此前签名缺失导致默认交付链会崩的隐患）。

#### (d) seed_grid 自适应（细环不漏检）
- `walk_rings` 增 `period_lo` 参数：`seed_grid = min(12, int(period_lo // 2))`
  （T=12→6，仅 T<24 才比默认 12 更密），解决 `seed_grid=12` 对 T<12px 细环漏种子、
  T<15px 整条漏检。`period_lo` 由 `main` 取 period_field 的 p05（最小环宽 T）经
  `deliver_rings_rescue`→`detect_rings` 透传。

**校验**：`py_compile` 通过；`_diag/test_bridge.py` fade-only 全过；合成环 `walk_rings`
  在 period_lo=None/10/50 下均无崩溃，自适应 seed_grid 生效。
**重跑前动作**：常规 `rm -f init_fields/*_init.npz` 后重 detect（coh/去重/seed_grid 改动
  仅影响检测产出曲线，评分掩码由逐点标记生成，拼接伪影不进掩码）。

## 2026-11-04 (e) 走廊守卫升级：曲线穿过检测 + 向量化距离 + 显式 others 语义

**背景**：旧走廊守卫只检查"其他曲线的**端点**是否落在 pa↔pb 连线的半宽带内"。跨环曲线
常从接缝中间**横向穿过**、两端都远在带外，端点检查完全看不见——这是最典型的跨环误连
漏网情形。

**改动**（`detect_init.py`）
- 新增 `_polyline_crosses_segment(curve, pa, pb)`：折线（每一条边）与接缝线段的
  线段-线段相交检测，全套向量化（`0<=t,u<=1` 即相交，平行边跳过）。其他曲线横切接缝
  = 最强的跨环信号（同环两半只会"对着接近"，不会有人横切过去）。
- `_seg_point_dist` 改为**向量化**：`p` 支持 `(2,)` 标量入（返回 float，与原实现逐位
  一致）与 `(N,2)` 批量入（返回 `(N,)`）。实现刻意用逐元素乘加而非 `@`——本机
  numpy 2.5.2 在 `(N,2)@(2,)` 上会原生崩溃（无 traceback），逐元素写法等价且更快。
  最坏情形（12000 点、无提前返回）实测 60.9 ms → 1.47 ms（约 41×）。
- `_corridor_clear(pa, pb, others, band, d=None, full_dist=CORRIDOR_FULL_DIST)`：
  * **others 显式语义**：严格不包含 pa/pb 所在的曲线（不含 a 及其已并入的片段、不含 b
    本身），由 `merge_fragments` 用 `used`/`j` 双重排除保证；否则自身端点必然落入带内、
    守卫恒 False。
  * **距离分档**：任何 d 先批量查所有 other 曲线的两个端点（提速）；`d > 20px`
    (`CORRIDOR_FULL_DIST`) 升级为遍历全部点 + 启用穿过检测（保精度）。
    `d<=20px` 行为与旧实现逐位一致，仅 d>20px 变得更严格——既有接口与行为不变。
- 新增常量 `CORRIDOR_FULL_DIST = 20.0`；`merge_fragments` 调用点改为透传 `d=d`，
  并在注释里写明 others 的构造语义。

**校验**：`_diag/test_bridge.py` 新增 helper 单测（向量化==逐点 1e-12、穿过检测四种
  情形、距离分档近/远）与场景 (D) 组（I0/I1 跨环平行 d=22px，中间为 2 点弦 J 横切接缝、
  两端距带 28px）。结果：TP=3/FN=0/FP=0/F1=1.0，朝向场路径==几何回退路径。
  消融：关掉穿过检测 → FP=1（I0–I1 被误合），证明该检测是载荷项。

**已知取舍**：`d>20px` 的同环真实缺口若恰有邻环曲线横切其弦（髓心附近环收敛时可能），
会被判为跨环而漏合。这是"宁严勿松"的代价，且只作用于 20px 以上的大间距桥接。

## 2026-11-04 (f) 修复 RING_PERIOD_LO / RING_PERIOD_HI 未定义（运行时 NameError）
- 现象：远程 detect_init 报 `name 'RING_PERIOD_LO' is not defined`（H03A/B/C 全 rc=1）。
- 根因：常量被某次编辑误删，却在 424/428(`estimate_patch_freq_field` 周期裁剪与兜底)、
  1738(`freqs_field = 1/np.clip(period_field, RING_PERIOD_LO, RING_PERIOD_HI)`) 处仍被引用。
- 取值依据：注释(128-133)与 argparse(line 1620 `period_lo=12–120px`)一致——下限 12px
  （2026-11-03 由 22 下调以放行近髓心 15–20px 环、截止 <12px 机加工纹理），上限 120px
  （滤除低频光照）。已补 `RING_PERIOD_LO=12.0` / `RING_PERIOD_HI=120.0`。
- 校验：本地 + 远程均 py_compile OK；附加静态扫描确认全文件无其它"已用但未定义"的
  模块级大写常量（仅 `P` 为函数内局部变量，非缺失常量）。
- 本地与远程均已修复（远程为热补，便于立即重跑）。

## 2026-11-04 (g) 修复 Namespace 无 ring_sigma 属性（CLI 定义被误删）
- 现象：远程 `FATAL: 'Namespace' object has no attribute 'ring_sigma'`（H03A/B/C 全 rc=1；
  accumulate 已 100% 完成、相位质量 |I_im|/|I_re|=0.31~0.36 正常，与此错误无关）。
- 根因：2026-11-03 删除 iso 等值线主检测时，把 `--ring-sigma/--ring-level/--ring-conf`
  三个 argparse 定义删掉了，但 `main` 1825/1830 行仍在读取 `a.ring_sigma` 等属性。
  下游 `deliver_rings_rescue` / `detect_rings` 只是把这三个值透传给 `**_compat` 吞掉，
  **不参与任何复现逻辑**。
- 修复：在 `--ring-close` 与 `--ring-target` 之间补回三个 `type=float, default=None` 定义，
  与 `eval_table1.py` / `render_figs.py` 三方 CLI 对齐。零复现影响。
- 校验：本地 + 远程 py_compile OK；本地 `--help` 显示 3 个参数；AST 属性对齐扫描
  `a.* referenced but NOT defined = NONE`。另对全仓 11 个 .py 做同类扫描，除 4 个
  变量名复用假阳性（a.ndim/a.shape/a.set_xticks/a.astype，均为数组或 axis 方法）外无缺失。
- 本地与远程均已修复（远程热补，便于立即重跑）。

## 2026-11-04 (h) 修复 board_place_paper 尺度锚点读错字段（H03C 树心搜索失败）
- 现象：`FATAL: H03C: tree center search failed (no usable ring ladder)`；625 个候选树心
  的 ladder 级数分布 {1:439, 2:175, 3:8, 4:3}，无一满足 ≥5。
- 根因：`board_place_paper.main()` 把 npz 的 `ring_width`（**Sec 3.5 拟合后的最终 T**）
  当成"相位解缠尺度锚点"用于 `tol=0.45×T`；而 `detect_init` 内联用的是
  `ring_width_det`（`ring_width_from_phase` 的 rw）。H03C：T=80.22px→tol=36.10px，
  rw=36.78px→tol=16.55px。229 条碎片半径的相邻差最大仅 27.6px < 36.1px，且合并判据
  为 single-linkage（`v - cur[-1] <= tol`），于是全部被链式串成 1 组。
- 反证：同样 tol=36.1，仅把参考改成"组均值"即可切出 9 级、间距中位 83.5px≈T、
  viol=0、`_score_ladder=(0.183, 83.47, 1.13, 0)` —— 数据里环结构完好，是链式合并被
  过大 tol 触发。用 rw 的 tol=16.55 时 `find_tree_center` 成功（pith=(662.5,637)）。
- 修复：`board_place_paper.py` 新增读 `rw_det`，`tol` 用 `rw_det`（缺失时回退旧字段）；
  **保留 `T_det` 供 `s0 = T_det`（brute_force_scale 尺度初值）**，避免误伤。打印文案改
  为与实际锚点一致。只对齐尺度，不动论文 Sec 3.4/3.5 任何逻辑。
- 校验：本地/远程 py_compile OK；远程 `--force --dry`（不写盘）H03C 由 rc=1 变 rc=0，
  pith=(642.4,637.0)、T=78.7px、basin_max=0.071、resid_med=19.54、p50/rw=0.028。
- **风险提示**：该重算路径不含 `refine_by_phase`，会输出图内 pith≈(642,637)，而 npz 里
  现有的是相位精化后的 (4541,266)。若 `--force` 写盘将覆盖内联板位结果（幂等守卫注释
  board_place_paper.py:605-609 已警告）。修复意义是"被强制重算时不再崩"，不是"应该重算"；
  正常流程仍应去掉 `--no-skip` 让 Phase 2 skip。

## 2026-11-04 (i) 修复 run_pipeline.sh 默认强制 --no-skip（已有 npz 仍重新 detect）
- 现象：`init_fields/` 里已有 sane 的 `*_init.npz`，每次运行仍重新跑完整 Gabor
  accumulate（每面约 3.5–4.5 分钟）。
- 根因：`run_face()` 用 `${NO_SKIP:+"--no-skip"}` 传参，而 `${var:+word}` 判的是
  **变量非空**而非非零；脚本默认 `NO_SKIP=0` 中字符串 "0" 非空 → **恒展开成
  `--no-skip`**。于是 `main.py:96` 的 `not args.no_skip` 恒 False，`_init_sane()`
  缓存判定被完全绕过；`phase_board` 也收到 --no-skip 并转成 --force 重算板位。
- 证据：远程 ps 显示所有 `python main.py ... --no-skip ...`，而父脚本命令行无
  `--no-skip`、进程环境无 NO_SKIP 变量、脚本默认 NO_SKIP=0。实测 `_init_sane()`
  对现存 2 个 npz 均 True（健康判定本身没问题）。
- 放大效应：Phase 2 失败 → run_pipeline.sh:230-231 重试**同一窗口**（i 不推进），
  配合 --no-skip 使 accumulate 反复出现；启动时 `: > "$OUT/_pipeline_timing.txt"`
  又清空计时记录，看不到 cached 痕迹。
- 修复：`run_face()` 改显式数值判断 `if [ "${NO_SKIP:-0}" -eq 1 ]; then
  skip_arg=(--no-skip); fi`，命令用 `"${skip_arg[@]}"`。仅改参数构造，不动流程。
- 校验：本地/远程 `bash -n` OK、CR=0；实测 DEFAULT 不带 --no-skip、EXPLICIT 带；
  真实 `main.phase_detect('H03A')` 打印 `init exists & sane -> skip detect`、`rc=0`。
- 注意：修复前已启动的 launcher（旧函数已载入内存）不受影响；H03C_init.npz 于
  16:36 被删除，C/D/E/F 因文件不存在仍会正常 detect。`run_polish_render.sh:94`
  有同类 `${NO_SKIP:+...}` 写法（被 if 包裹，影响有限），未改。

## 2026-11-04 (j) 补齐相位响应图/年轮检测图纳入结果 + bash 开关逻辑统一
- 诊断：`render_figs.py` 本身可正常生成两张图（实测 rc=0、560KB/515KB）。真正原因是
  (a) `run_pipeline.sh` wave 失败时 `exit 6` 在末尾渲染循环之前退出，渲染阶段从未执行；
  (b) 两张图只写到 `$OUT/figs` 子目录，而 `_polish.png`/`_recon.png` 等已有产物在
  `$OUT` 根目录，故结果目录里看不到它们。
- **bash（沿用 11-04 (i) 的数值判断逻辑）**
  * `run_polish_render.sh`：状态显示 `${NO_SKIP:+off}${NO_SKIP:-on}` 与 FULL 分支的
    `${NO_SKIP:+"--no-skip"}` 均改为 `[ "${NO_SKIP:-0}" -eq 1 ]` + `skip_arg` 数组；
    默认 0 不再误报 off / 误带 --no-skip。分支逻辑、`--figdir` 与渲染调用位置保持不变。
  * `run_test.sh` 无 `:+` 写法（`SKIP_FLAG` 显式赋值、报告阶段刻意默认重算），未改；
    `run_eval.sh` / `run_h18_faces.sh` 的 `--force` 属 detect_init 参数，未改。
- **render_figs.py**：新增可选 `--extra-outdir`（默认 None），两张图保存后校验
  存在且非空，并额外 `copy2` 一份到该目录；打印 `2 figures ready` 清单。
  **不传该参数时输出位置、文件名与原有渲染逐位一致**，phase_c 的已有图不受影响。
- **run_pipeline.sh**：wave 失败 5 次由 `exit 6` 改为 `PIPELINE_FAILED=1; break`，
  让末尾渲染阶段仍为已完成面出图；`select_block` 仍只在成功时执行；末尾渲染循环
  加 `--extra-outdir "$OUT"`；渲染后仍以 rc=6 退出（失败语义不变）。
- 校验：py_compile / bash -n / CR=0 全过；默认模式 2 图、镜像模式 4 文件且 md5 完全一致；
  数值判断 NO_SKIP=0→[]、1→[--no-skip]；真实 `val_out/` 对 H03A–F 六个面各产出
  `<NAME>_gabor_phase.png` + `<NAME>_detected_rings.png`，分别在 `val_out/figs/` 与
  `val_out/`；已有 `_polish.png`/`_recon.png`/`*_polished.npz`/`*_color.npz`
  md5 前后 diff 为空（未受影响）。

## 2026-11-04 (k) 移除「输入照片高频残差回填」，恢复纯模型渲染（论文忠实性）

**论文核查结论：论文没有把输入照片高频残差原样搬回渲染图的动作。** 依据（Nindel 2023，
本地 `_diag/paper_full.txt` / `paper_extract.txt`）：
- Eq.6/7（413–425 行）：`E(J,I)`、`I = R(T, sr, d, c)` —— 渲染图 I **只由**板位、环尺度、
  形变场、颜色图决定；J 仅作为优化目标出现，不是 I 的像素来源。
- Eq.8（469–472 行）：`E=(J_φ − I_φ)²`，相位损失；Sec 3.6（434–445 行）明确**反对**
  per-pixel/feature appearance matching（会让形变场变成表面颜色的代理、丧失解剖意义），
  改用相位损失 + 两阶段分离。
- Sec 2.1（185–186 行）：颜色图只描述 "coarse-level variations as a function of ring growth
  time"；Figure 3（169–170 行）：最终渲染用拟合参数与模型作用于任意 3D mesh。
- Sec 3（289–295 行）三阶段：板位/初始形变 → 相位抛光 → 计算颜色图，**没有第四步残差回搬**。
- Figure 8（604–605 行）第 3 行 "frontal view of fit model (diffuse reflectance only)" 即纯模型渲染。
- **六面反演**：Figure 3/5 的 solid texture 是**同一个 3D 体积**，任意面（cube 六面）由同一组
  (T, sr, d, c) 渲染。旧回填是逐面用各自 J 做的，等于给每个面贴自己的照片纹理，无法由
  同一 3D 函数生成，直接破坏体纹理反演的跨面一致性。

**改动**（`phase_c.py`）
- 删除 `recon_final = clip(blur(color_render) + (J − blur(J)), 0, 1)` 及其 4 行 GPU blur 计算；
  改为 `model_render = clip(color_render, 0, 1)`。`_recon.png` 与四联图第 2 面板现在都是
  **纯模型输出**，与 `*_color.npz` 的 `color_render`、Table-3 消费的口径三者完全一致。
- 四联图标题 `render from d_opt` → `fit model render`；日志 `frontal pixel_mse` 标注
  "model render vs J, reference only"，明确它不是拟合目标/质量指标。
- 新增 `save_polish_figure(out_dir, name, J, rend, shells, d_np)`：把原内联绘图段抽成函数，
  **生产路径与重绘路径共用**，保证两张展示图口径永远一致（避免将来再次分叉）。
- 新增 `redraw_from_npz()` 与 CLI `--redraw-only`：只从已有 `*_color.npz` / `*_polished.npz`
  重绘两张 PNG，**不重跑优化、不改动任何 npz、不需要 GPU**。用途是修正历史批次含回填的图
  （重跑 phase_c 会让 `color_render` 有约 2e-3 的浮点差异，因此不能靠重跑覆盖）。
- `blur()` 保留：仍被 `jsmooth` 的复数域相位平滑（627/628 行）使用，未被误删。

**校验**
- 真实运行 `phase_c.py --samples H01C ... --out /tmp/pc_verify`：rc=0，日志
  `[pure model render]`、`frontal pixel_mse(...)=0.00083`（不再是 0.0001），
  `_recon.png` 305KB→83KB（高频噪声消失）。
- `py_compile` 本地/远程 OK；`_diag/test_phase_c_cleanup.py` PASS（D6「PNG 像素与
  color_render 一致」现在与生产口径统一）；`--redraw-only` 与生产路径产出的 PNG 大小逐位相同。
- 批量重绘远程 `eval_out/` 12 个面（H01 A–F、H11 A–F）：rc=0，全部 `npz untouched`；
  所有 `*_color.npz` / `*_polished.npz` 的 md5 前后 diff 为空。
- 数值验收 12/12：`_recon.png` 与 `clip(color_render)` 的 max|diff|=0.001961（=8bit 量化半档）；
  与旧回填公式 `clip(blur(cr)+(J−blur(J)))` 的 RMSE 0.026–0.047；`(png−J)` 的高频能量
  0.0007–0.0022 全部非零（回填图该量应≈0）。新图视觉上明显更平滑，不复制原图细节。
- 各面 `mse(model,J)` 现为 0.00083–0.01159（真实模型误差），H01C 由虚低的 0.000087 变为 0.000835。

**已知边界（非本次引入）**：当前流水线仍是**逐面独立拟合**（每个 `*_init.npz` 有自己的
pith / ring_w / d，颜色 LUT 也逐面拟合），尚未把六面统一到同一个 3D 体积参数。移除回填
消除了"逐面贴照片纹理"这一致命违背，但真正的「单张照片 → 共享 3D 体积 → 渲染六面」仍
需跨面参数共享的架构改动，可另开一轮。

## 2026-11-05 (a) 体积渲染验证 + 论文三点核查（新增 volume_validate.py）

**用户更正（已采纳）**：论文是【单照片 -> 一个 3D 体积 -> 渲染回该视角 ≈ 原图】，
**没有六面联合优化**；六面照片只是数据集给的多个观测/评估样例。11-04 (k) 结尾把
"六面共享 3D 体积参数"列为待办的说法作废。

**论文核查结论（逐条）**
1. Sec 3.5 Eq.5 `q' = q + m_r(q)r̂ + m_t(q)t̂`；原文 "As the initial guess ... map
   this displacement to **radial distortions m_r(q)r̂** ... **Tangential distortions
   m_t(q) are not used here** due to the ambiguity ... when only observing a planar
   projection"。代码符合：`board_place_paper.build_field` 只返回标量径向 `d`；
   `phase_c.py` 顶部写明 radial-only；`s_grid = hypot(x-pith_x, y-pith_y)`，
   `I_phi = 2π·frac((s+d)/T)`，全程无切向分量。
2. Eq.6/7 `E(J,I)`、`I = R(T,sr,d,c)` 是论文的【通用可微渲染框架】，但
   **Sec 3.6 的最终实现明确绕过了完整渲染**：原文 "the phase information can be
   directly obtained: rendering the fractional part of the radial coordinate ...
   multiplied by 2π circumvents this bottleneck. The phase response of the curved
   Gabor filter calculated from the input image earlier then serves as the
   optimization target." 代码 `polish()` 的解析 `model_phi` + `J_phi` 正是这一句。
   **诚实结论**：生产链路里没有显式 RGB 渲染器 R，也没有把结果装配成可被任意切面
   查询的 3D 体积；d 只是观测面上的 2D 场。这是"忠实于论文最终方法"与"缺少体积
   验证环节"的区别，不是算法错误。
3. 优化媒介确为相位而非像素（Eq.8）；颜色图 c 只在 Stage 2 参与，不进 Eq.8
   （two-stage separation，Sec 3.6）。符合。
4. Sec 4.2 / Fig 6 的体积渲染（1.8mm veneer 背光、latewood 密度异质）此前**缺失**：
   项目里只有 2D 的 `latewood` 二值图；`render_oblique.py` 源码已遗失（仅剩 .pyc）。

**新增 `volume_validate.py`**（本地 + 远程，md5 `7993fddb…` 一致，CR=0）
- 把拟合量 (d_init / d_opt, c_lut, transitions, pith, T) 装配成**一个** 3D solid
  texture：`rho(x,y,t) = s(x,y) + t`（radial，tangential-cut 局部线性化）对照
  `rho = s(x,y)`（错误 extrusion）；z=0 切片与 phase_c 的 s_grid 逐像素相同。
- 四项验证：① 渲染回观测视角的闭环；② 背光体积积分（Beer-Lambert + 单次散射，
  论文 μ_t 早材 6.5/mm、晚材 16/mm、1.8mm）；③ 同一体积的未见倾斜切面；
  ④ 几何合理性 + CT 无配准统计 + 尺度敏感性。
- 纯 numpy/PIL，不依赖 GPU/matplotlib；`--selftest` 用真实 npz 驱动生产类，
  校验 LUT 查询、深度推进、extrude 退化、体积积分==解析解、环距测量、倾斜差异。
- **所有验证假设显式写入 JSON**：px→mm 尺度 (ring_mm/T)、单次散射 albedo、
  depth→rho 线性化、显示 gamma；物理量（tau / L_out）原值保留。

**结果（远程 `eval_out/volume/`，H01C / H11C）**
- 严格闭环：3D 体积 z=0 与 `color_render` 的 mean|diff| = 3e-6 / 0，p99 = 1.6e-5 / 1e-6
  （max 0.004/0.010 仅来自极少数 q≈0/1 环号边界的 float32/64 取整）。
- 相位一致性（按 Sec 3.6/4.3 做全局 sign + 半环消解后）：H01C d_init 0.190 →
  d_opt **0.520**；H11C 0.071 → **0.464**。量化了"polish 让渲染回该视角更接近
  原图相位结构"，也是 d_init 与 d_opt 的物理区分。
- 背光：tau_p50 radial 22.01 / 24.52 vs extrude **恒定 28.80** —— 3D 内部结构
  沿光线穿过约 0.9 个环，把光学厚度从二值表面图案抹成连续分布，透光图更柔和。
- 几何：d_init 全部 |d| ≤ T/2、径向单调 1.000、每条光线穿 0.90 环；倾斜切面
  实测环距比 1.125 (H01C) / 0.806 (H11C)，方向与 grad(s) 耦合，**不套 1/cos 公式**。
- 光学薄交叉验证 (`--mu-scale 0.03`, tau=0.66<1, 单次散射有效)：radial vs extrude
  L_out 0.807 vs 0.731，结论不变；ring_mm∈{1,2,4} 敏感性全部 `volume_changes_image=True`。

**明确标注的局限**（JSON `limitations` 5 条）
- 论文 μ_t 下 1.8mm 的 tau≈22–29 ≫ 1，**单次散射/Beer-Lambert 已失效**；PNG 是
  内部结构调制光学厚度的**定性图**（gamma 1/2.2 显示），不是定量透光亮度预测。
- CT 无可靠配准，只比较统计分布（主梯度轴=2、周期峰未检出），不做像素级打分。
- Table-3 斜切面 DISTS/VGG-SWD2 仍被 cut-plane orientation 缺失阻塞（见
  measure_table3.py），本脚本**不声称**完成该指标。

## 2026-11-05 (b) 远程路径硬规则落地 + volume_validate.py 论文偏离复核

**新增规则（用户 2026-11-05）**：只允许在 `/home/gast/pjj` 下操作，**禁止 `/tmp`**；
`pjj_work` 下新建目录**不要叫 `_diag`**（用 `verify/` 等语义名），历史 `pjj_work/_diag`
保留不动。本地临时文件放 `D:/data/texture/_diag/`。已写入用户级与项目级 MEMORY.md。

**代码改动**
- `phase_c.py`：matplotlib 可用性探针的 `tempfile.mkstemp`（默认落 /tmp）改为在
  `os.getcwd()` 内建 `.mpl_probe_<pid>.png`，用完即删。
- `volume_validate.py`：`--selftest` 的合成 npz 由 `tempfile.mkdtemp` 改为 cwd 内
  `_voltest_<pid>/` + finally 清理；新增 `ALLOWED_ROOT=/home/gast/pjj` 与
  `assert_allowed_paths()`，对**原始 POSIX 路径 + abspath** 双重检查，main 开头校验
  cwd 与 `--init/--color/--out/--ct`，命中 /tmp 或 root 外绝对路径直接 RuntimeError。
- `_diag/test_phase_c_cleanup.py`（仅本地诊断）：scratch 改为 `_diag/_scratch/`，
  运行前清空、成功即清理，不再用 mkdtemp。

**校验**：本地/远程 py_compile OK；`--selftest` PASS（两侧）；`test_phase_c_cleanup`
PASS；守卫对 `/tmp/foo`、`/var/tmp/x` 均 BLOCKED，对 `pjj_work/verify`、项目内相对
路径 ALLOW；远程 `--out /tmp/forbidden` 被拒（rc=1，未产生任何文件）；真实 H01C
`--out /home/gast/pjj/pjj_work/verify --size 200 --layers 24` rc=0，产出 3 图 + JSON；
项目内无 `_voltest_*` / `.mpl_probe_*` / `.tmp` 残留。三文件原子 tmp+mv 同步，
md5 两侧一致。本轮误建的 `Automatic_inference/_diag/` 已撤销（仅含刚同步的测试文件），
远程不再放该诊断脚本。

**论文复核更正**：Fig 6 **确实**有 "a simple extrusion of the surface ring pattern
into the depth of the volume" 对照（paper_extract 575-580），脚本的 extrusion 对照
**符合**论文；µ_t 早材 6.5 / 晚材 16 mm⁻¹、1.8mm veneer 也符合 Sec 4.2。
真正的偏离在以下三类（详细清单见会话结论）：
1. 体积构造：论文 = 围绕虚拟树的无限 3D 圆柱纹理（Fig 5）+ 3D 板位姿态（Sec 3.4）
   + 3D 形变场 m_r/m_t（Eq.5）；脚本 = 观测面 2D `s(x,y)` + 标量深度 t 的局部线性
   `rho=s+t`，m 沿深度恒定、m_t 全程 0、无板位姿态/木纹轴参数；树轴与板法线都被
   记为 Z，几何解释不自洽；深层环号超出 c_lut 行数被 clip 饱和。
2. 辐射传输：论文 = IAD 拟合密度 + Elek Eq.4 得波长相关/异质 albedo + spherical
   light + 参与介质多次散射；脚本 = 常数 a=0.85、平行背光、单次散射解析式
   `exp(-τ)(1+aτ)`（τ≈22–29 时失效）、事后染色 + gamma/p99.5 归一化，颜色与光学解耦。
3. 验证逻辑：闭环 z=0 与 color_render 共用同一批量，是恒真自证；相位一致性在同一
   数据上既挑 sign/offset 又评分（论文用 youngest-rings-at-bottom 先验）；
   `shells_extend_along_grain` 等几何判据硬编码恒真、分箱均值掩盖局部折叠；
   倾斜切面是 2D 平面加深度偏移而非 3D 求交；CT 只做无配准统计；
   Table-3 DISTS/VGG-SWD2 仍缺失；`ring_mm=2.0` 是外部假设。

## 2026-11-05 (c) 交付链重构：亚像素曲线 + 几何栅格化，删除闭运算/骨架化/几何回退

**问题（用户指出）**
1. `merge_fragments` 的方向场长接缝与 `mask_from_curves` 的"只标记采样点、不连线"
   策略冲突：曲线连续、掩码有空洞，"曲线==渲染==掩码"自洽被破坏。
2. 交付链用 `curves_from_mask`（骨架化 + 贪心最近邻 + 整数化）重提取曲线，丢掉行走
   的亚像素精度；骨架化失败时静默回退原掩码，造成质量断崖。
3. `binary_closing` 是无差别连接，会把 corridor 守卫刚拒绝的平行异环粘回来。

**改动（detect_init.py）**
- `mask_from_curves`：改为沿相邻点以 step=0.5px 线性插值后落栅格。曲线保持亚像素
  float；掩码是它的几何栅格化像，长接缝连续表达，不再需要任何形态学操作。
- `deliver_rings_rescue`：链路改为 `detect_rings(walk) -> finalize_curves(方向场桥接
  + 边界过滤) -> mask_from_curves`。删除 `ndi.binary_closing` 与 `curves_from_mask`
  重提取；返回 `mask == mask_from_curves(curves)` 逐位自洽。`close_iters != 0` 打印
  deprecated 警告并忽略。
- 删除 `curves_from_mask`（骨架化 + 贪心 + 静默回退）与 `cKDTree`/`RING_CLOSE_MIN_PTS`。
  不再存在"骨架化失败静默降级"的路径。
- `merge_fragments`：cos_t/sin_t 缺失直接 `RuntimeError`，禁止几何切向回退（用户
  2026-11-05 明确要求）。`filter_by_extent` 只做边界/长度过滤，不改写坐标、不做回退。
- `filter_by_extent` 使用 `shape=(W,H)` 做闭区间边界过滤（合法原样、部分出界按连续
  界内段切分、完全出界丢弃、贴边保留）；新增 `legal_curves_for_board()` 排除贴边曲线，
  main 第 5 步（find_tree_center / brute_force_scale / fit_offset_profile）只用它。
  交付掩码与 npz 的 `curve_xy` 仍用完整交付曲线，非相关行为不变。

**校验**
- 本地：`test_delivery_chain.py`（亚像素/长接缝连续/无闭运算/逐位自洽/缺场报错/符号
  已删）、`test_border_filter.py`（四类边界 + 第5步输入集合 + AST 接线）、`test_bridge.py`
  （fade TP=3 FN=0 FP=0，缺方向场报错）、`smoke_ring_cleanup.py`、`test_phase_c_cleanup.py`
  全部 PASS。
- 远程真实 H01C（只读重算交付链）：206 条曲线，206/206 含亚像素坐标（平均 99.2% 点非整数），
  `mask == mask_from_curves(curves)` True；border stats 全 legal（0 edge/partial/out）；
  step5 输入 206 条且全部严格在界内。掩码 25844 -> 35805 px（连续栅格化）。
- Table-1 影响（H01 ann）：A sen 0.143 pre 0.257->0.508；B sen 0.364->0.455 pre 0.638->0.857；
  C sen 0.286->0.357 pre 0.174->0.333。自洽连续掩码使 precision 明显改善。
- 远程原子 tmp+mv 同步，md5 `8d016186...` 一致，CR=0。

## 2026-11-05 (d) volume_validate.py 重写：用板位估计的 3D 姿态，删除论文外设计

**纠正**：3D 板位姿态**确实来自 Sec 3.4 板位估计** —— npz 里的 `across`（板面内径向）/
`tangent`（木纹方向 = 树轴投影）/`pith_x,pith_y`/`ring_width`/`d_init` 就是它。旧版用
`rho=s+t` 的 2D 线性化没有用这些字段，是错的。

**改动**
- `SolidWoodVolume` 直接读 `across/tangent/pith/ring_w/d`；树轴沿 `tangent`，环壳沿木纹
  延伸；板法线朝树心深入时 `r = (s+d)/T - depth/T`（弦切板 w_c>>T 的圆柱极限），depth=0
  与 phase_c 的 `(s+d)/T` 逐位一致（H01C mean|diff|=2.6e-6）。
- 删除：`--shear`、`--mu-scale`、常数 albedo 0.85、`exp(-tau)(1+a*tau)` 单次散射解析式、
  事后 warm tint/gamma/p99.5 归一化、CT 无配准统计、ring_mm∈{1,2,4} 敏感度 sweep、
  恒真几何判据（shells_extend_along_grain/分箱单调性）、相位一致性"四组合挑最大"、
  自相关"实测环距"。
- 保留论文项：单照片->单体积、渲染回该视角、任意切面、密度 ∝ lateness、µ_t 6.5/16 mm⁻¹、
  1.8mm veneer、RGB albedo (0.805,0.578,0.359)^T（Fig 2）、fit-vs-extrusion 对照（Fig 6）。
- 透光只报 Beer-Lambert 吸收透射 `T_rgb=exp(-∫σ_t(1-α)dz)`（物理量不缩放）；对照图显示
  光学厚度 τ（按本图最大值线性显示，明确标注为结构图非亮度）。
- 明确 `not_reproduced`：多次散射/path tracing（论文用 IAD + spherical light）、BRDF/
  roughness/displacement、Table-3 oblique DISTS/SWD2。

**结果**（`pjj_work/verify_paper/`，H01C/H11C）
- depth0 闭环 mean|diff| 2.6e-6 / 2.4e-7；|d|≤T/2 = 1.000；rings/ray=0.90。
- τ_p50：H01C radial 21.92 / extrude 28.80；H11C 25.24 / 28.80。1.8mm 在论文 µ_t 下
  `T_rgb~1e-4`（几乎不透），说明要复现 Fig 6/7 的透光亮度必须做多次散射体积渲染，
  本脚本不伪造 gamma/归一化。
- τ 对照图可见：fit（radial）条纹柔和连续，extrude 条纹硬边高对比 —— 与 Fig 6 的
  latewood shell 取向解释一致。

## 2026-11-05 (e) volume_validate.py 论文一致性重审 + 消除重复实现

**任务**：(1) 逐项比对 `volume_validate.py` 与论文，删除偏离项；(2) 审查是否与前面的
复现代码重复，重复则删除并改为引用。

### (1) 论文一致性重审：删除/修正的偏离项

| 位置 | 原实现 | 问题 | 论文依据 | 现实现 |
| --- | --- | --- | --- | --- |
| `SolidWoodVolume.sample` | `wid=0.06` 自造早材→晚材平滑斜坡 | 论文密度按 lateness 取早/晚材两档，无此平滑宽度 | Sec 4.2；Fig 2 `σt=15`(lateness>0.9)/`0.5` | 严格 `late = q > t*`（与 `phase_c` 逐位同源） |
| `geometry_report` | 注释 "`Sec 3.6 requires \|d\|<=T/2`" | 阈值写错 | Sec 3.6 原文是**相位误差 < π/2** ⇒ `\|d\| < T/4` | 同时报 `\|d\|≤T/4`（论文条件）与 `≤T/2`（仓库包裹界），并注明后者只是实现界 |
| `render_view(tilt=)` + `oblique` 报告 | 人工剪切几何 `depth=tan(tilt)*(X-W/2)` + 论文没有的 `mean_abs_diff_vs_front` 指标 | 论文没有这个切面构造与指标 | Fig 6 的对比是 **fit vs 沿法向挤出**，插图是 **side-view** | 删除；改为 `side_view()` 横截面（垂直于木纹），fit 呈斜纹（壳层沿木纹）、extrude 呈竖条（壳层垂直于木纹） |
| `backlit` | `exp(-τ(1-α))` 配合常数 albedo | 用 Fig 2 的均匀 α 冒充 Sec 4.2 的异质 α | Sec 4.2：α 由 IAD(Pra11)+Elek Eq.4 导出，异质、波长相关 | 保留 τ 与 `T_abs_rgb`（逐通道吸收），但 `albedo_provenance` 字段显式标注"Fig 2 均匀常数替代 Sec 4.2 异质 α，未复现" |
| `main` | `--deform` 默认 `init` | 与 Fig 6 "derived from our fit" 相反 | Fig 6 右图 | 默认 `polished`（拟合后的模型） |
| `closure_report` | `mse_model_vs_photo` 当质量指标 | 论文明确反对 per-pixel appearance 匹配 | Sec 3.6 相位损失 Eq.8 | 删除；改为**偏移/符号不变**的相位一致性 `\|mean(exp(iΔφ))\|`（判读含义已写入 docstring：这是拟合质量，非装配质量） |
| `render_view(size=)` | 拉成正方形 | 破坏 750×735 纵横比 | — | `_grid()` 保持纵横比 |
| `SolidWoodVolume.__init__` | `pith` 静默取 color npz | 与 detect 阶段 pith 差 2 万像素却不报告 | Sec 3.4 板位需可审计 | `board_report()` 显式列出 `pith_used/pith_detect_stage` 及其距离（以图像对角线为尺度） |
| `density_map` | Fig 2 的相对 σt 与 Sec 4.2 的 /mm µt 混在同一函数 | 单位混算 | Fig 2 与 Sec 4.2 是两套约定 | 分离：`fig2` 相对密度 / `paper42` 物理 µt（后者必须显式给 `mm_per_ring`） |

**保留的论文项**：单照片→单个 3D 体积→渲染回该视角；Fig 6 的 fit-vs-extrude 对照与
side-view 插图；Sec 4.2 的 µ_t=6.5/16 mm⁻¹、1.8mm veneer、密度 ∝ lateness；
Fig 2 的 σt=15/0.5 与 RGB albedo (0.805,0.578,0.359)；Sec 3.6 的相位损失口径。

**新增显式声明**（`not_reproduced`）：多次散射/path tracing（论文 IAD + spherical light）、
IAD/Elek Eq.4 异质 α、BRDF/roughness/displacement、Table-3 oblique DISTS/SWD2、
Fig 2 体积的着色（这里只给累积密度）。

### (2) 消除重复实现（改为引用/落盘复用）

| 重复项 | 处理 |
| --- | --- |
| `volume_validate.lut_lookup` 复制 `phase_c.reconstruct_color` 的内嵌 `lookup` | `phase_c` 提取模块级 `lut_lookup_t`(torch) + `lut_lookup_np`(numpy)，两边共用；**验证提取中性**（同输入 max\|diff\|=0） |
| `volume_validate.phase_consistency` 手写相位消歧（~50 行） | `phase_c.resolve_phase_sign` 的结果**落盘**到 color npz（`J_phi_resolved`/`s_grid`/`valid_phase`），下游直接读，不再重算 |
| `volume_validate` 用 `hypot` 重建径向坐标 | 改读 phase_c 落盘的 `s_grid`，并**自动检测**拟合用的是 radial 还是 linear 模式（`phase_c` 无树心时用 across 线性坐标），3D 采样沿同一坐标扩展 |
| `volume_validate._to_u8` 复制 `phase_c.save_recon_png` 的归一化 | 注明同一口径，单图写盘统一走 `save_recon_png` |
| `save_panel`(多面板条带) | 三个模块都没有，属本脚本独有需求，保留 |

**消除重复后暴露并修掉的真实 bug**：`phase_c` 落盘的 `J_phi_resolved` 带正确的
`sign=-1`（youngest-at-bottom 判据）。此前 `volume_validate` 自行消歧时符号判据与
`phase_c` 不一致，导致 phase-consistency 只有 **0.20**；改为直接读落盘结果后
**0.99999999**。这是"重复实现导致数值走偏"的实例。

### (3) 验证

- 本地 `py_compile` 双文件 PASS；`--selftest` PASS（7 项，含新增的 s_mode 检测、
  落盘字段读取、latewood 无平滑、fit/extrude 侧视图差异、相位一致性）。
- `phase_c` 颜色重建**逐位回归**：提取 `lut_lookup` 后同输入重算，与旧产物差异
  `c_lut 2.8e-3 / color_render 2.4e-3` —— 经同进程重复跑对照证明这是
  `torch.bincount` 原子加顺序不定导致的 **GPU 非确定性**（同进程两次跑同样差
  2.827e-3），与本次提取无关（提取本身 max\|diff\|=0）。
- 远程真实 H01C（重跑 phase_c 后）：depth0 闭环 mean|diff| **2.64e-6**、
  p99 1.6e-5；phase-consistency **0.99999999**；`s_mode=radial`（判据误差
  0.0014 vs linear 20548）；`\|d\|<T/4` = 0.806。
- side-view 图实测呈现论文所述差异：fit 斜纹（壳层沿木纹）vs extrude 竖条
  （壳层垂直于木纹），与 Fig 6 文字描述一致。
- 产出（`/home/gast/pjj/pjj_work/verify/`）：`H01C_closure.png`、
  `H01C_sideview.png`、`H01C_tau_fit.png`、`H01C_volume_report.json`。
  旧版遗留的 `H01C_backlit_compare.png` / `H01C_oblique_view.png` 已删除。

**注**：`phase_c.py` 因新增落盘字段需**重跑**才能让 `volume_validate` 走新路径
（未重跑时自动回退到调用 `resolve_phase_sign`，结果等价但多一次消歧）。

## 2026-11-05 (f) 树心检测 vstack 接缝修复（插值 + viol 返回 + 伪间隙加权）
### 2026-11-06 修订：删短碎片救援（死代码）、修正插值作用注释、补"聚类漏环"惩罚

**根因**：`merge_fragments` 用 `a = np.vstack([a, b_ordered])` 把碎片按端点距离接回同环，
会在少数碎片的端点之间留下一条最长 `FADE_DIST=40px` 的直线弦——即 vstack 接缝。
2026-11-05 (c) 删除了形态学闭运算（它此前隐性地把这条弦"遮"进曲线里），接缝于是
直接暴露在曲线坐标数组中。

接缝的【真实】危害（纠正此前 (A) 的误解）：
  * 接缝是【同一条曲线内部】的弦——vstack 把两碎片接成同一数组，`curve_radii`
    本来就按"一条曲线"算一个半径，插值既不会合并也不会拆分曲线，因此【不会】改变
    `curve_radii` 的聚类 / 平均结果（此前把插值说成"修复 curve_radii 误判跨弦两簇点为同环"
    是错的，已纠正全部相关注释）。
  * 插值的真实受益方是 `_gap_consistency_from` 的【切向采样】：未插值时离散曲线从
    `c[k]` 直接跳到 `c[k+1]`，弦跨越的间隙区域一个采样点都没有，于是该函数判定
    nG<5（间隙"留白"）-> 权重=1，把接缝伪间隙当成干净的真实 pith gap；插值沿弦铺上
    采样点后，该区域才有曲线点可供切向比对，弦切向≠方向场 -> 权重->0，伪间隙才被识别。
  * 闭运算兜底消失后，接缝伪间隙（最长 40px）会直接进入环阶梯 top-3 候选，劫持树心
    选择——靠上面的切向权重 + `_score_ladder` 的 `gaps*w` 排序把它挤到垫底。

**改动**（`board_place_paper.py` + `detect_init.py` 调用点）：
1. **只读副本几何预处理** `preprocess_for_detection`：`find_tree_center` 入口对输入曲线
   做浮点（`float64`，绝不取整/吸附栅格）副本上的 `_interp_seam`（接缝插值）。
   预处理结果仅用于本次检测，**绝不回写**交付曲线。
2. **vstack 接缝判定**：相邻点欧氏间距 `> SEAM_MIN_GAP(4px)` 判为接缝；`<= SEAM_MAX_GAP(40px)`
   的"可信桥接"沿弦线性插入 `SEAM_INTERP_STEP(0.5px)` 间隔的浮点中间点（与 `mask_from_curves`
   栅格化步长一致，纯几何、不落栅格）；`> SEAM_MAX_GAP` 的不可信跳变原样保留（不造假）。
3. **viol 纳入返回**：`find_tree_center` 返回四元组 `(p, s, gap_rel, viol)`；`detect_init.py`
   据 `viol > VIOL_REJECT(0.6)` 打印低可信度告警，调用方（`--qc`）据其拒绝侥幸候选。
4. **top-3 间隙按几何一致性加权** `_gap_consistency_from`：判据="间隙【中央带】(25%~75%)
   是否有不贴合方向场的曲线穿过"。真实 pith gap 中央带天然留白（点数 <5）-> 权重 1（连续）；
   接缝伪间隙的弦跨过该区域、弦切向沿线、方向场切向垂直真实径向 -> 贴合度均值 ->0（不连续）。
   权重经 `_score_ladder` 的 `gaps * w` 排序使伪间隙掉出 top-3，并对不连续间隙额外加
   `GAP_CONT_BETA*(1-w)` 惩罚，即便侥幸进入也不会以最小 score 胜出。
   **只数中央带**（而非整段间隙）的原因：相邻真实环的曲线点会因浮点 ε 溢出到间隙边界，
   数整段会把"正常相邻环"误判为"间隙里有环"而乱惩罚；中央带只会被真正落在两环之间的
   东西填充（接缝弦 / 聚类漏掉的真实年轮）。
5. **tol 硬约束保持**：`find_tree_center` 只把调用方锚定在相位解缠 `ring_width` 上的 `tol`
   原样下传 `build_ring_ladder`，下游不重定义 / 缩放 / 偏移。

**2026-11-06 修订内容**：
  * **删死代码 `_rescue_short_fragments`**：其内部 `if len(a) >= max_len(=35): break`，而
    生产输入已 `>= MIN_RING_LEN(35)`，救援路径永远不触发，纯属空操作。连同仅被它使用的
    `_endpoint_field_tangent_local` / `_continuation_ok_local` / `_resultant` 三个辅助函数
    及常量 `SHORT_RESCUE_MIN` / `RESCUE_FADE_DIST` / `RESCUE_CONT_COS` 一并删除；
    `preprocess_for_detection` 与 `find_tree_center` 去掉 `rescue_short` 形参（调用点
    `detect_init.py` 本就不传该参，无影响）。
  * **修正插值作用的注释**：模块 docstring、函数 docstring、本 CHANGELOG 此前把插值描述为
    "修复 curve_radii 把跨弦两簇点误当同环平均半径"——这是错的（接缝是同曲线内部弦，
    curve_radii 本来就按一条曲线算半径）。改为如实说明：插值价值在于给 `_gap_consistency_from`
    提供间隙区域的切向采样点。
  * **补"聚类漏环"漏洞**：若间隙中央带压着一条真实年轮（聚类漏环），其曲线密集且贴合方向
    场 -> align~1，旧逻辑会把它当"干净"的真实 pith gap（权重=1）而不惩罚。新增【中央带
    曲线点数】惩罚 `count_fac = clip(1 - (nG-5)/GAP_POINT_PEN_NORM, 0, 1)`，与 align 取积：
    点越多越像漏环而非空留白，权重越低。回归测试 `test_gap_leak_ring` 锁定此行为。

**参数取值依据**：见文件头常量块（SEAM_MIN/MAX_GAP、SEAM_INTERP_STEP、GAP_CONT_BETA、
GAP_CONT_TOPK、GAP_POINT_PEN_NORM、VIOL_REJECT）及注释。其中 `SEAM_MAX_GAP==detect_init.FADE_DIST`
刻意与追踪侧同一判据对齐；`GAP_POINT_PEN_NORM=25` 经验值——中央带点数超过 30 即把权重压到 0。

**边界处理**：接缝超长（>40px）不插值、保留跳变，交由一致性权重/QC；接缝位于图像边缘时
`_sample_field` 做了坐标 `clip` 不越界；多碎片相邻/密集接缝每段独立判定、互不影响；方向场
缺失（`cos_t/sin_t=None`）时 `_gap_consistency_from` 返回 `None`，`_score_ladder` 退回纯按
大小（**向后兼容，旧行为逐位不变**）。

**回退策略**：`find_tree_center(..., preprocess=False)` 跳过全部预处理（等同改动前）。
无方向场时自动回落纯大小打分。

**验证（本地）**：`py_compile` 双文件 PASS；
`test_seam_preprocess.py` ALL PASS（含新增 `test_gap_leak_ring`：中央带有漏环 -> 权重=0、
仅边界溢出的真实间隙 -> 权重=1）；原测试：200px 超长跳保留、40px 接缝插值后点数 801→880、
float64 含小数 95.1%、原始曲线未被污染；`test_field_path.py` PASS（注入 40px 接缝的合成同心弧，
带方向场路径 pith err=1.4px<8px、viol=0.000；无场纯大小路径 pith err=3.2px 仍正常）。
本地因 numpy 2.5.2 `np.linalg.lstsq` bug 仅验证 `find_tree_center` 新逻辑（不触碰 lstsq）；
完整 `--selftest` 与真实样本回归待远程 `mokume` 环境执行。

**对既有结果的影响**：纯增量、向后兼容；真实数据若此前被接缝伪间隙劫持过树心，本修复会
把树心拉回真实 pith gap（variance 预计下降，有待远程回归量化）；交付曲线（下游 fit/extrude）
完全不受影响（只读副本，未回写）。

## 2026-11-06 (g) phase_c.py 颜色重建修复（输出恒为灰度 -> 按原图还原 RGB）

**问题**：交付的 `_recon.png` 与四联图模型渲染面板恒为灰度，与输入灰度图/抛光图同色，
未按原图恢复色彩。

**根因**（逐项对照论文 Eq.6/7、Sec 2.1/3.6、Fig.8/9）：
1. `detect_init.py:1737` 把原图 `Image.open(...).convert("L")` 后存为 npz 的 `J`。
   灰度化对【检测阶段】是论文忠实的（Sec 4.3 用 HSV 的 V 通道做 Gabor 检测），但
   `phase_c.py` 把这个灰度 `J` 直接当作 **Eq.6 的参考图 J** 用于 Stage 2 颜色重建
   —— 彩色信息在进 Stage 2 前就被丢弃。远程实测：npz `J` 与彩色原图 resize 后
   `convert("L")` 的 mean|diff| = 0.00076（仅 8-bit 量化误差），确证同源。
2. `reconstruct_color` 的 LUT `c` 是 `(n_k, n_t)` **单通道**，损失是
   `mean(c_k(q_r) - J_gray)^2`，而 Eq.7 的 `c(q_r)` 是每环一条的 **RGB 颜色函数**
   （Fig.2 的 albedo 是 `(0.805,0.578,0.359)^T` RGB；Fig.8 第 5 行 "fit color map"、
   Fig.9 的 HSL colorbar 都是彩色）。拟合目标错成亮度。
3. `save_recon_png` 强制 2D -> `"L"` 模式；`save_polish_figure` 对照片与渲染无条件
   `cmap="gray"`。即使上游有颜色，出图也会压成灰度（"与抛光图颜色一致"的直接来源）。
4. `resolve_face` 不认 `DATA_ROOT/<BLOCK>/<F>_col.png` 布局（run_pipeline.sh 用
   `obs_eval/obs`），进一步使彩色原图不可达。

**改动**（仅 `phase_c.py`；不引入偏离论文的替代处理）：
- `load_color_reference()`：按论文 Eq.6 加载【原始 RGB 照片】为 `(H,W,3)`，复现
  detect_init 的 750x735 LANCZOS 降采样，校验 chroma 并与 npz 灰度 `J` 做对齐检查；
  找不到彩色原图 / 只有灰度源时 **明确报错**（不静默回退灰度，否则 bug 复发）。
  `resolve_face` 补 `<BLOCK>/<F>_col.png` 等布局；`load_color_reference` 支持
  `extra_dirs` 覆盖 run_c.sh(`./data`) 与 run_pipeline.sh(`obs_eval/obs`) 两种入口。
- `reconstruct_color()`：`J` 为 RGB 时拟合 `(n_k, n_t, 3)` 的 `c_k(q_r)`，逐通道
  bincount 初始化 + `mean||c_k(q_r) - J_rgb||^2` 反传（渲染算子 `lut_lookup_t`
  可微），环内/跨环平滑按通道独立；`d.detach()` 固定、唯一 Parameter 是 c
  （Sec 3.6 两阶段分离不变）。`t*` 改由颜色图的 Rec.601 亮度最陡下降求
  （Fig.9 的 inverted lightness，锯齿波早材->晚材下降沿）。2D 灰度输入的旧行为
  逐位保留（诊断/兼容路径）。
- `lut_lookup_t/lut_lookup_np` 支持 `(n_k,n_t,3)`（补尾维广播），2D 路径不变。
- `save_recon_png` 写 RGB PNG；新增 `save_colormap_png` 输出 Fig.8 第 5 行的
  彩色 colorbar；`save_polish_figure` 用 `_show_rgb_or_gray` 正确显示彩色。
- `run_sample`：Stage 2 用 `J_rgb`，落盘新增 `c_lut_rgb`/`color_render_rgb`，
  并用 `rgb_luma()` 派生**保留** `c_lut`/`color_render` 两个灰度历史键
  （`volume_validate.py` 的 depth-0 闭环、`measure_table3.py` 的 face 评估语义不变）。
  luma 线性、与 LUT 线性插值可交换，闭环实测 max|diff|=8.4e-08。
- **明确未做**（Sec 3.6 反对）：不回填原图高频残差、不做逐像素外观匹配、
  不伪彩映射、不把彩色照片直接当输出。颜色只经 `c_k(q_r)` 这个每环 1D LUT 重建。

**验证**（本地 CPU，不占远程 GPU）：
- `py_compile` PASS；Gate 2b 彩色自测 PASS（t*=0.67 vs 种植 0.65，逐通道分离
  [0.58,0.54,0.41]，render chroma=0.1202 vs 原图 0.1207，RGB mse=0.00041，
  `d.grad is None`，2D 兼容=True）。
- `_diag/test_color_recon.py` ALL PASS：真实 RGB 照片重建 chroma=0.0808 与原图
  0.0808 完全一致、RGB 通道均值/对比度还原、R>G>B 暖色、用原图实际早/晚材颜色
  构造的彩色锯齿逐通道还原 mse=1e-5；PNG 为 RGB 模式；灰度对照路径 R=G=B。
- `_diag/test_color_realdata.py` ALL PASS：真实 `H03A_init.npz` + 真实 `A_col.png`，
  `J_rgb` 对齐 npz 灰度 J mean|diff|=0.00076；重建 chroma=0.0853（原图 0.0852）、
  |R-G|=0.1426、|G-B|=0.0983、meanRGB=[0.901,0.758,0.660] 与原图逐位一致、
  RGB mse=0.00130；750x735 全分辨率 `_recon.png` 为 RGB；npz 四个键齐全；
  volume_validate depth-0 闭环 8.4e-08。
- `_diag/test_phase_c_cleanup.py` RESULT: PASS（fixture 补 RGB 原图后，三个
  `base_mode` 端到端均交付 `color_render_rgb=(96,96,3)` 且 PNG mode=RGB；
  D1-D6 灰度兼容路径保持 mode=L / 像素逐位一致）。

**兼容性 / 待办**：`*_color.npz` 新增两个彩色键、灰度两键语义不变，下游无需改；
`measure_table3.py` 的 face 评估目前仍把灰度 `color_render` 复制 3 通道比 DISTS，
若要评估彩色重建质量需另改该脚本（本次按要求只提交 phase_c.py）。

**远程 GPU 回归（2026-11-06 已完成）**：备份后同步 `Automatic_inference/phase_c.py`
（md5 `5f6dcba4…`，py_compile OK）；产物在
`/home/gast/pjj/pjj_work/verify/color_regression/`。选卡注意：远程
`CUDA_VISIBLE_DEVICES` 与 `nvidia-smi` index 不一致（`CVD=1` 才是余量最大的
RTX 4090 D）。三卡 100% util 属他人作业，按硬规则未 kill 任何进程，用 `CVD=1`
+ 单样本串行 + `expandable_segments` 控制自身显存。`--synth`：Gate 2a PASS、
Gate 2b RGB PASS；真实样本 H03A~H03F 六个 EXIT=0，全部产出 750x735 RGB
`_recon.png`、彩色 colorbar 与四联图，`J_rgb` 与 npz 灰度 J 对齐 0.00076，
重建 chroma 0.0765~0.0974、RGB mean 与原图逐位一致、frontal RGB mse
0.00087~0.00256，`regression_summary.json` ALL_PASS=true。

**回归暴露的独立问题（与颜色修复无关）**：6 个样本 `folddfrac` 均超 0.01 阈值
（0.0122~0.0463），且都有 `median|J_phi-phi0|~1.4rad` 警告、`phase_refine`
把 pith 推到图外极远（H03A (1174,188)->(34705,2876)）。属 Stage 1 板位 /
相位消歧链路，需单独排查；`final_rmse=0` 是构造性的，不能当抛光精度。

## 2026-11-07 (h) 取消选面与相位精修，回归论文单照片反演

**用户要求**：取消选面逻辑，改为按单张照片反演单一 3D 模型；严格保持论文原始
方法与参数，移除为适配 Mokume 数据集引入的工程折中；消除 `[WARN]
median|J_phi-phi0|≈1.4rad` 与 `phase_refine` 把 pith 推到 (34705,2875.7) 造成的
相位—径向失配与误差转移。

**根因（远程 H03A 真实回归日志 + 本地 CPU 复现）**

1. `board_place_paper.refine_by_phase` 在整幅相位场上以圆相干度做**无界全局**
   网格搜索（`radius_frac=0.60`、4 passes、坐标下降无边界）。相干度在
   `pith→∞`（径向坐标线性化）时单调变好，于是把 H03A 树心从曲线法的
   `(1174.0,187.7)` 推到 `(34705.0,2875.7)`（距离放大 28 倍，`coherence
   0.1405→0.3024`）。`s(x)` 偏离最佳线性平面 **20.660px → 0.439px（98% 线性化）**，
   同心环退化为平行带。论文 Sec 3.4 只允许 "brute force search in the
   neighbourhood of the initial estimate"，这一步明确越界。
2. 更关键：精修改写了 `(pith, T)`，但 `d_init` 仍来自旧几何，**初场 `d0` 与新
   `s_grid` 不自洽**，Eq.8 只能把这份几何失配全部吸收进 `d`。本地 500-epoch
   A/B（同一 `d_init`）：`foldfrac 0.0103→0.0115`、`rough 0.2117→0.2581`、
   `move 11.35→12.45px`。删除精修后三者分别回落。
3. `median|J_phi−phi0|` 的 0.5rad 告警阈值是项目自定、**误报**。曲线法几何下
   它本来就是 **1.434rad**（精修后 1.337rad），且恰好对应 polish 后
   `|d|p50=11.94px → 2π·11.94/52.34 = 1.43rad`——这正是 Sec 3.5/3.6 里
   「观测环 vs 理想圆柱环」的真实畸变，Eq.8 本来就是把它交给 `d` 吸收。
   论文唯一的收敛前提是**局部**相位误差 < π/2（1.571rad），1.434rad 满足。

**改动**

- 删除 `board_place_paper._phase_coherence` / `refine_by_phase`（112 行）。
- `detect_init.py`：删除 `--phase-refine` CLI 与板位阶段的相位精修调用；
  `(pith,T)` 严格保留 Sec 3.4 曲线阶梯 + 邻域 `brute_force_scale` 结果。
- `phase_c.py`：删除 `run_sample` 的 `phase_refine` 形参、精修调用块、
  `--phase-refine` CLI 与 npz 的 `phase_refine` 键；告警阈值改为论文口径
  `resid > π/2` 并改写文案（不再把合法畸变误报成几何错误）。
- `run_pipeline.sh`：从「块 → 展开 A..F 六面」改为「块 + 单张照片 → 单一模型」；
  新增 `--face`（默认 A）/ `--faces`（显式单面名）；删除 `select_block.py`
  调用；示意图循环改为遍历单面列表。`run_test.sh` 同步传 `--face`。
- **删除 `select_block.py`**（按 `folddfrac<0.01` / `final_rmse` 挑最优面），
  并更新 `run_eval.sh` / `measure_table3.py` / `RUN.md` /
  `TRAINING_MANIFEST.md` 的协议描述。诊断量 `foldfrac` / `roughfrac` /
  `basin_jump` 仍逐面打印，但只作诊断、不再决定输出。
- `_diag/test_phase_c_cleanup.py` 去掉 `phase_refine="off"` 兼容参数。

**论文参数核对（全部保持原值，未改动）**：Adam `lr=0.03`、`500 epochs`、
目标分辨率 `750x735`、曲变 Gabor `p=q=80`、Eq.8 循环相位差损失、无正则项、
`d` 固定后两阶段分离拟合逐环 RGB 颜色图。仍保留的数值稳健性预处理
（`magpct=50` 参考相位幅值门限、`jsmooth=1.5` 复数域平滑、8px 边界掩码）
不改变优化目标与参数，仅屏蔽不可靠相位样本。

**`tol` 硬约束**：`find_tree_center` / `build_ring_ladder` 的 `tol` 语义、来源、
传递路径未动（仍由调用方锚定相位解缠 `ring_width`）。

**验证（本地 CPU）**：`_diag/diag_phase_refine.py` 量化线性化、`_diag/diag_polish_compare.py`
做 500-epoch A/B；`py_compile` 四个 .py 全 PASS、`bash -n` 三个 .sh 全 PASS；
`_diag/test_phase_c_cleanup.py` RESULT: PASS（D1–D6 + B/C 组）、
`test_seam_preprocess.py` / `test_field_path.py` ALL PASS、
`test_color_recon.py` / `test_color_realdata.py` ALL PASS（彩色重建未受影响，
volume depth-0 闭环 max|diff|=8.28e-08）。CLI 中 `--phase-refine` 计数为 0，
`board_place_paper.py` 中 `refine_by_phase` 计数为 0；A/B 重跑时 `[WARN]` 已不再出现。

**验证（远程 mokume，RTX 4090 空闲卡 CVD=0，未触碰他人进程）**：
`--synth` Gate 2a PASS（rmse=0.0000rad, fold=0.0000, jump=0.0000）、
Gate 2b RGB PASS（t*=0.67, chroma=0.1202, RGB mse=0.00041, `d.grad is None`）。
真实 H03A `--iters 500` `EXIT=0`：

| 指标 | 修复前（含精修） | 修复后（论文单照片） |
|---|---|---|
| pith | `(34705.0, 2875.7)`（图外 28 倍） | `(1174.0, 187.7)`（曲线法原值） |
| `[phase-refine]` 行 | 有（coherence x2.15 ACCEPTED） | **无** |
| `[WARN] median\|J_phi-phi0\|` | 有（1.40rad） | **无**（1.434rad < π/2，仅作信息打印） |
| foldfrac | 0.0122 | **0.0102** |
| roughfrac | 0.2585 | **0.2116** |
| move(px) | 13.02 | **11.35** |
| 重建图 | 750x735 RGB | 750x735 RGB（18x48x3 LUT，chroma=0.0852） |

`foldfrac` 仍为 0.0102（略高于项目历史自定的 0.01），但**选面已取消**，
该数值只作诊断、不再决定输出；论文没有这个阈值。日志文案同步改为
`(diagnostic only; no model selection)`。

**补充验证（重新检测的完整单面流程）**：`GPUS=0 FACE=A bash run_pipeline.sh
--faces "H03A" --out <isolated> --init <isolated> --no-skip`，Gabor 累积 2154 chunks
耗时 284s、`detect_time=586.6s rc=0`，`H03A_init.npz` 正常落盘；随后缓存跳过
detect/board、只跑 phase + figs 的一次 `PIPELINE_EXIT=0`，日志首行
`1 single-photo inversion(s) -> one model each (FACE=A): H03A`，**全程无
`select_block` 调用**，figs 循环正确只遍历该单面。

新 `detect_init`（无精修）产出的板位：`pith=(360.0,119.4)`、`T=38.32px`、
`basin_max=0.1612`、`qc_ok=True`；历史 npz 为 `(1174.0,187.7)`、`T=52.34px`、
`basin_max=0.2726`、`qc_ok=False`。两者 `ring_width_det=25.43px` 完全相同，
即**相位解缠环宽与 Sec 3.4 曲线阶梯环宽相差 1.5–2 倍**（`T_det/T` 分别
0.664 / 0.486）——这才是「相位与径向斜坡不匹配」的根源。`refine_by_phase`
原本是想用相位相干重新拟合 T 来弥合，但它同时把 pith 推到无穷远（线性化），
代价远大于收益。删除后这份不一致会直接暴露：用新 npz 跑 Stage 1+2 得
`median|J_phi−phi0|=1.569rad`（逼近 π/2 但未越过）、`foldfrac=0.0199`、
`rough=0.3056`，比历史 npz 的 0.0102 / 0.2116 更差。

**对此的处置（不重新引入工程折中）**：论文 Sec 3.4 明确 T 取自环阶梯的
median inter-ring distance，`ring_width_det` 在项目里只锚定阶梯合并容差
`tol`（`tol` 语义/来源/传递路径本轮未动）。因此代码已与论文一致；真实数据上
两套环尺度不一致属于论文 Sec 4.1 自述的固有难点（切面擦过生长环时）。
选面取消后 `foldfrac` 只是诊断量、不再决定交付，故不再为压低它去改写
(pith, T) 或重拟合相位。若后续要改善，唯一不偏离论文的途径是提升 Sec 3.3
环检测/阶梯聚类质量，而不是在下游重新定义环尺度。

**未同步**：远程 `RUN.md` / `TRAINING_MANIFEST.md` / `AUDIT_3.2-3.6.md` /
`CHANGELOG.md` 保留 11-06 版本未覆盖（用户曾手动编辑远程文档）；本地四个文件
已更新为单照片协议，需要时再单独推送。远程 `select_block.py` 未删除，改名
`select_block.py.removed_20261107` 留存（不再被任何运行器调用）。

## 2026-11-07 (i) 相位—径向尺度对齐（消除 T_det/T 失配）

**给定数值与符号原样保留**：`ring_width_det = 25.43px`（相位解缠）、
`ring_width = 38.32 / 52.34px`（Sec 3.4 曲线阶梯）、`T_det/T = 0.664 / 0.486`。
论文 Sec 3.4 引用与流程不变：T 仍取自 "median average inter-ring distance"，
仍由初值邻域内的 brute-force 搜索确定；`tol = 0.45*T_det` 的语义、来源与
传递路径不变。

**失配成因（实证）**

1. `J_phi` 的真实法向周期由两条独立剖面测得：沿 x `T_x=29.71px` ×
   `comp=|across[0]|=0.9083` → `26.98px`；沿 y `T_y=59.09px` ×
   `|across[1]|=0.4183` → `24.72px`。两者一致 ≈25px，与 `T_det=25.43px` 相符；
   npz 的 `phase_scale=0.2470 = 2π/T_det`。**相位侧尺度是对的**。
2. 阶梯侧被环级抽样偏差放大：npz `k_index` 只有 17 个连续环级（8..24，相邻差
   恒为 1），而 17×52.34=837px 的径向跨度按 25.43px 应含 ~33 个物理环——
   即**每 2 个物理环只留下 1 个阶梯条目**。Sec 3.4 的 median inter-ring
   distance 因此测到的是 2 倍环周期。
3. 波数失配：`k_det = 2π/T_det = 0.2470 rad/px`，
   `k_T = 2π/T = 0.1640 (T=38.32) / 0.1201 (T=52.34) rad/px`，
   `k_det/k_T = T/T_det = 1.507 / 2.058`。`phi0=2π·frac(s/T)` 与 `J_phi`
   的斜率不同，Eq.8 只能让 `d` 以 `mod T` 的锯齿形式补偿随 s 线性增长的
   相位差 → `d` 变成相位斜坡的代理（论文 Sec 3.6 警告的失效模式）。
4. 尺度搜索把错误锁死：`brute_force_scale` 以 `s0` 为中心、`span=0.45`，
   窗口 `[28.8,75.9]`（s0=52.34）/ `[21.1,55.6]`（s0=38.32）**完全排除
   T_det=25.43**，所以 T 必然停在 1.5~2 倍周期上。
   `board_place_paper.py` 独立 main 里 `s0 = T_det` 的变量名实际存的是
   `npz["ring_width"]`（已污染的最终 T），并非 `ring_width_det`，同样没锚上。

**影响范围**：Sec 3.4 环号 `k=round(mr/T)` 把真实 ~33 环压成 17 环；
Sec 3.5 初场 `wrap_halfT(o,T)` 的 basin 整体错；Sec 3.6 抛光 `d` 吸收线性
相位斜坡（roughfrac 0.2116、`|d|p50 11.94px`）；Stage 2 颜色图按错误 `k`
分环；最终 3D 体积模型的环周期是 T 而非物理环距，故由模型渲染的虚拟切割面
环宽、阶梯位置与形貌都会与物理切割面系统性不符。

**修正（最小侵入，保持 Sec 3.4 引用与 tol 路径）**：把 brute-force 的尺度
种子从被污染的 `s0` 改为相位周期 `T_det`，并把邻域由 ±45% 收窄到 ±20%。
收窄是必需的：basin 评分存在整数简并，宽邻域会把 52.34 的阶梯解释成 3 个
小环（合成实测 `T=17.42`、`T_det/T=1.460`，比修复前更差）；±20% 窗口
`[0.8,1.2]*T_det` 只覆盖唯一物理周期（合成实测 `T=26.19`、
`T_det/T=0.971`）。`board_place_paper.py` main 的尺度种子同步改为 `anchor`
（真正的 `ring_width_det`）。两处调用均显式 `span=0.20`，函数默认 0.45
与 selftest 路径不变。

**可验证的对齐结论（本地 CPU，真实 H03A npz A/B）**：只把 T 从 52.34 换成
25.43（pith / d_init 保持旧值，属保守下界）：

| 判据 | 失配 | 对齐后 |
|---|---|---|
| `k_T/k_det` | 0.486 | **1.000** |
| roughfrac | 0.2116 | **0.0392**（−81%） |
| `\|d\|p50` | 11.94px | **6.14px**（−49%） |

`median|J_phi−phi0|` 未同步下降（1.434→1.516rad），因为该保守 A/B 保留了
按旧 T 估出的 pith 与 `d_init`；完整修正后二者会在 Sec 3.4 重新估出，
远程整链重跑结果见 `pjj_work/verify/scale_align_pipeline/`。

**虚拟切割面 vs 真实切割面的验证边界（诚实记录）**：`MokumeDataset/H11/`
只有 `[A-F]_col.png`、`*_ann.png`、`cut2_col.png`、`vol_ct.npz`；
`vol_ct.npz` 仅含 `arr_0 (126,130,131) int16`，**不含斜切面相对六面的位姿**。
Mokume 论文 Supplement A.1.4 只给出切型类别（如 30°），不是逐样本的平面
位姿。因此现有数据**无法做两幅切割面的像素级实证比对**。可给出的条件性
判据是：补齐位姿后，修正后的虚拟切割面与真实切割面应满足
(a) 环宽同为 `T_det≈25.43px`（而非 1.5~2 倍）；
(b) 早/晚材阶梯位置按同一 `k_index` 对齐，不再每 2 环合并 1 级；
(c) 斜切面形貌（条纹间距、曲率、倾角）由同一 3D 环周期生成。
当前可实证的替代验证即上表的波数比、`k_index` 环级数、roughfrac 与 `|d|`。

**整链验证补录（远程 mokume，RTX 4090 空闲卡 CVD=0，`run_pipeline.sh --faces H03A --no-skip`，`PIPELINE_EXIT=0`）**

`detect_init` 内联板位（带方向场 + 相位锚定种子）给出 `T=24.4px`、
`pith=(432.1,73.5)`、`|d_init|p50=1.03px`、`[QC] OK (resid_med/T=0.24)`。
但该次 `--no-skip` 让 `main.py` 给 `board_place_paper` 传了 `--force`，绕过其
幂等守卫，用【无方向场】的曲线阶梯重算并覆盖为 `T=20.0px`、
`pith=(364.9,116.4)`，`foldfrac` 升到 0.0306。用内联结果重建 npz 后单独跑
Stage 1+2 得到对齐后的真实指标：

| 判据 | 失配（历史 npz） | 对齐后（整链） |
|---|---|---|
| `ring_width` / `T_det/T` | 52.34 / **0.486** | **24.35 / 1.044** |
| 颜色图环数 `n_rings` | 17 | **33**（≈837px/25.43px 的预测环数） |
| `\|d_init\| p50` | 2.71px | **1.03px** |
| `move`（d 相对初场位移） | 11.35px | **6.05px** |
| roughfrac | 0.2116 | **0.1546** |
| foldfrac | 0.0102 | 0.0243（仍偏高，见下） |
| `median\|J_phi−phi0\|` | 1.434rad | 1.564rad（仍偏高，见下） |

**剩余的、未消除的部分（诚实记录）**：连续扫描全局相位偏置
`off∈[0,2π)` 后最小残差仍为 1.553rad（当前 `{0,π}` 二值消解给 1.564rad），
说明残差**不是常数相位偏置**，而是 `J_phi` 与绕 `pith` 的同心径向坐标之间的
几何形状不匹配（树心投影位置）。环宽/周期这一维度已对齐，`d` 也不再补偿
线性相位斜坡；但树心投影与 foldfrac 仍需单独处理，不能宣称失配整体消除。

**附带修正**：`main.py` 的 `phase_board` 不再向 `board_place_paper` 传
`--force`（即使 `--no-skip`），让 `pith_model==1` 幂等守卫生效，避免已对齐的
内联板位被无方向场路径覆盖。需要显式重做板位时单独运行
`python board_place_paper.py --force`。

---

## 2026-11-08 (j) — Sec 3.4 通用 T 估计与 board_T 输出口径（已确认 B/C 方案）

**问题**：剩余「树心投影几何」失配的根因是径向坐标被锁死在同心圆特例
`s = hypot(x - p)`。目标样本集同时含横切面（同心圆）与纵切面（平行带），
任何按切型打标签、在入口分流的实现都是论文没有的工程折中；通用 T 估计更忠实。

**改动（仅论文一致性改动；公式、参数、计算顺序、单链结构不变）**：

- Eq.7 的 `T` 在实现与输出中统一表达为「3D 切平面在树圆柱系中的位姿」：
  `board_T = [p_x,p_y,n_x,n_y,alpha,h,s_r]`（`BOARD_T_LAYOUT`，
  `BOARD_T_VERSION=1`）。`n` 来自 Sec 3.2 局部朝向场主方向，`p` 为 Sec 3.4
  树心投影，`h` 为 x-translation（符号二义取非负），`alpha = sin(theta)`，
  `s_r` 为 Sec 3.4 radial scaling factor。
  `u = t·(x-p)`、`v = n·(x-p)`、`t = perp(n)`，
  `r = sqrt((h + alpha*u)^2 + v^2)`：
  `alpha=1,h=0` → 同心圆；`alpha=0` → 平行带；`0<alpha<1` → 斜切/拱形。
  三者是同一位姿族的连续取值：无切型标签、无判别器、无阈值、无分流、无兜底。
- 判据从环位置统计自动涌现：`isocontour_residual()` = 每条检测环上
  `std(r)` 的中位数（论文 Sec 3.2/3.3 把年轮定义为相位等值线，Sec 3.6
  明确 `I_phi = 2π*frac(r/T)`），对 `(alpha,h,p)` 做粗到细 brute force 搜索；
  Sec 3.4 step 1 的「投影位于环距最大的两环之间、两侧环距单调递减」保留在
  `_score_ladder`，仅以 `1e-3*basin` 权重打破 `alpha=0` 时 `h` 的不可辨平局。
- `T` 在 Sec 3.4 固定后不进入 Eq.6；整条单链（detect → board → polish →
  color → volume）顺序与优化量不变。
- 径向坐标统一由 `bp.radial_from_T(board_T, ...)` 给出：
  `build_ring_ladder` / `curve_radii` / `brute_force_scale` /
  `fit_offset_profile` / `build_field` / `phase_c.s_grid` /
  `volume_validate.s_at` 全部改用同一位姿；删除 `has_pith` 的
  radial/linear 二选一。

**输出口径（B 方案）**：

- init npz / color npz 新增 `board_T`、`board_T_layout`、`board_T_version`；
  `pith_x/pith_y` 保留为 `board_T[0:2]` 的投影分量，`ring_width == board_T[6]`。
- `volume_validate` 报告的 `board_placement` 段新增 `board_T*` 字段与
  `radial_coordinate_mode = board_pose_T`。
- 历史 npz 无 `board_T` 或版本不符：按 C 方案**全量重跑**，
  `phase_c.run_sample` 直接报错，不静默兜底、不重建几何。
- 幂等守卫：`main.py::phase_board` 与 `board_place_paper.main` 改为检查
  `board_T_version == BOARD_T_VERSION`，命中即跳过。

**受影响文件**（本地 `remote/`，已同步 `Automatic_inference/`）：
`board_place_paper.py`、`detect_init.py`、`phase_c.py`、
`volume_validate.py`、`main.py`；校验与测试：`_diag/verify_board_T.py`、
`_diag/test_board_T_idempotency.py`、`_diag/test_seam_preprocess.py`、
`_diag/test_field_path.py`、`remote/_diag/test_phase_c_cleanup.py`、
`remote/_diag/regress_board_place.py`、`remote/_diag/test_border_filter.py`。

**已验证**：本地五文件 `py_compile` 与远程逐字节一致（md5）；
`test_board_T_idempotency.py` ALL PASS；远程 `board_place_paper.py --selftest`
PASS、phase_c Gate 2a/2b PASS；幂等守卫四例（新 npz 跳过 / `--no-skip`
重算 / 旧 npz 不静默跳过 / 版本不符不静默跳过）实测通过；
`phase_c` 对旧 npz 抛错要求重跑；`volume_validate` 在真实 H18A 上
`radial_coordinate_mode=board_pose_T`、`s_grid` 误差 3.05e-05、
`depth0` 闭环 1.54e-07。

**H18 六面全量重跑验收（2026-11-08，远程 mokume，GPU 0/1/2 三卡并发两波，
`PIPELINE_EXIT=0`）**：六面 init/color npz 全部产出，`board_T` v1 字段、
`pith_x/y == board_T[0:2]`、`ring_width == board_T[6]`、color npz `board_T`
与 init 逐位一致、`s_grid == radial_from_T(board_T)` 误差 ≤3.1e-05，
六面全通过；`T_det/T` 为 A 1.009 / B 1.030 / C 1.154 / D 1.067 / E 1.332 /
F 1.107。几何分类 **5/6 符合预期**：A、C、E、`F` 为平行带，D 为同心圆
（`alpha=0.75`，`p=(639.4,584.9)` 与照片树心一致）；**B 不合格**
（`alpha=0.00`，期望同心圆）。

B 面偏差不是搜索分辨率或聚合统计量的偶然问题，已逐项排查并记录：

| 候选解释 | 实测结论 |
|---|---|
| 粗网格/局部细化够不到真树心 | 否。真树心 `(650,210)` 处 `alpha=1` 残差 0.762，反而差于 `alpha=0.5` 的 0.550；局部 21×21 细扫最好仅 0.690 |
| `median(std(r))` 被长弧主导 | 否。换 p90 / 全局 RMS / 按长度加权均值，B 面仍由 `alpha=0` 胜出 |
| 短碎片污染 | 否。曲线最小长度从 8 提到 400（59 条），`alpha=0` 仍胜出 |
| 论文 `_score_ladder` 环距判据 | 否。B 面 `alpha=0.25` 得分最低；C 面反而 `alpha=1` 最低 |
| 全局相位一致性 `I_phi=2π·frac(r/T)` | 否。各 alpha 相干度 0.04–0.17，无稳定区分 |

H18B 检测曲线叠加图显示大量短而近直的斜向片段混在同心弧之间，
即 Sec 3.3 检测输出本身与「每条环是 r=const 等值线」不相容；
重建图里仍能看到弧线，是 Sec 3.6 的 `d` 把基础几何（平行带）的失配
吸收掉的结果（`final_rmse=0.000rad`），并非位姿正确。这与 11-07
「误差被吸收进 d」是同一类问题，不能算验收通过。

**未擅自修改**：修复它需要改动 Sec 3.3 环检测质量、或改变 Sec 3.4
位姿判据（例如引入 Sec 3.3 局部曲率中心投票），两者都超出已确认的
B/C 范围；按约定先向用户说明差异与影响，待确认后再实施与重跑。

**其余诚实记录**：六面 `median|J_phi−phi0|` 仍为 1.445–1.575rad
（未消除）；E 面 `T_det/T=1.332` 相对尺度对齐目标偏高。

---

## 2026-11-08 (k) — 按 Sec 3.4 原文重建：只保留切平面判据链（取代 (j)）

用户裁定：**严格按 Sec 3.4 重建**，仅保留切平面几何，严格采用原文判据链
「环距定投影 → 中位环距定尺度 → 初值邻域 brute force 确定 s_r 与
x-translation」；删除 alpha 网格、h 因子网格与整个位姿族的参数 / 搜索逻辑 /
代码路径，不保留任何等价的网格枚举或位姿族分支。(j) 的通用 T 实现**整体作废**。

**重建后的实现**（`board_place_paper.py` 全文件重写）：

- 切平面几何：`n` = Sec 3.2 环法向；`p` = 树心 z 轴在切平面上的投影；
  `h` = x-translation（符号二义取非负）；`v(q) = (q-p)·n`；
  `r(q) = sqrt(h² + v²)`。没有任何其他切型、没有模型族、没有判别器。
- step 1（`find_tree_center`）：沿 `n` 的**带符号**平面坐标建环阶梯，
  `_score_ladder` 按「最大环距 + 两侧单调递减 + 均匀性」选出 pith gap，
  投影 `p` 取该间隙中点。原点平移只给所有 `v` 加常数、不改变任何环距，
  所以投影是**解析得出**的，完全没有候选网格枚举。返回四元组
  `(pith, s0, gap_rel, viol)`。
- step 2（`ring_scale_from_ladder`）：阶梯中位环距即 `s_r` 初值。
- step 3（`brute_force_scale`）：论文原文 "fit the radial scaling factor and
  translation on the XY-plane using a brute force search in the neighbourhood
  of the initial estimate"。在初值邻域内联合搜索两个连续参数 `(s_r, h)`，
  判据为环盆地越界 `basin = max|r_k - k·s_r| / s_r`（Sec 3.6 收敛条件）。
  这是**参数拟合**，不是几何模型候选枚举；切平面是唯一几何。
- Sec 3.5 `fit_offset_profile` / `build_field` 改用同一 `r(q)`。

**输出口径**：init npz 删除 `board_T` / `board_T_layout` / `board_T_version`，
改为 `pith_x/pith_y`（投影）、`x_translation`（h）、`ring_width`（s_r）、
`sec34_version`（链版本，仅幂等守卫用）。`board_place_paper.main()` 写盘时
按前缀清除所有历史几何键。color npz 透传 `across` / `x_translation` /
`sec34_version`。`volume_validate` 报告删除 `board_T*` 字段，改为
`sec34_chain` / `x_translation_px` / `ring_normal_in_image`。

**删除清单**（生产代码与测试代码均无残留，全局 grep 已确认）：
`BOARD_T_LAYOUT`、`BOARD_T_VERSION`、`POSE_ALPHA_GRID`、`POSE_H_FACTORS`、
`board_T_pack`、`board_T_with_p`、`board_T_with_sr`、`radial_from_T`、
`isocontour_residual`、`estimate_board_T`、`(alpha,h,p)` 联合粗网格与局部细化、
`board_T` npz 字段与全部下游读取路径；并删除历史一次性脚本
`_diag/apply_board_T.py`、`_diag/apply_board_T_downstream.py`、
`_diag/test_board_T_idempotency.py`、`_diag/verify_board_T.py` 及远程旧验收
脚本与 guards fixture。

**保留项说明**：`sec34_version` 是链版本整数，不是几何参数；`brute_force_scale`
对 `(s_r, h)` 的邻域网格是论文 step 3 明文要求的参数拟合，不属于被删除的
「位姿族网格枚举」。接缝插值 / `_gap_consistency_from` / 环阶梯聚类等既有
鲁棒性改造属于 Sec 3.3 检测链，与位姿族无关，予以保留。

**验证**：本地 8 个测试脚本全部 PASS；远程 `py_compile` 五文件 OK、
`board_place_paper.py --selftest` PASS（合成切平面投影误差 0.0px、
s_r 14.02/14.0、x-translation 20.74/21.0、basin 0.013）、
`_diag/regress_board_place.py` PASS、`phase_c.py --synth` Gate 2a/2b PASS、
`test_phase_c_cleanup.py` / `test_border_filter.py` PASS。
六个生产/运行器文件本地与远程 md5 逐字节一致。

**H18 六面全量重跑验收（2026-11-08，远程 mokume，三卡并发两波，
`PIPELINE_EXIT=0`，输出 `pjj_work/verify/sec34_h18/`）**：

`verify_sec34_chain.py` **ALL_PASS = True（6/6）**。六面 init/color npz
都是 Sec 3.4 判据链产物（`sec34_version=1`），字段齐全，
`stale board_*/axis_*` 键计数均为 0/0，
`s_grid == sqrt(h²+((q-p)·n)²)` 误差 1.5e-05 ~ 3.1e-05（float32 舍入）。

| 面 | 投影 p | x-translation h | s_r | T_det/T | basin |
|---|---|---|---|---|---|
| A | (86.2, 459.7) | 45.7px | 22.40px | 1.275 | 0.289 |
| B | (109.2, 577.4) | 9.9px | 19.75px | 1.111 | 0.427 |
| C | (413.4, 363.8) | 9.8px | 28.11px | 0.869 | 0.245 |
| D | (561.1, 233.1) | 26.4px | 19.94px | 1.019 | 0.398 |
| E | (512.6, 347.8) | 49.5px | 37.01px | 1.070 | 0.240 |
| F | (404.9, 364.7) | 62.7px | 27.46px | 1.344 | 0.314 |

六面 `final_rmse=0.000rad`，basin 全部 < 0.5（Sec 3.6 收敛条件）。
`volume_validate` 真实 H18A 报告 `radial_coordinate_mode=sec34_tangential`、
误差 3.05e-05、无 `board_*` 字段、depth-0 闭环 9.25e-08。
远程生产代码全局 grep 位姿族标识符：`NO_RESIDUE_IN_PRODUCTION`。

**结构性确认**：`board_place_paper.py` 中唯一的几何参数搜索是
`brute_force_scale` 里 `(s_r, h)` 的初值邻域双重循环（论文 step 3 明文）；
`find_tree_center` 为纯解析定位（无任何候选网格）；文件中不存在
`alpha` / `POSE_*` / `GRID` / `FACTORS` 标识符。

**仍需如实记录**：本重建按用户裁定只保留切平面几何，因此横切面样本
（H18 B/D 的同心圆环）不再由该几何描述；这是论文 "We show this for
tangential cut planes" 的字面实现，不是通用切型覆盖。六面
`median|J_phi−phi0|` 初值诊断仍在 1.75~1.81rad 量级（init_rmse），
由 Sec 3.6 的 `d` 抛光收敛到 0，未针对该诊断量加任何工程处理。

## 2026-11-09 (l) volume_validate 对齐新 Sec 3.4 契约 + Sec 4.2 α 语义 + bash 集成

**改动文件仅两个**：`volume_validate.py`、`run_pipeline.sh`。

1. **Sec 4.2 异质 α**：删除以 Fig 2 均匀 RGB 常数 (0.805,0.578,0.359)
   替代 IAD(Pra11)+Elek Eq.4 异质波长相关 α 的全部计算与报告字段
   （`ALBEDO_FIG2`、`tau_abs_rgb`/`T_abs_rgb`、`T_abs_rgb_mean/p50`、
   `albedo_rgb_used`、`albedo_provenance`、`albedo_substitution`）。
   保留 α 的**定义与语义**（`paper_constants.sec42_albedo` +
   `sec42_albedo_reproduced=False`），不以任何其他参数或实现替代；
   `tau` / `exp(-tau)` 只依赖 σ_t，口径不变。`*_tau_fit.png` 第二面板改用
   `T_direct`（本来就在报告中的 Sec 4.2 量）。
2. **新 Sec 3.4 契约**：修正模块 docstring（删除「含相位相干精化」、
   「自动检测 radial/linear 模式」等过期口径）；`J_phi_resolved/valid_phase`
   由可选改为**必需字段**，缺失即要求重跑；`phase_consistency()` 删除
   legacy 死分支（重新调用相位消歧、局部 `import torch`、`self.J_phi`、
   `phase_disambig`）及 `sys` 等关联残留。
3. **`--selftest` 删除**：函数体、参数解析、调用分支、Usage、注释、`N_T`
   与 fixture 全部移除。该项 fixture 缺 `sec34_version/across/x_translation`
   且断言 `s_mode=="radial"`，与新契约失配；不保留替代路径或兼容回退。
   历史条目 (a)/(b)/(e) 中关于 volume_validate `--selftest` 的描述自此失效。
4. **bash 集成**：`run_pipeline.sh` 末尾（figures 之后、成功退出之前）
   逐面调用 `volume_validate.py --deform polished`，输出 `$OUT/volume/`；
   失败计数并 WARN，不改变主退出码语义。

**验证**：本地 8 个回归脚本 ALL PASS；两文件 `py_compile` / `bash -n` OK；
本地↔远程 md5 逐字节一致。远程 `--selftest` 已报 `unrecognized arguments`
（rc=2）。原样抽取并执行 bash 新增段（H18A，默认 512/64）`SEGMENT_RC=0`，
报告 `sec42_albedo_reproduced=False`、无任何 α 替代字段、`VOLUME_FIELD_CHECK: PASS`。
同参数（`--size 256 --layers 16`）与旧报告逐位对照 12 项全部 `same=True`：
depth-0 闭环 9.251616546e-08 / p99 6.635016018e-07、相位一致性
0.999999999987326、fit τ_p50 26.6625 / extrude 28.8、T_direct 1.3326e-07 /
2.1847e-06、`|d|≤T/4` 0.7671；仅 `T_abs_rgb_mean/p50` 两个 α 派生键消失。
`verify_sec34_chain.py` ALL_PASS=True（6/6），`board_place_paper.py --selftest`
仍 PASS，生产代码残留 grep `NO_RESIDUE`。

## 2026-11-09 (m) 新增 render_oblique.py：3D 体积的斜切面渲染器

**新增文件**：`render_oblique.py`（生产）、`_diag/test_render_oblique.py`（自检）、
`_diag/plane_oblique_{obs,35,wide}.json`（示例斜切面定义）。不改动任何既有文件。

**输入契约（全部显式，缺字段即报错，无兼容回退）**
- 斜切面定义 `--plane <json>` / `--plane-json`：`angles` 模式
  （`tilt_deg` / `azimuth_deg` / `depth_offset_px` / `center_xy` /
  `width` / `height` / `spacing`）或 `basis` 模式（显式 `origin/e_u/e_v`）。
  两种都把解析后的 `origin/e_u/e_v/normal` 与 u/v 范围写进 report 与 npz。
- `*_init.npz`：`valid/pith_x/pith_y/across/tangent/x_translation/ring_width/
  sec34_version`；`*_color.npz`：`d/c_lut_rgb/transitions/s_grid/ring_w/pith/
  across/x_translation/sec34_version`（`--verify-closure` 另需
  `color_render_rgb`）。
- `d(q)`：观测平面 (X,Y) 上的逐像素径向位移（px）；3D 点正交投影回 (X,Y)
  后双线性查询，沿板法向不变（单照片无法定出 d 的深度变化，属映射定义）。
  `c(q_r)`：每环 1D RGB LUT，控制点 `q_j=(j+0.5)/n_t`，线性插值，
  复用 `phase_c.lut_lookup_np`（与拟合侧同一实现）。

**坐标映射（范围全部显式）**
`T3=(t_x,t_y,0)` 树轴、`N3=(n_x,n_y,0)` 环法向、`W3=(0,0,1)` 板法向；
`(row,col) -> u=(col-(W-1)/2)·s, v=(row-(H-1)/2)·s -> q3=origin+u·e_u+v·e_v`；
`b=(q_xy-p)·n`、`a=h+Z`、`z_tree=(q_xy-p)·t`、
`r_cyl=√(a²+b²)`、`theta=atan2(b,a)`、`R=(r_cyl+d(X,Y))/s_r`、
`k=⌊R⌋`、`q_r=R-k`、`c_k(q_r)`。Z=0 时 `r_cyl=√(h²+v²)=s_grid`，
故观测平面切片与 `color_render_rgb` 闭环。

**越界/无效/边界统一处理**：`status` 0=有效 / 1=几何越界(X,Y 出 d 域) /
2=环号越界(k 出 c_k 域) / 3=非有限或无效采样；越界仍 clamp 求值但不计入
`valid`，颜色填 `--fill`、密度置 0，输出尺寸恒为 `width×height`。
双线性下标 clip 到 `[0,W_img-1]/[0,H_img-1]`，边界像素插值权重为 0，
无空洞。Sec 4.2 异质 α 只保留定义与语义，**不计算任何依赖 α 的量、
不以任何参数替代**；密度只给 σ_t=16.0/6.5 mm⁻¹ 与 Fig 2 的 15/0.5。

**可复现**：纯 numpy/PIL、无随机/无 GPU/无时间依赖；`np.savez_compressed`
的 zip 时间戳改为固定 `(1980,1,1)` 重打包，npz 也逐位可复现。

**验证**
- 本地 + 远程 `mokume` 自检均 `ALL PASS`（闭环、r_cyl=s_grid、越界填充、
  两次渲染逐位一致、basis==angles、PNG/npz/report 三次 md5 一致、
  α 未被替代）。
- 真实 H18A 新契约 npz 四组渲染 rc=0：`obs`(tilt 0，750×735，valid=1.000)、
  `tilt35`(35°/az 8°/offset 20，750×735，status 0/1/2/3 =
  536694/13268/1288/0，valid=0.974)、`wide`(55°/spacing 2，500×500，
  187940/45063/16996/1，valid=0.752)；三者 `color_finite=True`、
  输出尺寸完整（目视：年轮纹理连续，黑色区域为越界统一填充）。
- depth-0 闭环：mean|diff|=9.76e-08、p99=7.34e-07、max=8.61e-04、
  `frac_gt_1e_4`=1.81e-06、`|r_cyl-s_grid|max`=3.05e-05。max 只出现在
  极少数恰在环边界的像素（落盘 s_grid 为 float32、r_cyl 以 float64 重建，
  ~3e-5px 可翻转 `floor(R)`），属周期性边界效应，已在 report 中注明。
- 同参数两次运行 PNG / npz / report 的 md5 全部一致；
  `verify_sec34_chain.py` 仍 `ALL_PASS=True`（6/6）；
  本地↔远程 `render_oblique.py` md5 一致。

---

## 2026-11-09 (n) Mokume 斜切面验证：`cube_vol[z,x,y]` + 作者硬编码平面 LUT

**动机**：上一条 (m) 的任意平面渲染器由 `--plane` JSON 自定义切平面，
不符合 Mokume 验证协议（全部样本共用作者硬编码平面参数、不推断、
不按样本估计）。本条以数据集作者 `COMMON` 工具中的常量为准重建整条链。

**新增**：`cube_volume_align.py`（生产）、`run_cube_volume_eval.sh`（eval 侧
bash 驱动）、`_diag/test_cube_volume_align.py`（自检）。

**硬编码平面参数（全样本共用，禁止推断/按样本估计）**
`hwd=256`、`0.575`、`0.375`、`+0.5`、`insert_position∈{0,1,2}`、六面翻转；
`cut1=E1: x=0.575*(y+0.5)-0.375`，`cut2=E: x=0.575*(z+0.5)-0.375`。
`generate_cuboid_coordinates_cuts` 与 `..._cutsAD` 逐行等价，只实现一份。
LUT 与作者源码逐元素 `max|diff|=0`（float64，保留 `np.full` 的 dtype 与
运算顺序）；40 项参数校验（半开区间 `[-0.5,0.5)`、步长 `1/256`、固定轴
`±0.5`、cut x 值域 `[-0.372754, 0.2]`）全部通过。

**坐标契约（declared，报告标注，不按样本选）**
`cube_vol` 形状 `(256,256,256)`、轴序 `z,x,y`，体素中心
`(idx+0.5)/N-0.5`，量化 `clip(floor((c+0.5)*N),0,N-1)`。
固定仿射 `X=(cx+0.5)*(W_img-1)`、`Y=(cy+0.5)*(H_img-1)`、
`Z=(0.5-cz)*750`（A 面 `z=+0.5` 为观测面）。`cube_vol[iz,ix,iy]` 与
解析式在同体素中心 `max|diff|=0`（64 体素抽检）。注意 `np.meshgrid` 必须
用 `indexing="ij"`，否则实际轴序会退化为 `[z,y,x]`。
真实 cut 照片用纯 numpy 固定面积分箱平均到 256²，翻转表 `transpose`
（`photo[row,col] -> lut[col,row]`）。

**虚拟切割**：遍历 LUT 全部 `256×256` 像素，按 `(x,y,z)` 量化为
`(iz,ix,iy)`，从 `cube_vol[z,x,y]` 最近邻采样；越界 clamp 后仍计数
`boundary_clip_pixels=511`，status `0/1/2/3/4`（4=缺反演结果，整幅如实
填充、不伪造颜色）；输出恒完整 256²。Sec 4.2 异质 α 只保留定义，
不计算任何依赖 α 的量、不以任何参数替代。

**覆盖**：`--scope cut-assets`（38 个有真值切资产）与 `--scope all-blocks`
（191 块 × 2 切型）两种口径。缺 `--shared-fit` 时逐块找 `<BLOCK>A` 反演
结果，缺失则整幅 status=4 并写进报告，不跳过像素。

**验证**
- 本地 + 远程 `mokume` 自检 `ALL PASS`（8 组；LUT diff=0、轴序闭环、
  两级 depth-0 闭环、全像素覆盖、缺 fit 处理、20/20 产物 md5 一致）。
- 真实 H18A（Sec 3.4 契约）：`cube_vol` 256³ 有效体素 0.8455；
  H01/cut1 与 H11/cut2 的 valid 0.9283 / 0.9730，MAE 0.1062 / 0.1399
  （真实照片含黑色拍摄背景，方案明确不做前景掩码，故 MAE 偏高）。
- 全量 38 个 cut 资产：`38×65536 = 2,490,368` 像素零跳过，
  `ALL_PASS=True`；`all-blocks` 口径 382 个切面 `25,034,752` 像素零跳过。
- 精确闭环 mean `9.47e-08`、p99 `7.15e-07`、`frac_gt_1e_4=1.81e-06`；
  max `8.61e-04` 是 float32 `s_grid` 与 float64 `r_cyl` 在环边界翻转
  `floor(R)` 的周期性边界效应，非几何错误。
- 同参数重跑 PNG / npz / LUT npz 的 md5 全部一致。
- 既有校验不回退：`verify_sec34_chain.py ALL_PASS=True`（6/6）、
  `board_place_paper.py --selftest PASS`、`run_pipeline.sh` 的
  `guard_obs_dir` 仍 `exit 9`。

**删除与此链无关的旧渲染流程**：`render_oblique.py`、
`_diag/test_render_oblique.py`、`_diag/plane_oblique_{obs,35,wide}.json`、
`_diag/oblique_fixture/`。本地备份在 `_diag/removed_20261109/*.bak`，
远程改名 `*.removed_20261109` 与
`pjj_work/verify/oblique_h18.removed_20261109`。活动代码零残留。
`volume_validate.py`（Sec 4.2）与 `run_pipeline.sh` 的体积验证段保留。

**边界**：不做 CT/照片配准、不估计树轴倾角与 `h` 符号、不做 DISTS /
VGG-SWD2、不做多次散射；CT 只在 eval 侧作覆盖统计。

## (o) 2026-11-09 `measure_table3.py`：一次运行同时产出三感知指标 + Table 3 全列

- 需求：VGG/DISTS 与其余 Table-3 表数据（生长带 F1、适配分钟数、单图秒数）
  在**同一次运行**中同时算出；保持既有 CLI 与数值语义不变。
- 新增 **VGG style loss**（Gram MSE，relu1_1..5_1）作扩展列 `VGG_style`，
  近似 Mokume Sec 5.3 所用 Kolkin et al. [2019] VGG-based style loss；
  明确标注**不是 CJ Table-3 的列**，`--no-style` 可关闭。
- **一次 VGG19 前向**收集 relu1_1..5_1 / relu1_2..5_2 / pool1..3 全部层
  （`extract_features`），`appearance_metrics` 同时给出
  DISTS / VGG-SWD2 / VGG_style；旧代码两指标各跑一遍完整前向已合并。
  `dists_metric` 核心抽为 `_dists_core`，旧 API 与数值逐位保留：本地 CUDA
  实测 `dists_metric vs appearance_metrics |diff|=0`、
  `vgg_swd2 vs appearance_metrics |diff|=0`。
- **完整表数据**：`table3_row` + `_table3_columns`（列名 / 方向 / 单位 /
  来源 / status），六列 = DISTS、VGG_SWD2、growth_band_F1、
  adapt_minutes_per_block、single_image_seconds、VGG_style；`--csv` 写一行
  CSV，stdout 打印人读表格。缺输入一律 `null` + `missing`，不再把假 0.0
  或「待测(跳过)」写进表；`nan/inf` 同样视为缺失。
- face 模式改为**优先读 `color_render_rgb`**（phase_c 已产出），只有历史
  灰度 npz 才回退 `color_render` 复制三通道；来源写入 `_rgb_source_counts`。
  修掉 (k) 条留下的待办。
- **离线权重**：`--vgg-weights` 接受本地 state_dict .pth，远程无外网可用；
  不传则走 `VGG19_Weights.IMAGENET1K_V1`（老 torchvision 回退
  `pretrained=True`）。所有路径经 `assert_allowed_path`（禁 `/tmp`、
  限 `/home/gast/pjj`；Windows 本地路径放行）。
- 已知设备依赖（如实标注，未改数值）：`swd2_of_layer` 的
  `torch.Generator(device=...)` 是设备本地 RNG，CPU/CUDA 投影方向不同，
  VGG-SWD2 跨设备**不逐位一致**（H01 对：本地 CUDA 0.6568 /
  远程 mokume CPU 0.6396；DISTS 2.34137 / 2.34142）。报告新增 `_device`
  供审计，比较只在同一设备内进行。
- 验证：本地 torch 2.11+cu128 / tv 0.26 → py_compile、`--selftest`、
  真实 H01 cut1 pair（三指标）、face 模式全六列
  （F1=0.7333 / 4.25 min / 42.5 s / RGB 源 = color_render_rgb）、
  `--no-style`、离线权重、旧 CLI（无 torch 的 F1+timing、oblique 占位、
  `--patches` 无掩码 warning）全 PASS。
  远程 `mokume`（torch 2.7.1+cu118 / tv 0.22.1）：py_compile、
  `--selftest`、CPU 真实 pair EXIT=0；产物
  `/home/gast/pjj/pjj_work/verify/t3/`。备份
  `measure_table3.py.bak_20261109_t3`；本地/远程 md5
  `01e7bf5248d8c700c72229ecc375e585` 一致。
- 边界：DISTS 仍是**均匀权重近似**，精确 Table-3 数值需官方 `dists.pt`
  （`--dists-weights`）；`_dists_core.corr` 实为逐通道 L2 归一化后的 C×C
  Gram，不是官方空间相关图，数值语义特意保留以免破坏既有结果可比性。
  (n) 条 `cube_volume_align.py` 的「不做 DISTS」边界指该脚本，与本工具无关。
