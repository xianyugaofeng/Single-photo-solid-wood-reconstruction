# 变更日志

本文件记录本仓库（Nindel et al., 2023 单照片年轮与生长纹理反演复现）的所有重要变更。

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号采用日期式（CalVer）；节号（Sec. 3.2–3.6）指论文 arXiv:2302.01820v2。

---

## [2026-12-14 四次] 单命令组统一 argv 接口，eval 纳入 tools

### 变更

- `tools/volume.py`、`oblique/cli.py`、`oblique/hints.py` 的 `main()` 改为
  `main(argv=None)`，用 `ap.parse_args(argv)` 直接解析；`tools/__main__.py` 删除
  三处临时 `sys.argv` 交换，六个 group 统一走 `GROUPS[name](a.rest)` 分发。
- `eval_table1.py` → `tools/eval.py`（同样 `main(argv=None)`），新增 `tools eval`
  group。`run.py eval` 改为直接调用 `tools.eval.main(a.rest)`，去掉 subprocess
  与 `import subprocess`；`tools.report.aggregate_f1` 的引用改为 `from . import eval`。
- 根目录入口 5 -> 4（只剩 1/2/3_*.py、run.py）；eval_table1.py 为迁移非删除，
  Python 文件数保持 35。
- README / RUN / TRAINING_MANIFEST / results README 的 eval 入口统一为
  `python -m tools eval`。

### 校验

- compileall、12 模块导入、6 个 group `-h` + `run.py eval -h` 全通过。
- `eval_face` 与 HEAD 版在合成标注上逐字段一致；Table-3 F1 现算仍得 1.0。未跑实验。

---

## [2026-12-14 三次] 七个根脚本重组为 tools/ 包

### 变更

- 删除 7 个根入口脚本，实现全部保留并归位：
  - `split_obs_eval.py` + `gen_splits.py` → `tools/data.py`（子命令 `isolate` / `splits`）；
  - `measure_table3.py` + `render_figs.py` → `tools/report.py`（子命令 `table3` / `figs`）；
  - `volume_validate.py` → `tools/volume.py`；
  - `cube_volume_align.py` → `oblique/cli.py`（直接 `python -m tools oblique`）；
  - `color_hints.py` → `oblique/hints.py`（直接 `python -m tools hints`）。
- 新增 `tools/__main__.py` 统一 CLI：`python -m tools <group> [subcommand] [args]`，
  group = data / report / volume / oblique / hints。
- 把 `bilinear` 与 `assert_allowed_paths` 从 volume 脚本抽到 `data_utils/fields.py`，
  oblique 与 tools.volume 共用同一份实现，消除 oblique → 顶层脚本的反向依赖。
- 根目录只留 5 个入口：1/2/3_*.py、run.py、eval_table1.py。
  Python 文件数 36 -> 35。

### 校验

- 全仓 compileall、16 模块导入、7 个 tools 子命令 + 5 个根入口 `-h` 全通过。
- 共享的 `bilinear` 与 HEAD 版本逐位一致；`place` / `valid_block` / `has_oblique`
  在合成目录上与旧实现输出一致。未跑实验。

---

## [2026-12-14 二次] 审计修复：Table-3 F1 现算、删死代码与依赖

### 修复（真 bug）

- `measure_table3.aggregate_f1` 改为调用 `eval_table1.eval_face`，从最终曲线 +
  `<NAME>_ann.png` 现算 F1（论文 sens@1pt + pre@comp）。此前读的 `ann_sens/ann_prec`
  自 `score_ann_table1` 删除后已无生产者，导致 Table-3 的 F1 列永远是缺失。
  新增 `--ann-dir` / `--tol`；`DataInstance.save_init` 删掉这两个死字段。
  合成标注单测：F1=1.0，`available=True`。
- `measure_table3` 写 `--out` / `--csv` 前创建父目录（自定义嵌套路径此前会崩）。
- `oblique/hints.py` 用 `with open(...)` 关闭文件句柄。

### 移除（冗余，文件数 38 -> 36）

- `COMMON/contours.py`（无人调用，且是仓库唯一 `cv2` 用户）→ 同时从
  `requirements.txt` 移除 `opencv-python`。
- `data_utils/constants.py` 常量折入 `data_utils/paths.py`。
- 死函数：`COMMON/growth_field.blur`、`volume_validate.elek_forward_alpha_to_C`、
  `data_utils.curves.load_curves`。

校验：全仓 compileall、22 模块导入、12 入口 `-h` 全通过；未跑任何实验。

---

## [2026-12-14] 斜切面代码整理为 oblique/ 包，统一 results/ 输出

本次为结构整理，**不改变任何数值语义**；斜切面几何/采样/对比函数与重构前逐位一致
（已用合成输入对比 HEAD 版本：LUT、validate_luts、cube_to_texture、quantize、
sample_texture、build_cube_vol、sample_cut、area_resize、to_photo_orient、
diff_summary 全部逐位相等）。未运行任何实验。

### 新增

- `oblique/` 包，按依赖方向分层：
  - `config.py`：全部冻结常量与 `plane_spec()`，单一真源；
  - `luts.py`：作者硬编码切面/面 LUT 的复刻与校验；
  - `volume.py`：反演结果 -> `cube_vol[z,x,y]` -> 虚拟切面采样；
  - `compare.py`：真实 cut 照片读取、差异统计、确定性 npz/png 落盘；
  - `discover.py`：数据集资产枚举与结果定位；
  - `verify.py`：索引往返 / 轴序 / depth-0 闭环自检；
  - `metrics.py`：DISTS / VGG-SWD2 / VGG-style（惰性 import torch）；
  - `hints.py`：观测面颜色提示（eval-only）；
  - `cli.py`：命令行编排入口。
- `results/README.md`：产物子目录契约。
- `data_utils/paths.py` 集中定义 `results/` 各子目录常量。

### 变更

- `cube_volume_align.py`、`color_hints.py` 改为薄 CLI 封装（实现迁入 `oblique/`），
  原命令行参数与行为不变。
- `measure_table3.py` 改为薄 CLI：感知指标实现迁入 `oblique/metrics.py`，
  表格组装与 CLI 保留在根脚本。
- 所有入口脚本的输出默认值指向 `results/` 对应子目录：
  `init/`、`infer/`、`eval/`、`oblique/`、`figs/`、`data/`。
- 历史结果目录 `_diag/`、`h18_recon/`、`remote_regression/`、`volume_verify*/`
  用 `git mv` 迁入 `results/` 下。

### 移除

- `measure_table3.py --mode oblique`（只返回 PENDING 字符串的死分支）。
- `render_figs.py --extra-outdir`（结果目录已统一，重复镜像多余）。
- 死的单调用指标包装 `vgg_swd2` / `dists_metric` / `vgg_style_loss` / `vgg_features`。
- 未使用导入：`math`（board_orientation、color_texture）、`os`/`sys`/`PAPER_H`/`PAPER_W`
  （ring_detection）、`io`（旧 cube_volume_align）。

---

## [2026-11-29] 重构为 COMMON 类架构，准备远程部署

本次变更为结构性重构：把论文三阶段拆分为可复用类，统一入口与 npz 契约，
删除历史工程脚本，使仓库可直接部署到 GPU 服务器。

### 新增

- `COMMON/` 包：按论文阶段拆分实现。
  - `params.py`：`ImageParams`、`GaborParams`、`WalkParams`、`BoardParams`、
    `PolishParams`、`ColorParams`，以及 `resolve_device("auto")`。
  - `data_instance.py`：`DataInstance`，统一图像、相位、曲线、板材、形变与颜色字段，
    并提供 `save_init` / `save_polished` / `save_color`。
  - `ring_detection.py`：`RingDetector`，Sec. 3.2 曲变 Gabor + Sec. 3.3 环行走。
  - `board_orientation.py`：`BoardEstimator`，Sec. 3.4 板材定位与 Sec. 3.5 `d_init`。
  - `growth_field.py`：`PhasePolisher`，Sec. 3.6 Stage 1 相位抛光。
  - `color_texture.py`：`ColorReconstructor`，Sec. 3.6 Stage 2 逐环颜色图（Eq. 6–7）。
  - `pipeline.py`：`InferencePipeline`，三阶段编排。
- 编号入口：`1_detect_rings.py`、`2_estimate_board.py`、`3_infer_growth_field.py`。
- `run.py`：统一 CLI，支持 `detect`、`board`、`infer`、`all`、`eval`。
- `unpack_curves()`：`pack_curves()` 的逆操作，统一定义在 `ring_detection.py`。
- `requirements.txt`：numpy、scipy、Pillow、torch。
- `README.md`：项目总览、流程步骤与输出契约。

### 变更

- 下游脚本全部改为依赖 `COMMON`，读取检测阶段已落盘的最终曲线：
  - `eval_table1.py`：直接读取 npz 的 `curve_xy/curve_off`，不再重复执行检测。
  - `render_figs.py`：同样读取 npz 曲线，渲染结果与评测掩码逐位一致。
  - `volume_validate.py`、`cube_volume_align.py`：改用
    `COMMON.board_orientation` 与 `COMMON.color_texture`。
- 默认设备改为 `--device auto`：有 CUDA 用 GPU，否则回退 CPU；
  阶段 1 在无 CUDA 时给出明确错误。
- 入口脚本在导入 NumPy 前设置 `OPENBLAS/GOTO/OMP/MKL_NUM_THREADS=1`，
  避免多核服务器上的线程超订与内存分配失败。
- 路径守卫统一为跨平台一致的可选策略（`DENDRO_ALLOWED_ROOT`），
  `volume_validate.py` 与 `measure_table3.py` 行为一致；未设置时不限制目录。
- `run.py` 不再强制 `chdir`，相对路径按调用者当前目录解析；
  `eval` 子命令改用脚本绝对路径。
- `RUN.md`、`TRAINING_MANIFEST.md` 重写为中文，并按科研仓库规范组织；
  新增 `README.md`。

### 移除

- 删除被 `COMMON` 取代的旧模块：`detect_init.py`、`board_place_paper.py`、
  `phase_c.py`、`main.py`、`npz_schema.py`。
- 删除诊断函数 `score_ann_table1()`，消除 `ring_detection` 与 `eval_table1` 的循环依赖。
- 删除硬编码的 `/home/gast/pjj` 与 `/tmp` 路径策略。
- 仓库中不再保留 `.sh` 运行脚本（更早的整理中已移除），统一由 `run.py` 驱动。

### 修复

- `RingDetector.detect` 未解包 `finalize_curves()` 返回值，导致曲线写入错误。
- init npz 缺失 `J`、`I_re`、`I_im`、`cos_t`、`sin_t`、`tangent`，
  导致板材定位、渲染与体积验证 KeyError。
- `eval_table1` 的 `--init-prefix` 用法在文档中缺失，导致示例无法定位
  `<BLOCK><FACE>_init.npz`。

### 验证

- 全仓 `compileall` 通过。
- 全部 18 个模块逐个导入通过。
- 全部入口与下游脚本 `-h` 通过。
- CPU 轻量测试通过：Stage 3 抛光 → 颜色重建 → npz 落盘 → 轮廓 → Table 1 评测。
- 阶段 1（GPU）未在本地执行，留待远程 CUDA 服务器验证。

---

## [2026-11-09] 体积验证、斜切面实验与 Table 3

- `volume_validate.py` 对齐新的 Sec. 3.4 契约，明确 Sec. 4.2 的 α 语义。
- 使用 Mokume 斜切面数据验证 `cube_vol[z,x,y]` 索引与作者平面 LUT
  （当时的斜切面渲染脚本已不在当前仓库）。
- 新增 `measure_table3.py`：一次运行产出 DISTS、VGG-SWD2、VGG 风格三类指标，
  并导出完整 Table 3 行。

## [2026-11-08] 按 Sec. 3.4 原文重建板材定位

- 删除通用 T 估计与多候选分支，只保留论文切平面判据链：
  树心投影 → 中位环距定尺度 → 局部暴力搜索径向尺度与 x-translation。
- 统一 `board_T` 输出口径，修复 `T_det` 与拟合 T 的失配。

## [2026-11-07] 单照片反演与相位—径向尺度对齐

- 取消选面与相位精修，回归论文的单照片反演设定。
- 对齐相位与径向尺度，消除 `T_det` 与 `T` 的失配。

## [2026-11-06] 颜色重建与树心接缝修复

- 修复 `ColorReconstructor` 输出恒为灰度的问题，按原图还原 RGB。
- 修复树心检测中 `vstack` 接缝伪间隙：插值、返回 `viol`、伪间隙加权。
- 删除短碎片救援死代码，补充“聚类漏环”惩罚。

## [2026-11-05] 交付链重构与体积验证

- 交付链改为亚像素曲线 + 几何栅格化，删除闭运算、骨架化与几何回退。
- 新增 `volume_validate.py`，按板位估计的三维姿态验证体积。
- 消除 `volume_validate` 与拟合阶段的重复实现，改为引用/落盘复用。
- 当时的远程路径硬规则已在本轮重构中移除。

## [2026-11-04] 桥接、走廊守卫与多项修复

- 修复颜色重建与原图的对齐，并落盘相位响应图。
- 曲线级桥接修复；收敛为唯一 fade 策略，`walk_rings` 每环去重，
  `coh/period_lo` 透传。
- 走廊守卫升级为曲线穿过检测 + 向量化距离 + 显式 `others` 语义。
- 修复 `RING_PERIOD_LO/HI` 未定义的 `NameError`、`Namespace` 缺 `ring_sigma`、
  板材尺度锚点读错字段、`--no-skip` 强制重跑等问题。
- 移除“输入照片高频残差回填”，恢复纯模型渲染。

## [2026-11-03] 相位定义归位与 Stage 2 颜色重建

- 明确相位定义：`P' = P * K` 为卷积，`K_re = cos`、`K_im = sin`，无相位偏移；
  环边界固定在 `I_φ = +π/2`。
- Gabor 输入默认不带通、不降采样；周期裁剪下限由 22 px 下调到 12 px，
  保留近髓心细环。
- `phase_c` 清理：删除逐像素 π 翻转、inpaint、`base_sigma` 与 hints。
- Stage 2 颜色重建显式化为五步，改用连续 LUT，并落盘重建图。
- 删除死实现与死开关。

## [2026-11-02] 环行走接入交付链

- `walk_rings` 正式接入交付链，在 12 个面上与 iso 等值线法做 A/B 对比。
- 结论：保留论文 Sec. 3.3 的行走法作为唯一主检测。

## [2026-10-29] 防泄漏门控修复

- 修复 `check_leakage.py` 的假通过问题；该脚本已不在当前仓库，
  防泄漏改由 `split_obs_eval.py` 与 `gen_splits.py` 的目录隔离与划分校验保证。
- 复核 H03/H18 的实际训练日志。

## [2026-10-28] 相位宽度与整数周期偏移

- 修复 `ring_width_from_phase` 的非单调脆弱性。
- 修复 `build_init_field` 的 `k` 整数周期偏移（最实质的初始化 bug）。

## [2026-10-27] 论文同构环追踪

- 环追踪改为与论文同构的实现，并加入 pith-aware 渲染。

## [2026-10-20] 打分掩码与环梯崩溃

- 打分改用原始 trace 掩码，修复 precision 虚低。
- 修复环梯把碎片间距（1–2 px）当成环距，导致 `T` 崩到 2 px。

## [2026-10-19] GPU 初场退化与运行层重构

- 修复真实纹理上 GPU 初场退化（`|d|p50` 接近图像尺寸）。
- 重构运行层，算法参数保持不变。
- 修正靶相位候选。

## [2026-10-18] 流水线 P0 修复

- 修复共轭抵消、边界截断、环宽双 bug、`d_init` 符号。
- 方向场改为逐像素累加，并移除字面梯度平均带来的符号不稳定。

---

## 说明

- 2026-11-29 之前的逐条诊断记录（含失败尝试与实测证据）已合并到上述里程碑条目；
  逐行历史可通过 git 提交记录与 `AUDIT_3.2-3.6.md` 追溯。
- 本仓库不使用语义化版本号，发布日期即版本标识。
