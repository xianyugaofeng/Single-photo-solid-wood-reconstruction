# 变更日志

本文件记录本仓库（Nindel et al., 2023 单照片年轮与生长纹理反演复现）的所有重要变更。

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，
版本号采用日期式（CalVer）；节号（Sec. 3.2–3.6）指论文 arXiv:2302.01820v2。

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
  - `contours.py`：基于 OpenCV 的轮廓切分与绘制（仅后处理/可视化，不参与检测决策）。
- 编号入口：`1_detect_rings.py`、`2_estimate_board.py`、`3_infer_growth_field.py`。
- `run.py`：统一 CLI，支持 `detect`、`board`、`infer`、`all`、`eval`。
- `unpack_curves()`：`pack_curves()` 的逆操作，统一定义在 `ring_detection.py`。
- `requirements.txt`：numpy、scipy、Pillow、opencv-python、torch。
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
