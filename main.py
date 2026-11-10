#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main.py -- 木材纹理论文 (Nindel et al. 2023) 反演实验的「三阶段」统一入口。

实验三阶段（与论文 Sec 3 对应）：
  Phase 1  检测 + 初始场      detect_init.main()      (Sec 3.2-3.5)
  Phase 2  板位 / 树心 / 环梯  board_place_paper.main() (Sec 3.4-3.5)
  Phase 3  相位抛光 + 颜色重建  phase_c.run_sample()     (Sec 3.6)

本文件不复制任何算法逻辑，只「导入现有三个模块并按 1->2->3 顺序调用」
（通过 sys.argv 注入参数，零改动现有模块源码，保留已验证的行为）。

GPU 波次调度仍由 run_pipeline.sh / run_test.sh 负责：每个面启动一个进程，
用 CUDA_VISIBLE_DEVICES 钉到一张卡；main.py 在该进程内串起三阶段。
计时由 main.py 自己精确写出 detect_time / phase_time（格式与 measure_table3.py 对齐）。

用法：
  # 单面跑全三阶段（shell 波次调度用这个）
  python main.py --samples H11A --data obs_eval/obs --init init_fields --out c_out \
      --timing-file c_out/_pipeline_timing.txt --no-skip --quiet

  # 只跑某阶段
  python main.py --samples H11A --phase 1          # 仅检测
  python main.py --samples H11A --phase 2          # 仅板位
  python main.py --samples H11A --phase 3          # 仅抛光

  # 整块六面批量（单机调试用，不跨 GPU 并行）
  python main.py --samples H11A H11B H11C H11D H11E H11F --data obs_eval/obs
"""
import argparse
import os
import re
import sys
import time


# ----------------------------------------------------------------------------
# 调用现有模块（延迟导入：使 --help / 语法检查不依赖 torch 等重型依赖）
# ----------------------------------------------------------------------------
def _invoke(module, argv):
    """通过 sys.argv 注入参数调用现有模块的 main()，不改动模块源码。

    返回进程退出码（0=成功）。模块内部的 print 直接落到 stdout，行为与直接
    运行 `python <module>.py ...` 完全一致。
    """
    saved = sys.argv
    sys.argv = ["prog"] + list(argv)
    try:
        module.main()
        return 0
    except SystemExit as e:
        code = getattr(e, "code", 0)
        return int(code) if isinstance(code, int) else 0
    except Exception as e:  # noqa: BLE001 -- 让编排层看到失败
        sys.stderr.write(f"[{module.__name__}] FATAL: {e}\n")
        return 1
    finally:
        sys.argv = saved


def _init_sane(npz_path):
    """复刻 run_pipeline.sh 的缓存-skip 判定：init 存在且 d_init 合理则无需重检。

    判据：d_init 有限且 |d|p50 < 0.3 * min(H,W)（否则是共轭反射的退化场）。
    """
    try:
        import numpy as np
        d = np.load(npz_path)["d_init"]
        p50 = float(np.nanmedian(np.abs(d)))
        h, w = d.shape
        return bool(np.isfinite(p50) and p50 < 0.3 * min(h, w))
    except Exception:
        return False


# ----------------------------------------------------------------------------
# 三个阶段
# ----------------------------------------------------------------------------
def phase_detect(name, args, timing_fh):
    """Phase 1: 检测 + 初始场 (detect_init)。"""
    import detect_init
    block, face = name[:-1], name[-1]
    img = os.path.join(args.data, block, f"{face}_col.png")
    out = os.path.join(args.init, f"{name}_init")
    npz = out + ".npz"

    if not os.path.exists(img):
        sys.stderr.write(f"FATAL: {img} missing\n")
        if timing_fh:
            timing_fh.write(f"{name} detect_time=0.0s rc=5 (no-img)\n")
            timing_fh.flush()
        return 5

    # 缓存-skip：--no-skip 关闭时，且 init 已存在且健康，则跳过检测（省时）。
    if not args.no_skip and os.path.exists(npz) and _init_sane(npz):
        print(f"{name}: init exists & sane -> skip detect (use --no-skip to force)")
        if timing_fh:
            timing_fh.write(f"{name} detect_time=0.0s rc=0 (cached)\n")
            timing_fh.flush()
        return 0

    argv = ["--img", img, "--out", out,
            "--p", str(args.p), "--q", str(args.q),
            "--device", "cuda", "--force"]
    if args.ann_dir:
        ann = os.path.join(args.ann_dir, f"{face}_ann.png")
        if os.path.exists(ann):
            argv += ["--ann", ann]

    t0 = time.perf_counter()
    rc = _invoke(detect_init, argv)
    dt = time.perf_counter() - t0
    if timing_fh:
        timing_fh.write(f"{name} detect_time={dt:.1f}s rc={rc}\n")
        timing_fh.flush()
    return rc


def phase_board(name, args):
    """Phase 2: 板位 / 树心 / 环梯 (board_place_paper)。CPU，快速。

    缓存-skip：npz 已存在且 sec34_version 匹配则跳过。历史 npz 无该字段 ->
    不跳过，按 Sec 3.4 判据链重新估计板位（全量重跑，无静默兜底）。
    Phase 1 的 detect_init 已内联完成板位, 故即使 --no-skip 也不强制
    Phase 2 用无方向场路径覆盖（2026-11-07）。
    """
    import numpy as np
    npz = os.path.join(args.init, f"{name}_init.npz")
    if not args.no_skip and os.path.exists(npz):
        try:
            d = np.load(npz)
            import board_place_paper as _bp
            done = ("sec34_version" in d.files
                    and int(d["sec34_version"]) == _bp.SEC34_VERSION)
            if done:
                print(f"{name}: Sec 3.4 chain v{_bp.SEC34_VERSION} present "
                      f"-> skip (use --no-skip to force)")
                return 0
        except Exception:
            pass
    import board_place_paper
    argv = ["--init", args.init, "--samples", name]
    # 2026-11-07：不再给 board_place_paper 传 --force。
    # Phase 1 的 detect_init 已内联完成 Sec 3.4/3.5 板位（带方向场、尺度种子
    # 锚定相位周期 T_det）并写入 pith_model=1；Phase 2 的独立 main 走的是
    # 【无方向场】的曲线半径阶梯，会重算 pith/T 并覆盖它。实测 --no-skip
    # 强制重算时把对齐后的 T=24.4px 覆盖成 20.0px、树心从 (432,74) 挪到
    # (365,116)，重新引入相位—径向尺度失配。board_place_paper 自带幂等守卫
    # （sec34_version 命中即跳过）本就是为防止这次覆盖，这里让它生效。
    # 需要显式重做板位时，单独运行 `python board_place_paper.py --force`。
    return _invoke(board_place_paper, argv)


def phase_polish(name, args, timing_fh):
    """Phase 3: 相位抛光 + 颜色重建 (phase_c)。"""
    import phase_c
    argv = ["--samples", name,
            "--init", args.init, "--data", args.data, "--out", args.out,
            "--iters", str(args.iters),
            "--magpct", str(args.magpct), "--quiet", "--device", "cuda:0"]
    # 批量执行默认传 --no-fig：phase_c 的 _mpl_usable() 会短路返回，连 matplotlib
    # 子进程探测都不启动（每个进程省下一次解释器启动；结果与"探测失败后禁用出图"
    # 一致，两张 npz 完全不受影响）。需要四联图 <NAME>_polish.png 时加 --figs。
    if not args.figs:
        argv.append("--no-fig")
    t0 = time.perf_counter()
    rc = _invoke(phase_c, argv)
    dt = time.perf_counter() - t0
    if timing_fh:
        timing_fh.write(f"{name} phase_time={dt:.1f}s rc={rc}\n")
        timing_fh.flush()
    return rc


def run_sample(name, args, timing_fh):
    """对一个面依次执行所选阶段。返回首个失败阶段的 rc（0=全过）。"""
    if args.phase in (1, "all"):
        rc = phase_detect(name, args, timing_fh)
        if rc != 0:
            return rc
    if args.phase in (2, "all"):
        rc = phase_board(name, args)
        if rc != 0:
            sys.stderr.write(f"WARN: board_place failed {name} (rc={rc})\n")
            return rc
    if args.phase in (3, "all"):
        rc = phase_polish(name, args, timing_fh)
        if rc != 0:
            return rc
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="Nindel 木材纹理反演 — 三阶段统一入口 "
                    "(Phase1 detect / Phase2 board / Phase3 polish)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例: python main.py --samples H11A --phase all --no-skip --quiet")
    ap.add_argument("--samples", nargs="+", required=True,
                    help="面 id 列表, 如 H11A H11B ... H11F")
    ap.add_argument("--data", default="obs_eval/obs",
                    help="含 <BLOCK>/<F>_col.png 的根目录 (detect 读照片, phase_c 兜底)")
    ap.add_argument("--init", default="init_fields",
                    help="init npz 目录 (detect 写, board 原地改写, phase_c 读)")
    ap.add_argument("--out", default="c_out",
                    help="phase_c 输出目录 (polished/color npz; polish.png 需 --figs)")
    ap.add_argument("--ann-dir", default=None,
                    help="可选: <BLOCK>/<F>_ann.png 目录, 仅用于检测后 F1 报告(不导向选择)")
    ap.add_argument("--phase", type=str, default="all",
                    help="阶段选择: 1 / 2 / 3 / all (默认 all)")
    ap.add_argument("--iters", type=int, default=500, help="polish 迭代次数")
    ap.add_argument("--magpct", type=float, default=50, help="参考相位保留阈值")
    ap.add_argument("--p", type=int, default=80, help="弯曲 Gabor 半宽 p")
    ap.add_argument("--q", type=int, default=80, help="弯曲 Gabor 半宽 q")
    ap.add_argument("--no-skip", action="store_true",
                    help="强制真实检测, 即便 init 已缓存(报告阶段计时需开)")
    ap.add_argument("--quiet", action="store_true",
                    help="静默模式: 透传给 phase_c (detect_init 暂不支持 --quiet)")
    ap.add_argument("--figs", action="store_true",
                    help="phase_c: 生成四联调试图 <NAME>_polish.png（默认关闭=向 phase_c "
                         "传 --no-fig，跳过 matplotlib 子进程探测；批量执行保持默认即可，"
                         "需要 polish.png 时显式开）")
    ap.add_argument("--timing-file", default=None,
                    help="追加写 detect_time / phase_time 到此文件")
    a = ap.parse_args()

    # 归一化 phase 为 "all" 或 int(1/2/3)
    if a.phase != "all":
        try:
            a.phase = int(a.phase)
            if a.phase not in (1, 2, 3):
                ap.error("--phase 必须是 1 / 2 / 3 / all")
        except ValueError:
            ap.error("--phase 必须是 1 / 2 / 3 / all")

    timing_fh = open(a.timing_file, "a") if a.timing_file else None
    fail = 0
    try:
        for name in a.samples:
            rc = run_sample(name, a, timing_fh)
            if rc != 0:
                fail += 1
                sys.stderr.write(f"FATAL: {name} failed (rc={rc})\n")
    finally:
        if timing_fh:
            timing_fh.close()
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
