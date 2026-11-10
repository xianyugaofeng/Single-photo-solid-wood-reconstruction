#!/bin/bash
# run_polish_render.sh -- 从 init npz 出发做「抛光(phase_c) + 渲染(render_figs)」，
#   并在 bash 层实现缓存-skip：
#
#   * 若 <INIT>/<NAME>_init.npz 已存在且【完整健康】（detect 的 d_init 合理
#     + board 的 pith 已落盘），则【跳过环检测与板位估计】，直接用它做
#     抛光 + 渲染——省去最贵的 GPU 检测与重复的板位估计，可安全重跑。
#   * 否则先跑完整三阶段（detect -> board -> polish）再渲染。
#   * --no-skip 或 npz 缺失/不完整：强制重跑完整流水线。
#
# 这样既尊重论文三阶段，又让"已有 npz 就别重算"在 bash 上可见、可控。
#
# 用法：
#   GPUS="0 1 2" bash run_polish_render.sh H11A H11B H11C   # 若干面
#   GPUS="0 1 2" bash run_polish_render.sh H18              # 整块六面
#   bash run_polish_render.sh H11A --no-skip                # 强制重算
#   bash run_polish_render.sh H11A --out c_out --figdir figs
#
# 产物：c_out/<NAME>_polished.npz, <NAME>_color.npz, <NAME>_polish.png
#       figs/<NAME>_gabor_phase.png, <NAME>_detected_rings.png
set -u
cd /home/gast/pjj/Automatic_inference
PY=/home/gast/wzy/anaconda3/envs/mokume/bin/python
[ -x "$PY" ] || { echo "FATAL: mokume python not found at $PY"; exit 7; }
# 减少 CUDA 显存碎片导致的 OOM（批量 rfft2 峰值 ~1GB）
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

GPUS=${GPUS:-"0 1 2"}
INIT=${INIT:-init_fields}
OUT=${OUT:-c_out}
FIGDIR=${FIGDIR:-figs}
DATA=${DATA:-obs_eval/obs}
ITERS=${ITERS:-500}
NO_SKIP=${NO_SKIP:-0}
mkdir -p "$INIT" "$OUT" "$FIGDIR"

# --- 命令行：位置参数 = 面 id（H18 -> H18A..H18F）；其余为可选 flag ---
POS=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --no-skip) NO_SKIP=1; shift;;
    --out)    OUT="$2";    shift 2;;
    --init)   INIT="$2";   shift 2;;
    --figdir) FIGDIR="$2"; shift 2;;
    --data)   DATA="$2";   shift 2;;
    --iters)  ITERS="$2";  shift 2;;
    *) POS+=("$1"); shift;;
  esac
done
FLIST=()
for p in "${POS[@]:-H18}"; do
  if [ "${#p}" -eq 3 ]; then
    for F in A B C D E F; do FLIST+=("${p}${F}"); done
  else
    FLIST+=("$p")
  fi
done
# 与 run_pipeline.sh 一致：用数值判断，不能用 ${var:+word}
# （":+" 判"非空"，字符串 "0" 非空，会误报 off 并误带 --no-skip）
if [ "${NO_SKIP:-0}" -eq 1 ]; then _skip_txt=off; else _skip_txt=on; fi
echo "[launcher] faces: ${FLIST[*]}  (skip-if-npz-ready=$_skip_txt)"

# --- npz_ready: npz 存在且【detect+board 都已落盘且健康】才视为可复用 ---
#   detect: d_init 有限且 |d|p50 < 0.3*min(H,W)（退化初场判据，与 main.py 一致）
#   board : sec34_version 命中（Sec 3.4 判据链产物；值同 board_place_paper.SEC34_VERSION）
npz_ready() {
  local npz=$1
  [ -f "$npz" ] || return 1
  "$PY" - <<PYEOF
import numpy as np, sys
try:
    d = np.load("$npz")
    files = d.files
    if "d_init" not in files:
        sys.exit(1)
    di = np.asarray(d["d_init"])
    if not (np.isfinite(di).all() and np.nanmedian(np.abs(di)) < 0.3*min(di.shape)):
        sys.exit(1)
    ready = "sec34_version" in files and int(d["sec34_version"]) == 1
    sys.exit(0 if ready else 1)
except Exception:
    sys.exit(1)
PYEOF
}

# --- 逐面：选空闲卡轮转；skip 决定跑 phase 3 还是 phase all；随后渲染 ---
GPU_ARR=($GPUS); n=${#GPU_ARR[@]}; slot=0
for name in "${FLIST[@]}"; do
  NPZ="$INIT/${name}_init.npz"
  COL="$DATA/${name:0:3}/${name:3}_col.png"
  gpu=${GPU_ARR[$((slot % n))]} ; slot=$((slot+1))
  # 数值判断（同 run_pipeline.sh）：默认不强制 --no-skip，仅显式传入时强制
  skip_arg=()
  if [ "${NO_SKIP:-0}" -eq 1 ]; then skip_arg=(--no-skip); fi

  if [ "$NO_SKIP" = "1" ] || ! npz_ready "$NPZ"; then
    echo "=== $name: npz missing/incomplete or --no-skip -> FULL pipeline (detect+board+polish) ==="
    CUDA_VISIBLE_DEVICES=$gpu "$PY" main.py --samples "$name" --data "$DATA" \
        --init "$INIT" --out "$OUT" --phase all --iters "$ITERS" --quiet --figs \
        "${skip_arg[@]}"
  else
    echo "=== $name: npz ready -> SKIP detect+board, polish+render only ==="
    CUDA_VISIBLE_DEVICES=$gpu "$PY" main.py --samples "$name" --data "$DATA" \
        --init "$INIT" --out "$OUT" --phase 3 --iters "$ITERS" --quiet --figs
  fi

  # --- 渲染：相位响应图 + 年轮检测叠加图（与 detect/交付链完全一致）---
  COLARG=""
  [ -f "$COL" ] && COLARG="--col $COL"
  "$PY" render_figs.py --npz "$NPZ" $COLARG \
      --outdir "$FIGDIR" --tag "$name" --ring-method auto
done
echo "[run_polish_render] DONE. polish -> $OUT/   figs -> $FIGDIR/"
