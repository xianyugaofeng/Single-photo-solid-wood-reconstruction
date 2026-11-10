#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Mokume 斜切面验证驱动（eval 侧，独立于 run_pipeline.sh 拟合链）
#
# 约束：
#   * 全部样本共用同一组作者硬编码平面参数，平面参数直接复用，不推断、
#     不按样本估计（由 cube_volume_align.py 的常量保证）。
#   * 虚拟切割使用 256x256 坐标 LUT，遍历每个像素，从 cube_vol[z,x,y] 采样。
#   * 当前反演结果装配成 cube_vol，轴序 z,x,y、范围 [-0.5,0.5) 与数据集
#     立方体坐标系一致。
#   * 覆盖数据集内全部 cut 资产与全部切面像素；缺反演结果的样本整幅
#     status=4 并如实记录，不伪造颜色、不跳过像素。
#   * 只读 cut*_col.png / *_init.npz / *_color.npz；cut / vol_ct / *_ann
#     属 EVAL-ONLY，绝不进入拟合链（run_pipeline.sh 的 guard_obs_dir 仍生效）。
#
# 路径硬规则（2026-11-05）：只在 /home/gast/pjj 下操作，禁止 /tmp。
#
# Usage:
#   bash run_cube_volume_eval.sh                      # 默认参数
#   SHARED_FIT=H18A CUBE_SIZE=256 bash run_cube_volume_eval.sh
#   DATASET=/home/gast/pjj/Automatic_inference/MokumeDataset \
#     INIT=/.../sec34_h18/init_fields COLOR=/.../sec34_h18 \
#     OUT=/home/gast/pjj/pjj_work/verify/cube_volume_eval \
#     bash run_cube_volume_eval.sh
# ---------------------------------------------------------------------------
set -euo pipefail

PY="${PY:-/home/gast/wzy/anaconda3/envs/mokume/bin/python}"
ROOT="${ROOT:-/home/gast/pjj/Automatic_inference}"
DATASET="${DATASET:-$ROOT/MokumeDataset}"
INIT="${INIT:-/home/gast/pjj/pjj_work/verify/sec34_h18/init_fields}"
COLOR="${COLOR:-/home/gast/pjj/pjj_work/verify/sec34_h18}"
OUT="${OUT:-/home/gast/pjj/pjj_work/verify/cube_volume_eval}"
SHARED_FIT="${SHARED_FIT:-}"          # 留空 = 每块用自己的 <BLOCK><FACE> 反演结果
FACE="${FACE:-A}"
SCOPE="${SCOPE:-cut-assets}"          # cut-assets | all-blocks
CUTS="${CUTS:-all}"                   # all | cut1 | cut2
CUBE_SIZE="${CUBE_SIZE:-256}"
Z_CHUNK="${Z_CHUNK:-16}"
DEFORM="${DEFORM:-polished}"

# --- 路径守卫：禁止 /tmp 与 /home/gast/pjj 之外的绝对路径 -------------------
for p in "$DATASET" "$INIT" "$COLOR" "$OUT" "$PWD"; do
  case "$p" in
    /tmp|/tmp/*)
      echo "[guard] FATAL: '$p' 指向 /tmp，禁止操作" >&2; exit 9 ;;
    /*)
      case "$p" in
        /home/gast/pjj|/home/gast/pjj/*) : ;;
        *) echo "[guard] FATAL: '$p' 超出 /home/gast/pjj" >&2; exit 9 ;;
      esac ;;
  esac
done
for f in "$INIT" "$COLOR"; do
  if [ ! -d "$f" ]; then
    echo "[guard] FATAL: 目录不存在: $f" >&2; exit 9
  fi
done
if [ ! -f "$ROOT/cube_volume_align.py" ]; then
  echo "[guard] FATAL: 缺少 $ROOT/cube_volume_align.py" >&2; exit 9
fi

# --- 拟合目录隔离：不得混入 eval-only 资产 ---------------------------------
bad="$(find "$INIT" "$COLOR" -maxdepth 1 -type f \
        \( -name 'cut*_col.png' -o -name 'vol_ct*.npz' -o -name '*_ann.png' \) \
        -print 2>/dev/null | head -5 || true)"
if [ -n "$bad" ]; then
  echo "[guard] FATAL: 拟合产物目录混入 EVAL-ONLY 资产:" >&2
  echo "$bad" >&2
  exit 9
fi

mkdir -p "$OUT"
echo "[cube_eval] dataset=$DATASET"
echo "[cube_eval] init=$INIT color=$COLOR out=$OUT"
echo "[cube_eval] scope=$SCOPE cuts=$CUTS face=$FACE cube=${CUBE_SIZE}^3"
if [ -n "$SHARED_FIT" ]; then
  echo "[cube_eval] shared fit declared: $SHARED_FIT (all samples, no estimation)"
else
  echo "[cube_eval] per-block fit: <BLOCK>${FACE} (missing -> status=4)"
fi

args=(
  --dataset-root "$DATASET"
  --init "$INIT"
  --color "$COLOR"
  --out "$OUT"
  --face "$FACE"
  --scope "$SCOPE"
  --cuts "$CUTS"
  --cube-size "$CUBE_SIZE"
  --z-chunk "$Z_CHUNK"
  --deform "$DEFORM"
)
if [ -n "$SHARED_FIT" ]; then
  args+=(--shared-fit "$SHARED_FIT")
fi
if [ "${SAVE_VOLUME:-0}" = "1" ]; then
  args+=(--save-volume)
fi

cd "$ROOT"
"$PY" cube_volume_align.py "${args[@]}" 2>&1 | tee "$OUT/cube_volume_eval.log"
rc=${PIPESTATUS[0]}
echo "[cube_eval] EXIT=$rc report=$OUT/cube_volume_align_report.json"
exit "$rc"
