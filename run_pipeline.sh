#!/bin/bash
# run_pipeline.sh -- Nindel 单照片反演（严格对齐论文 Sec 1 / 3.4 / 3.6）。
#
# 论文设定：每个木块只用【一张】切面板照片（<BLOCK>/<FACE>_col.png）反演出
# 【一个】3D 实体木纹模型。不存在「六面分别反演再按观测面误差选最优」这一步
# ——那是为适配 Mokume 数据集六面照片引入的工程折中，2026-11-07 已取消。
#
# 流程（每张照片）：曲变 Gabor 检测（Sec 3.2-3.3）-> 树心投影与环尺度
#   （Sec 3.4，环阶梯 + 初值邻域 brute-force，无相位相干重拟合）-> 初场
#   （Sec 3.5）-> 相位抛光 d（Sec 3.6 Eq.8，Adam lr=0.03 / 500 epochs，无正则）
#   -> 固定 d 重建逐环 RGB 颜色图（Sec 3.6 两阶段分离）。
#
# 只读取观测面 obs/<BLOCK>/[A-F]_col.png；斜切面 / CT / 标注是 EVAL-ONLY，
# 必须放在 eval/，启动守卫见拟合目录里出现即 exit 9。
#
# 用法：
#   bash run_pipeline.sh --blocks-file train_blocks.txt           # 每块默认 A 面
#   FACE=C bash run_pipeline.sh --blocks-file test_blocks.txt --out eval_out
#   bash run_pipeline.sh --faces "H03A H11C H18E"                # 显式单面名
#   bash run_pipeline.sh H18 H03A                                # 位置参数
#   --face C 等价于 FACE=C；--faces 优先级最高。
#
# 并行层不改变算法：stride=1, p=q=80, iters=500, lr=0.03, 750x735,
# 直接全分辨率 3D 场；每进程由 CUDA_VISIBLE_DEVICES 绑定一张物理卡（进程内 cuda:0）。
cd /home/gast/pjj/Automatic_inference
# 显式 mokume 环境解释器（2026-10-30）：不再依赖 `conda activate`（非交互
# shell 里 conda 函数常不可用，且 envs 路径不在默认位置）。路径已在远程实测
# 可用（numpy 2.4.4 + PIL）。若路径变动，改这一行即可。
PY=/home/gast/wzy/anaconda3/envs/mokume/bin/python
[ -x "$PY" ] || { echo "FATAL: mokume python not found at $PY"; exit 7; }

# 任何未设置的变量被引用时，脚本立即退出并报告unbound variable
set -u
# GPUS：要使用的物理GPU索引，以空格分隔（默认：全部三块）
# 在共享节点上，请将其指向空闲的GPU
# 该节点拥有：0 = RTX 4090, 1 = RTX 4090 D, 2 = RTX 3090（每块显存 24GB）
# 尤其是GPU 2(RTX 3090) 有时仍会被之前的任务占用（占用约 17GB）。
# 下面的空闲显存守卫是非致命（NON-FATAL）的（run_test.sh / run_eval.sh 风格）：
# 它会剔除任何明显处于忙碌状态的请求 GPU（空闲显存小于 MIN_FREE_GB，默认 6GB），
# 从而避免忙碌的显卡导致我们OOM显存溢出，但它绝不会在每块卡都显示出部分空闲显存时中止整个运行 
# 它只是尽最大努力使用请求的集合，并让每波（per-wave）重试机制来吸收任何OOM错误
# 在每一波运行前都会重新检查。单个面的任务峰值显存约4GB，因此6GB绰绰有余
# 例如： GPUS="0 1"   bash run_pipeline.sh H18     # 强制使用这两块空闲显卡
#        GPUS="0 1 2" bash run_pipeline.sh H18     # 使用全部三块（忙碌的会被剔除）
# 每个任务通过 CUDA_VISIBLE_DEVICES 固定绑定到【一块】物理 GPU 上，
# 因此同一波中的各个面绝不会争抢同一块显卡（前提是该卡确实是空闲的）。

# :-，意味着GPUS=""也会落到默认值
GPUS=${GPUS:-"0 1 2"}
# bash会按IFS默认空格/Tab/换行做word splitting，把"0 1 2"拆成三个词
GPU_ARR=($GPUS)
# ${#arr[@]}返回数组元素个数
GPU_COUNT=${#GPU_ARR[@]}

# --- pick_free_gpus: from the requested list, keep only GPUs that currently
#     have at least $2 GB free (queried via nvidia-smi, which reports MiB so we
#     x1024). A single face job peaks ~4GB; if a card is busy with a prior run
#     (~17GB held) it would OOM, so we simply skip it instead of crashing. Falls
#     back to the requested list if nvidia-smi is unavailable.
#     NOTE: it returns the picked list on stdout; it must NOT call exit() here --
#     this runs inside $(...) and a subshell exit would be swallowed by the
#     caller. The caller checks for an EMPTY result and exits itself. ---
pick_free_gpus() {
  local want=($1) need_gb=${2:-20}
  local need_mib=$(( need_gb * 1024 ))
  local info
  info=$(timeout 15 nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null)
  if [ -z "$info" ]; then echo "${want[*]}"; return 0; fi
  local picked="" g freegb
  for g in "${want[@]}"; do
    freegb=$(printf '%s\n' "$info" | awk -F', ' -v idx="$g" -v need="$need_mib" '$1==idx && ($2+0)>=need {print $2}')
    [ -n "$freegb" ] && picked="$picked $g"
  done
  picked="${picked# }"
  echo "$picked"   # empty if none qualify -- caller must handle
}

# --- argument parsing: optional flags; leftover positionals = block list ---
BFILE=""
DATA_ROOT=${DATA_ROOT:-obs_eval/obs}
INIT=${INIT:-init_fields}
OUT=${OUT:-c_out}
NO_SKIP=0
FACE=${FACE:-A}          # 论文：每个木块只用一张照片，默认 A 面
FACES=""                 # 显式单面名列表（如 "H03A H11C"），优先级最高
POS=()
while [ "$#" -gt 0 ]; do
  case "$1" in
    --blocks-file) BFILE="$2"; shift 2;;
    --out)         OUT="$2"; shift 2;;
    --data-root)   DATA_ROOT="$2"; shift 2;;
    --init)        INIT="$2"; shift 2;;
    --face)        FACE="$2"; shift 2;;
    --faces)       FACES="$2"; shift 2;;
    --no-skip)     NO_SKIP=1; shift;;
    *) POS+=("$1"); shift;;
  esac
done
if [ -n "$FACES" ]; then
  BLOCKS="$FACES"
elif [ -n "$BFILE" ]; then
  BLOCKS=$(grep -vE '^[[:space:]]*(#|$)' "$BFILE" | tr '\n' ' ')
else
  BLOCKS="${POS[*]}"
  [ -z "$BLOCKS" ] && BLOCKS="H18"
fi
mkdir -p "$INIT" "$OUT"

# --- GPU guard: the pipeline REQUIRES a GPU and fails fast (never silently
#     falls back to CPU, which would take ~90 min/face instead of minutes). ---
"$PY" - <<'PYEOF' || { echo "FATAL: torch.cuda.is_available() is False -- no GPU visible"; exit 8; }
import os, sys, torch
os.environ.pop("CUDA_VISIBLE_DEVICES", None)   # see ALL physical GPUs
if not torch.cuda.is_available():
    sys.exit(1)
print("[gpu-guard] total physical GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print("  ", i, torch.cuda.get_device_name(i))
PYEOF

NPHYS=$("$PY" -c "import os,torch; os.environ.pop('CUDA_VISIBLE_DEVICES',None); print(torch.cuda.device_count())")
for g in "${GPU_ARR[@]}"; do
  if [ "$g" -ge "$NPHYS" ]; then
    echo "FATAL: GPUS references GPU $g but only $NPHYS visible (index out of range)"; exit 8
  fi
done
# --- free-memory guard (run_test.sh / run_eval.sh style: honour GPUS, do NOT
#     hard-fail). Drop any requested GPU that is obviously busy (< MIN_FREE_GB
#     free) so a card occupied by a prior/neighbour run won't OOM us, but NEVER
#     abort the whole script when every card shows *some* free memory -- just
#     best-effort use the requested set and let the per-wave retry (below) absorb
#     any OOM. Re-checked before EVERY wave so a job that starts after this
#     snapshot is handled. A face job peaks ~4GB, so a 6GB floor is ample
#     headroom. ---
MIN_FREE_GB=${MIN_FREE_GB:-6}
select_gpus() { pick_free_gpus "$GPUS" "$MIN_FREE_GB"; }
FREE=$(select_gpus)
if [ -z "$FREE" ]; then
  echo "[launcher] WARN: none of requested GPUs {$GPUS} have >= ${MIN_FREE_GB}GB free right now;" >&2
  echo "            best-effort using all requested GPUs {$GPUS} (per-wave retry absorbs OOMs)." >&2
  FREE=$GPUS
elif [ "$FREE" != "$GPUS" ]; then
  echo "[launcher] dropping busy GPU(s); using: ${FREE}  (requested: ${GPUS})"
fi
GPUS=$FREE; GPU_ARR=($GPUS); GPU_COUNT=${#GPU_ARR[@]}
echo "[launcher] using GPUs: ${GPUS}  (concurrency = $GPU_COUNT per wave; re-checked each wave)"

# --- protocol guard: refuse if any oblique-cut / CT / annotation sits in the
#     fitting data dir. These are eval-only; they must live in eval/, never in
#     the face dir fed to the fitting. ---
guard_obs_dir() {
  local d="$1"
  shopt -s nullglob
  local bad
  bad=("$d"/cut*_col.png "$d"/vol_ct*.npz "$d"/*_ann.png)
  shopt -u nullglob
  if [ ${#bad[@]} -gt 0 ]; then
    echo "PROTOCOL VIOLATION: eval-only asset(s) found in fitting data dir $d:" >&2
    printf '  %s\n' "${bad[@]}" >&2
    echo "Oblique cut / CT / manual annotation must live in eval/, not here." >&2
    exit 9
  fi
}

# --- face list: ONE photograph per block -> ONE 3D model -----------------
# 论文 Sec 1/3：「a single photograph of the tangential plane」。不再对 A..F
# 六面各自反演再按观测面误差选模（2026-11-07 取消）。块名 + FACE 组成单面名；
# 若传入的本身已是单面名（H03A）则原样使用。
FLIST=()
for B in $BLOCKS; do
  # 单面名 = 字母块号 + 数字 + 面字母（如 H03A）；块名（H03/B01）则补 FACE
  if [[ "$B" =~ ^[A-Za-z][0-9]+[A-F]$ ]]; then
    name="$B"; blk="${B%?}"
  else
    name="${B}${FACE}"; blk="$B"
  fi
  guard_obs_dir "$DATA_ROOT/$blk"
  FLIST+=("$name")
done
N=${#FLIST[@]}
if [ "$N" -eq 0 ]; then
  echo "FATAL: no faces to process (check BLOCKS and $DATA_ROOT)"; exit 5
fi
echo "[launcher] $N single-photo inversion(s) -> one model each (FACE=$FACE): ${FLIST[*]}"

# run one face's full 3-phase inversion (detect -> board -> phase) on GPU slot $2.
# main.py pins itself via CUDA_VISIBLE_DEVICES below and writes detect_time /
# phase_time into $OUT/_pipeline_timing.txt (format matches measure_table3.py).
run_face() {
  local name=$1 slot=$2
  # 必须用数值判断：${NO_SKIP:+"--no-skip"} 在 NO_SKIP=0 时也会展开
  # （":+" 判的是"非空"而非"非零"，字符串 "0" 非空），导致默认就强制
  # 重算、init_fields 里已有的 sane npz 被无条件忽略（2026-11-04 修复）。
  local -a skip_arg=()
  if [ "${NO_SKIP:-0}" -eq 1 ]; then
    skip_arg=(--no-skip)
  fi
  CUDA_VISIBLE_DEVICES=${GPU_ARR[$slot]} "$PY" main.py \
      --samples "$name" --data "$DATA_ROOT" --init "$INIT" --out "$OUT" \
      --timing-file "$OUT/_pipeline_timing.txt" "${skip_arg[@]}" \
      --iters 500 --magpct 50 --quiet --figs
}

# --- waves: GPU_COUNT faces at a time; each face = all 3 phases via main.py ---
# (board/ring placement is CPU-cheap and runs inside each face process, so it
#  overlaps with other faces' GPU work instead of being a separate serial pass.)
# Re-check free GPUs before EVERY wave and RETRY a wave if a job dies (a
# late-starting neighbour job can cause CUDA OOM even on a GPU that looked free
# at startup) instead of aborting the whole run -- run_test.sh / run_eval.sh
# style. `i` is a persistent index so windows never skip or duplicate a face
# even if the available GPU count changes between waves. ---
: > "$OUT/_pipeline_timing.txt"
i=0; retries=0
while [ "$i" -lt "$N" ]; do
  GPUS_THIS=$(select_gpus)
  if [ -z "$GPUS_THIS" ]; then
    echo "[launcher] all requested GPUs busy right now; waiting 30s (retry $((retries+1)))..." >&2
    sleep 30; retries=$((retries+1))
    [ "$retries" -ge 6 ] && { echo "FATAL: GPUs stayed busy -- aborting"; exit 8; }
    continue
  fi
  GPU_ARR=($GPUS_THIS); n=${#GPU_ARR[@]}
  end=$((i+n)); [ "$end" -gt "$N" ] && end=$N
  pids=(); slot=0; fail=0
  for ((j=i; j<end; j++)); do
    ( run_face "${FLIST[j]}" "$slot" ) &
    pids+=($!)
    slot=$((slot+1))
  done
  for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
  if [ "$fail" -gt 0 ]; then
    retries=$((retries+1))
    if [ "$retries" -ge 5 ]; then
      echo "FATAL: window [$i,$end) failed $retries times -- stopping (output would be partial)" >&2
      echo "       (per-face rc is in $OUT/_pipeline_timing.txt)" >&2
      # 不在此 exit：末尾还要把已完成面的两张方法示意图渲染并纳入结果。
      # 记录失败状态，渲染阶段结束后仍以 rc=6 退出（失败语义不变）。
      PIPELINE_FAILED=1
      break
    fi
    echo "WARN: $fail main.py face job(s) failed on GPUs {$GPUS_THIS}; re-selecting and retrying window [$i,$end) (attempt $retries)" >&2
    sleep 10; continue   # retry the SAME window on fresh GPUs
  fi
  retries=0; i=$end
done

# --- 无选模：每张照片产出的模型就是该块的唯一交付结果 ------------------
# 2026-11-07 取消 select_block.py（按 foldfrac / final_rmse 从六面挑最优）。
# 论文没有任何「从多个拟合结果里挑一个」的步骤；final_rmse→0 是构造性的，
# 用它选模既无信息量，又把 foldfrac<0.01 / ring_w>=10 这类自定义门槛变成了
# 事实上的超参。foldfrac / roughfrac / basin_jump 仍逐面打印，但只作诊断。

# --- 渲染方法示意图（串行、CPU、快）：相位响应图 + 年轮检测叠加图 ---
# render_figs.py 复用 detect_init 的检测（与 npz / 评分完全一致），产出：
#   $OUT/figs/<NAME>_gabor_phase.png     Gabor 相位响应（论文风格色条 + 虚线环边界）
#   $OUT/figs/<NAME>_detected_rings.png  检测到的年轮曲线（叠加在彩色照片上）
# 并通过 --extra-outdir 额外镜像一份到 $OUT/，与 phase_c 的 <NAME>_polish.png、
# <NAME>_recon.png 等产物并列纳入结果；已有图的位置与文件名均不变。
# 抛光四联图 (_polish.png) 仍由 phase_c 在 --figs 下生成（见 run_face）。
# 注意：即使前段 wave 失败（PIPELINE_FAILED=1），这里仍会为已有 npz 的面出图。
mkdir -p "$OUT/figs"
for name in "${FLIST[@]}"; do
  NPZ="$INIT/${name}_init.npz"
  [ -f "$NPZ" ] || continue
  blk="${name%?}"; f="${name: -1}"
  COL="$DATA_ROOT/${blk}/${f}_col.png"
  COLARG=""
  [ -f "$COL" ] && COLARG="--col $COL"
  "$PY" render_figs.py --npz "$NPZ" $COLARG \
      --outdir "$OUT/figs" --extra-outdir "$OUT" \
      --tag "$name" --ring-method auto
done
echo "[launcher] figures -> $OUT/figs/ + $OUT/  (gabor_phase + detected_rings)"
if [ "${PIPELINE_FAILED:-0}" -eq 1 ]; then
  echo "[launcher] pipeline had failures; figures generated for available faces (rc=6)" >&2
  exit 6
fi

# --- Sec 4.2 体积验证（CPU、串行、逐面） --------------------------------
# volume_validate.py 只装配本次拟合出的量，不重新反演；每个单面模型产出
# <NAME>_volume_report.json / _closure.png / _sideview.png / _tau_fit.png。
# 输出统一放 $OUT/volume（远程 /home/gast/pjj 内，脚本自带路径守卫）。
VOL_DIR="$OUT/volume"
mkdir -p "$VOL_DIR"
VOL_FAIL=0
for name in "${FLIST[@]}"; do
  "$PY" volume_validate.py --name "$name" --init "$INIT" --color "$OUT" \
      --out "$VOL_DIR" --deform polished || VOL_FAIL=$((VOL_FAIL+1))
done
if [ "$VOL_FAIL" -gt 0 ]; then
  echo "[launcher] WARN: $VOL_FAIL volume validation(s) failed" >&2
fi
echo "[launcher] volume validation -> $VOL_DIR"
echo "[launcher] DONE. Timing in $OUT/_pipeline_timing.txt"
