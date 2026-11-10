#!/bin/bash
# run_eval.sh -- EVALUATION (TESTING) stage, held-out test split only.
#
# This is the counterpart to run_pipeline.sh. It scores ring DETECTION against
# the manual annotations (paper Table 1 protocol: match within 3px) on the 38
# test blocks, and is STRICTLY EVAL-ONLY:
#   * it reads faces from obs_eval/obs/<BLOCK> and annotations from
#     obs_eval/eval/<BLOCK>  (split apart by split_obs_eval.py);
#   * it NEVER runs board_place / phase_c on test blocks, so the test split
#     cannot leak into the method's tuning (the train c_out stays clean).
#     Model selection no longer exists (paper-strict single-photo inversion).
#
# Speed: detection is GPU-bound, so faces are fanned across GPU_COUNT GPUs in
# waves, exactly like the fitting pipeline.
#
# Usage:
#   bash run_eval.sh                 # score the full test split (test_blocks.json)
#   bash run_eval.sh H11 H14         # score a subset of test blocks
#   GPU_COUNT=2 bash run_eval.sh     # cap concurrency
#
# Output: eval_init/<NAME>_init.npz (per-face detection + ann scores) and
#         eval_scores.txt (aggregate mean sensitivity / precision).
cd /home/gast/pjj/Automatic_inference
# 显式 mokume 环境解释器（2026-10-30，路径已远程实测可用）。
# 非交互 shell 里 `conda activate` 常不可用，改用绝对路径调用。
PY=/home/gast/wzy/anaconda3/envs/mokume/bin/python
[ -x "$PY" ] || { echo "FATAL: mokume python not found at $PY"; exit 7; }
set -u
# reduce CUDA memory fragmentation OOMs (the 1024-anchor batched rfft2 peaks ~1GB)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# GPUS: physical GPU indices to use, space-separated (default: all three).
# On a shared node, point this at the FREE gpus, e.g.  GPUS="0 2" bash run_eval.sh
# The free-memory guard (select_gpus, re-checked before every wave) DROPS any
# requested GPU that is obviously busy (< MIN_FREE_GB free, default 6GB) so a
# card occupied by a prior/neighbour run won't OOM us. It is NON-FATAL: if every
# card shows *some* free memory but none clear the floor, we best-effort use the
# requested set and let the per-wave retry absorb any OOM (run_test.sh style).
GPUS=${GPUS:-"0 1 2"}

# --- pick_free_gpus: keep only GPUs with >= $2 GB free (via nvidia-smi, which
#     reports MiB so we x1024); skip busy cards instead of crashing with CUDA
#     OOM. Falls back to requested list if nvidia-smi is unavailable.
#     Returns the picked list on stdout and does NOT exit here (it runs inside
#     $(...) -- a subshell exit would be swallowed); the caller handles an empty
#     result. ---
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
OBS=${OBS:-obs_eval/obs}
EVAL=${EVAL:-obs_eval/eval}
EINIT=eval_init
mkdir -p "$EINIT"

"$PY" - <<'PYEOF' || { echo "FATAL: torch.cuda.is_available() is False -- no GPU visible"; exit 8; }
import os, sys, torch
os.environ.pop("CUDA_VISIBLE_DEVICES", None)
if not torch.cuda.is_available():
    sys.exit(1)
print("[gpu-guard] total physical GPUs:", torch.cuda.device_count())
PYEOF
# --- free-memory guard (run_test.sh style: honour GPUS, do NOT hard-fail).
#     drop any requested GPU that is obviously busy (< MIN_FREE_GB free) so a
#     card occupied by a prior/neighbour run won't OOM us, but NEVER abort the
#     whole script when every card shows *some* free memory -- just best-effort
#     use the requested set and let the per-wave retry (below) absorb any OOM.
#     Re-checked before EVERY wave so a job that starts after this snapshot is
#     handled. detect_init peaks ~1GB, so a 6GB floor is ample headroom. ---
MIN_FREE_GB=${MIN_FREE_GB:-6}
select_gpus() { pick_free_gpus "$GPUS" "$MIN_FREE_GB"; }
FREE=$(select_gpus)
if [ -z "$FREE" ]; then
  echo "[eval] WARN: none of requested GPUs {$GPUS} have >= ${MIN_FREE_GB}GB free right now;" >&2
  echo "       best-effort using all requested GPUs {$GPUS} (per-wave retry absorbs OOMs)." >&2
  FREE=$GPUS
elif [ "$FREE" != "$GPUS" ]; then
  echo "[eval] dropping busy GPU(s); candidates: ${FREE}  (requested: ${GPUS})"
fi
echo "[eval] GPU candidates: ${FREE}  (re-checked before every wave)"

# which blocks to evaluate: explicit args, else the full test split
if [ "$#" -gt 0 ]; then
  BLOCKS="$*"
else
  BLOCKS=$("$PY" -c "import json;print(' '.join(json.load(open('test_blocks.json'))['test_blocks']))")
fi

# build face list, skipping faces whose annotation is missing
FLIST=()
for B in $BLOCKS; do
  for F in A B C D E F; do
    ANN="$EVAL/$B/${F}_ann.png"
    [ -f "$OBS/$B/${F}_col.png" ] && [ -f "$ANN" ] && FLIST+=("$B$F")
  done
done
N=${#FLIST[@]}
echo "[eval] $N annotated faces to score: ${FLIST[*]}"

# Score faces in waves. Re-check free GPUs before each wave and RETRY a wave if
# a job dies (a late-starting neighbour job can cause CUDA OOM even on a GPU that
# looked free at startup) instead of aborting the whole run. `i` is a persistent
# index so windows never skip or duplicate a face even if GPU_COUNT changes.
i=0; retries=0
while [ "$i" -lt "$N" ]; do
  GPUS_THIS=$(select_gpus)
  if [ -z "$GPUS_THIS" ]; then
    echo "[eval] all requested GPUs busy right now; waiting 30s (retry $((retries+1)))..." >&2
    sleep 30; retries=$((retries+1))
    [ "$retries" -ge 6 ] && { echo "FATAL: GPUs stayed busy -- aborting"; exit 8; }
    continue
  fi
  GPU_ARR=($GPUS_THIS); n=${#GPU_ARR[@]}
  end=$((i+n)); [ "$end" -gt "$N" ] && end=$N
  pids=(); slot=0
  for ((j=i; j<end; j++)); do
    name=${FLIST[j]}
    B=${name%?} F=${name: -1}
    IMG="$OBS/$B/${F}_col.png"
    ANN="$EVAL/$B/${F}_ann.png"
    ( CUDA_VISIBLE_DEVICES=${GPU_ARR[$slot]} "$PY" detect_init.py --img "$IMG" \
        --out "$EINIT/${name}_init" --ann "$ANN" --p 80 --q 80 \
        --device cuda --force ) &
    pids+=($!)
    slot=$((slot+1))
  done
  fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
  if [ "$fail" -gt 0 ]; then
    retries=$((retries+1))
    if [ "$retries" -ge 5 ]; then
      echo "FATAL: window [$i,$end) failed $retries times -- stopping (scores would be partial)" >&2
      exit 6
    fi
    echo "WARN: $fail eval detect job(s) failed on GPUs {$GPUS_THIS}; re-selecting and retrying window [$i,$end) (attempt $retries)" >&2
    sleep 10; continue   # retry the SAME window on fresh GPUs
  fi
  retries=0; i=$end
done

# aggregate
"$PY" - "$EINIT" <<'PYEOF' > eval_scores.txt
import sys, numpy as np, os, glob
einit = sys.argv[1]
files = sorted(glob.glob(os.path.join(einit, "*_init.npz")))
sens, prec, names = [], [], []
for f in files:
    try:
        z = np.load(f)
        s = float(z["ann_sens"]); p = float(z["ann_prec"])
    except Exception:
        continue
    sens.append(s); prec.append(p); names.append(os.path.basename(f)[:-8])
ms = float(np.mean(sens)) if sens else 0.0
mp = float(np.mean(prec)) if prec else 0.0
with open("eval_scores.txt", "w") as fh:
    fh.write(f"faces_scored={len(sens)}\n")
    fh.write(f"mean_sensitivity={ms:.4f}\n")
    fh.write(f"mean_precision={mp:.4f}\n")
    for n, s, p in zip(names, sens, prec):
        fh.write(f"  {n} sens={s:.3f} prec={p:.3f}\n")
print(f"[eval] faces={len(sens)} mean sensitivity={ms:.4f} mean precision={mp:.4f} -> eval_scores.txt")
PYEOF
