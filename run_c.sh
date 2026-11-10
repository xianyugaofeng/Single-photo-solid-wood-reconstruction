#!/bin/bash
# C-stage runner. Run from /home/gast/pjj/Automatic_inference:
#   bash run_c.sh
# Layout expected: ./data/*.png  ./init_fields/*_init.npz  -> ./c_out/
cd /home/gast/pjj/Automatic_inference
# 显式 mokume 环境解释器（2026-10-30，路径已远程实测可用）。
# 非交互 shell 里 `conda activate` 常不可用，改用绝对路径调用。
PY=/home/gast/wzy/anaconda3/envs/mokume/bin/python
[ -x "$PY" ] || { echo "FATAL: mokume python not found at $PY"; exit 7; }

# GPU guard: the pipeline REQUIRES a GPU (paper Sec 4 ran on an RTX 2080; this
# node has 4090/3090). detect_init uses the GPU for the curved-Gabor
# accumulation and phase_c for the field polish -- fail fast, never silently
# fall back to CPU (a CPU run of a 750px face takes ~90 min instead of minutes).
"$PY" - <<'PYEOF' || { echo "FATAL: torch.cuda.is_available() is False -- no GPU visible"; exit 8; }
import sys, torch
if not torch.cuda.is_available():
    sys.exit(1)
print("[gpu-guard] " + torch.cuda.get_device_name(0), flush=True)
PYEOF
"$PY" phase_c.py --synth || { echo "GATE 2a FAILED, stop"; exit 1; }
# direct full-resolution field polish (paper Sec 3.5/3.6); 500 iters
# 无正则项（论文结论：TV/单调/高斯平滑均无效；--tv 已删除）
"$PY" phase_c.py --samples H18E H03A --iters 500
# "$PY" phase_diag.py --samples H18E H03A   # (phase_diag.py 不在代码树里，暂注释)
