#!/bin/bash
# 用 GPU 0/2 并行对 H18 六个面跑 detect_init（带 --ann 用于事后评分挑选最佳示例）。
cd /home/gast/pjj/Automatic_inference
PY=/home/gast/wzy/anaconda3/envs/mokume/bin/python
faces=(A B C D E F)
gpus=(0 2)
for i in "${!faces[@]}"; do
  f=${faces[$i]}; g=${gpus[$((i%2))]}
  CUDA_VISIBLE_DEVICES=$g $PY detect_init.py \
      --img  obs_eval/obs/H18/${f}_col.png \
      --ann  obs_eval/obs/H18/${f}_ann.png \
      --out  init_fields/H18${f}_init --force \
      > init_fields/H18${f}_init.log 2>&1 &
  if (( (i+1) % 2 == 0 )); then wait; fi   # 每 2 个一波（GPU 0/2）
done
wait
echo ALL_DONE > init_fields/H18_all.log
