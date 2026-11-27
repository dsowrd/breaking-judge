#!/bin/bash
# Final M1 (experiments/PLAN_final_1127.md): breaking ablations, Technique, vq2_ft, seeds 0-2, + base seed 0 rerun check.
# 16 runs round-robin over GPUs 0/1/3 (never 2), 3 at a time per GPU, 3 threads each. Then the fixed evaluation.
cd ~/Workspace_Hyundo/breaking-judge; source scripts/env.sh
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
mkdir -p logs/final
JOBS=("m1_base_Technique_s0 0")
for ab in swap shuffle upper lower; do for s in 0 1 2; do JOBS+=("m1_${ab}_Technique_s$s $s --feat_ablate $ab"); done; done
for s in 0 1 2; do JOBS+=("m1_no_text_graph_Technique_s$s $s --ablate no_text_graph"); done
GPUS=(0 1 3)
echo "[$(date)] ${#JOBS[@]} jobs, commit $(git rev-parse --short HEAD)"
for k in 0 1 2; do
  g=${GPUS[$k]}
  for ((i = k; i < ${#JOBS[@]}; i += 3)); do echo "$g ${JOBS[$i]}"; done \
    | xargs -P 3 -L 1 bash -c 'g=$0 name=$1 s=$2; shift 2; [ "$g" = 2 ] && exit 1;
        [ -f logs/wdsf/$name/summary.json ] || CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g nice -n 10 $MLAVL_PY ours/train_wdsf_pair.py \
          --name $name --feat vq2_ft --target Technique --seed $s "$@" > logs/wdsf/$name.log 2>&1' &
done
wait
echo "[$(date)] runs done"
$MLAVL_PY tools/battle/ablation_eval.py --base vq2_ft_Technique \
  --abl m1_swap_Technique m1_shuffle_Technique m1_upper_Technique m1_lower_Technique m1_no_text_graph_Technique na_vq2_ft_Technique
$MLAVL_PY -c "
import pandas as pd
a=pd.read_csv('logs/wdsf/vq2_ft_Technique_s0/predictions.csv'); b=pd.read_csv('logs/wdsf/m1_base_Technique_s0/predictions.csv')
k=['competition','battle_id','round']; m=a.merge(b,on=k)
print('base s0 rerun check: rounds', len(m), 'max |pred diff|', (m.pred_x-m.pred_y).abs().max(),
      'acc stored', ((m.pred_x>0)==(m.margin_x>0)).mean(), 'rerun', ((m.pred_y>0)==(m.margin_x>0)).mean())"
echo "[$(date)] M1 done"
