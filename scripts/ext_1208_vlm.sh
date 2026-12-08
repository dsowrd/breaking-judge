#!/bin/bash
# Zero-shot video-language-model judge (experiments/PLAN_ext_1208.md, tests V1-V2). One process per GPU, resumable.
#   nohup bash scripts/ext_1208_vlm.sh > logs/ext1208/vlm.log 2>&1 &          # main set on GPUs 0 and 3, then holdouts
#   SETS="h3" GPUS="0" bash scripts/ext_1208_vlm.sh                            # one set (H3 needs scripts/ext_1208_h3.sh turns first)
cd ~/Workspace_Hyundo/breaking-judge; source scripts/env.sh
export HF_HOME=/data/mlavl/cache/hf HF_HUB_OFFLINE=1 USE_HUB_KERNELS=0 OMP_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
VLM_PY=/data/mlavl/envs/vlm/bin/python
NAME=${NAME:-q3vl8b} MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct} FRAMES=${FRAMES:-32}
read -ra G <<< "${GPUS:-0 3}"
mkdir -p logs/ext1208 logs/vlm
for S in ${SETS:-wdsf wdsf22 y26}; do
  T=""; [[ $S == wdsf22 ]] && T="--targets total"      # 2022 events: overall only (plan)
  for i in "${!G[@]}"; do
    [[ ${G[$i]} == 2 ]] && { echo "GPU 2 is forbidden"; exit 1; }
    CUDA_VISIBLE_DEVICES=${G[$i]} nice -n 10 $VLM_PY -I tools/battle/vlm_judge.py run --set $S --name $NAME --model $MODEL \
      --frames $FRAMES $T --shard $i --nshards ${#G[@]} ${LIMIT:+--limit $LIMIT} > logs/ext1208/vlm_${NAME}_${S}_$i.log 2>&1 &
  done
  wait
  $VLM_PY -I tools/battle/vlm_judge.py collect --set $S --name $NAME
done
echo "[$(date)] done"
