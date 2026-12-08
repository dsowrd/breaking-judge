#!/bin/bash
# Extension 2026-12-08 (experiments/PLAN_ext_1208.md), setup only: no GPU, no labels read.
#   1. third holdout H3 (Hong Kong Asian Championship + Paris World Championships 2026): match + download 32 videos (720p)
#   2. conda env for the video-language model baseline at /data/mlavl/envs/vlm (root disk is nearly full)
#   3. model weights into /data/mlavl/cache/hf
#   nohup bash scripts/ext_1208_setup.sh > logs/ext1208/setup.log 2>&1 &
cd ~/Workspace_Hyundo/breaking-judge; source scripts/env.sh
set -u
H=/data/mlavl/datasets/wdsf_h3 V=/data/mlavl/videos/wdsf_h3 E=/data/mlavl/envs/vlm
mkdir -p $V logs/ext1208

echo "[$(date)] H3 videos"
$MLAVL_PY -I tools/battle/wdsf_h3_prep.py | head -3
HEIGHT=720 OUT=$V bash tools/battle/download_brace_videos.sh $(cat $H/video_ids.txt)

echo "[$(date)] conda env $E"
if [ ! -x $E/bin/python ]; then
  /home/irl/anaconda3/bin/conda create -y -q -p $E python=3.11
  $E/bin/python -m pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
  $E/bin/python -m pip install -q "transformers>=4.57" accelerate "qwen-vl-utils>=0.0.14" av pandas pillow "huggingface_hub[cli]"
fi
$E/bin/python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"

export HF_HOME=/data/mlavl/cache/hf
for m in ${VLM_MODELS:-Qwen/Qwen3-VL-8B-Instruct}; do
  echo "[$(date)] weights $m"
  $E/bin/huggingface-cli download $m --quiet > /dev/null || $E/bin/hf download $m > /dev/null
  du -sh $HF_HOME/hub/models--${m//\//--}
done
df -h / /data | tail -2
echo "[$(date)] done"
