#!/bin/bash
# Third holdout H3 (experiments/PLAN_ext_1208.md, test H1): features, turns, fine-tuned pose, codes from the saved codebooks,
# then the pairwise MLAVL trained on the main set (3 seeds, Technique + Execution) and evaluated on H3.
# Same steps as scripts/phase7g_y26.sh without the COCO-pose branch. Nothing in the main WDSF folders is written.
#   nohup bash scripts/ext_1208_h3.sh 1 > logs/ext1208/h3.log 2>&1 &
cd ~/Workspace_Hyundo/breaking-judge; source scripts/env.sh
GPU=${1:-1}; [[ $GPU == 2 ]] && { echo "GPU 2 is forbidden"; exit 1; }
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
Y=/data/mlavl/datasets/wdsf_h3 V=/data/mlavl/videos/wdsf_h3 Z=/data/mlavl/features/WDSF_H3 W=/data/mlavl/features/WDSF
mkdir -p $Z logs/ext1208
P="nice -n 10 $MLAVL_PY -I tools/battle"
$P/extract_features.py --videos $V --out $Z
$P/extract_features_pamfn.py extract --set wdsf_h3 --tm_dim 64 --audio_sr 32000 --fbank_sr 32000
export WDSF_F=$Z WDSF_D=$Y WDSF_V=$V
$P/wdsf_turn_detector.py segment
for f in choreo2_ft_upper choreo2_ft_lower; do ln -sf $W/$f.pt $Z/$f.pt; done
$P/criteria_validity.py beats
WDSF_YOLO_WEIGHTS=/data/mlavl/ckpt_live/yolo_brace/ft1/weights/best.pt WDSF_TRACK_TAG=_ft $P/wdsf_track_pose.py track
WDSF_TRACK_TAG=_ft $P/wdsf_track_pose.py select
WDSF_POSE_TAG=2_ft $P/choreo_memory.py encode
unset WDSF_F WDSF_D WDSF_V
run() { [ -f logs/wdsf/hold3_$1_$2_s$3/summary.json ] || nice -n 10 $MLAVL_PY ours/wdsf_holdout.py --holdout h3 --name hold3_$1_$2_s$3 --feat $1 --target $2 --seed $3 > logs/wdsf/hold3_$1_$2_s$3.log 2>&1; }
for s in 0 1 2; do for t in Technique Execution; do run vq2_ft $t $s & done; done; wait
for t in Technique Execution; do nice -n 10 $MLAVL_PY ours/wdsf_holdout.py --holdout h3 --target $t --eval vq2_ft; done
echo "[$(date)] done"
