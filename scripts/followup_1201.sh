#!/bin/bash
# Follow-up 2026-12-01 (experiments/PLAN_followup_1201.md): F1 unseen seeds, F2 10-seed swap, F3 continuous pose (no codebook).
# 24 runs round-robin over GPUs 0/1/3 (never 2), 3 at a time per GPU, 3 threads each. Then the fixed evaluations.
cd ~/Workspace_Hyundo/breaking-judge; source scripts/env.sh
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
mkdir -p logs/final
# F3 feature (CPU, minutes; skipped if done)
[ -d /data/mlavl/features/WDSF/pc2_ft ] || WDSF_POSE_TAG=2_ft nice -n 10 $MLAVL_PY -I tools/battle/choreo_memory.py cont
JOBS=()
for s in 3 4 5 6 7 8 9; do JOBS+=("vq2_ft_Technique_s$s $s --feat vq2_ft"); done
for s in 3 4 5 6 7 8 9; do JOBS+=("m1_swap_Technique_s$s $s --feat vq2_ft --feat_ablate swap"); done
for s in 0 1 2 3 4 5 6 7 8 9; do JOBS+=("pc2_ft_Technique_s$s $s --feat pc2_ft"); done
GPUS=(0 1 3)
echo "[$(date)] ${#JOBS[@]} jobs, commit $(git rev-parse --short HEAD)"
for k in 0 1 2; do
  g=${GPUS[$k]}
  for ((i = k; i < ${#JOBS[@]}; i += 3)); do echo "$g ${JOBS[$i]}"; done \
    | xargs -P 3 -L 1 bash -c 'g=$0 name=$1 s=$2; shift 2; [ "$g" = 2 ] && exit 1;
        [ -f logs/wdsf/$name/summary.json ] || CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g nice -n 10 $MLAVL_PY ours/train_wdsf_pair.py \
          --name $name --target Technique --seed $s "$@" > logs/wdsf/$name.log 2>&1' &
done
wait
echo "[$(date)] runs done"
echo "== F1: seeds 3-9 ensemble vs rule"
$MLAVL_PY ours/eval_pair.py $(for s in 3 4 5 6 7 8 9; do echo logs/wdsf/vq2_ft_Technique_s$s; done)
echo "== F2 (primary, one-sided) and F3 (two-sided): 10-seed ensembles"
$MLAVL_PY tools/battle/ablation_eval.py --base vq2_ft_Technique --abl m1_swap_Technique pc2_ft_Technique \
  --seeds 0 1 2 3 4 5 6 7 8 9 --out followup_1201_eval.json
echo "== F3 reference: pc2_ft 10-seed ensemble vs rule; base 10-seed ensemble vs rule"
$MLAVL_PY ours/eval_pair.py $(for s in 0 1 2 3 4 5 6 7 8 9; do echo logs/wdsf/pc2_ft_Technique_s$s; done)
$MLAVL_PY ours/eval_pair.py $(for s in 0 1 2 3 4 5 6 7 8 9; do echo logs/wdsf/vq2_ft_Technique_s$s; done)
echo "[$(date)] follow-up done"
