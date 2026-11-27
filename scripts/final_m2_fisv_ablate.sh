#!/bin/bash
# Final M2 (experiments/PLAN_final_1127.md): Fis-V MLAVL ablations, paper settings.
#   --ablate no_audio | no_text_graph  x  TES, PCS  x  seeds 0-2  = 12 runs, round-robin over GPUs 0/1/3, 4 per GPU.
# Skips a job whose log already ended (has "Maximum resident"). Log: logs/final/m2.log
cd ~/Workspace_Hyundo/breaking-judge
source scripts/env.sh
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
mkdir -p logs/final
JOBS=()
for seed in 0 1 2; do for sc in TES PCS; do for ab in no_audio no_text_graph; do
  done_log=$(grep -l "Maximum resident" logs/stdout/fisv_${sc}_s${seed}_abl_${ab}_*.log 2>/dev/null | head -1)
  [ -n "$done_log" ] && { echo "skip $sc s$seed $ab ($done_log)"; continue; }
  JOBS+=("$seed $sc $ab")
done; done; done
GPUS=(0 1 3)
echo "[$(date)] ${#JOBS[@]} jobs, commit $(git rev-parse --short HEAD)"
for k in 0 1 2; do
  g=${GPUS[$k]}
  [[ "$g" == "2" ]] && exit 1
  for ((i = k; i < ${#JOBS[@]}; i += 3)); do echo "$g ${JOBS[$i]}"; done \
    | xargs -P 4 -L 1 bash -c 'g=$0 seed=$1 sc=$2 ab=$3; SEED=$seed TAG=abl_$ab nice -n 10 bash scripts/run_fisv.sh $sc $g --ablate $ab > /dev/null 2>&1' &
done
wait
echo "[$(date)] M2 done"
