#!/bin/bash
#SBATCH --job-name=ddco_3sp_m1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=160G
#SBATCH --time=24:00:00

set -euo pipefail
cd "$(dirname "$0")"

: "${TRAIN_STEP:?Set TRAIN_STEP to the checkpoint number}"
python simulation.py --train-step "$TRAIN_STEP" --dt-fs "${DT_FS:-10.0}" --steps "${T_STEPS:-500}" --save-every "${SAVE_EVERY:-5}"
