#!/bin/bash
#SBATCH --job-name=landau_3sp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=128G
#SBATCH --time=24:00:00

set -euo pipefail
cd "$(dirname "$0")"

python simulation.py --prefactor-mode "${PREFACTOR_MODE:-suggested}" --dt-fs "${DT_FS:-10.0}" --steps "${T_STEPS:-500}" --save-every "${SAVE_EVERY:-5}"
