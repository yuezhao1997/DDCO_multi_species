#!/bin/bash --login
#SBATCH --job-name=2sp_1_3_m1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=128GB
#SBATCH --time=96:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
EPOCH=${EPOCH:-120000}
export NTRAIN_DIAG=${NTRAIN_DIAG:-100000}
export NTRAIN_CROSS=${NTRAIN_CROSS:-100000}
export PAIR_CHUNK_SIZE=${PAIR_CHUNK_SIZE:-25000}
export SNAPSHOT_REUSE=${SNAPSHOT_REUSE:-10}
export PRINT_EVERY=${PRINT_EVERY:-10}
export SAVE_EVERY=${SAVE_EVERY:-5000}
export NUM_SEP=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
PYTHON_EXEC=${PYTHON_EXEC:-python3}
"$PYTHON_EXEC" train.py "$EPOCH"
