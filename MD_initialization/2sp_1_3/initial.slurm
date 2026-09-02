#!/bin/bash

#SBATCH --account=YOUR_ALLOCATION
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --time=24:00:00
#SBATCH --job-name=md_initialization
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --partition=YOUR_PARTITION

set -euo pipefail

module purge
module load YOUR_MPI_MODULE
module load YOUR_LAMMPS_DEPENDENCIES

LAMMPS_EXEC="${LAMMPS_EXEC:-lmp}"

srun --kill-on-bad-exit=1 \
    -n "$SLURM_NTASKS" \
    "$LAMMPS_EXEC" -in initial.in

