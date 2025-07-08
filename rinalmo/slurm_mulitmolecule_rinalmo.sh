#!/bin/bash
#SBATCH --job-name=PTR_prediction_rinalmo
#SBATCH --partition=student_project
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/dev/null     # Disable SLURM default output file
#SBATCH --error=/dev/null      # Disable SLURM default error file

LOG_DIR="../sh_logs"
mkdir -p "$LOG_DIR"

LOG_FILE="${LOG_DIR}_${SLURM_JOB_ID}.log"
exec > "$LOG_FILE" 2>&1

python rinalmo/multimolecule_rinalmo.py
