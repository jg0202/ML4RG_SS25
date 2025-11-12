#!/bin/bash
#SBATCH --job-name=ESM-2
#SBATCH --partition=student_project
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00 
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null

MODEL_FOLDER="../esm2_models/esm2_t33_650M_UR50D"

MODEL_BASENAME=$(basename "$MODEL_FOLDER")

LOG_DIR="sh_logs"
mkdir -p "$LOG_DIR"

LOG_FILE="${LOG_DIR}/ESM2_${MODEL_BASENAME}_${SLURM_JOB_ID}.log"

exec > "$LOG_FILE" 2>&1

python esm2/01_esm_2.py "$MODEL_FOLDER" --batch_size 4 

