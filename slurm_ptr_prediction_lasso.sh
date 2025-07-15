#!/bin/bash
#SBATCH --job-name=PTR_prediction
#SBATCH --partition=student_project
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/dev/null     # Disable SLURM default output file
#SBATCH --error=/dev/null      # Disable SLURM default error file

EMBED_FILE="/s/project/ml4rg_students/2025/project01/group04/data/esm2/esm2_t33_650M_UR50D_embeddings_1024.tsv"
TABLE_FILE="/s/project/ml4rg_students/2025/project01/group04/data/paper/Table_EV3.tsv"

EMBED_BASENAME=$(basename "$EMBED_FILE" .tsv)
TABLE_BASENAME=$(basename "$TABLE_FILE" .tsv)

LOG_DIR="../sh_logs"
mkdir -p "$LOG_DIR"

LOG_FILE="${LOG_DIR}/PTR_lasso_${EMBED_BASENAME}__${TABLE_BASENAME}_${SLURM_JOB_ID}.log"

# Redirect both stdout and stderr to the same log file
exec > "$LOG_FILE" 2>&1

python ptr_prediction_lasso.py "$EMBED_FILE" "$TABLE_FILE"
