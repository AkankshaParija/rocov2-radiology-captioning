#!/bin/bash
# Trains the baseline on one 48 GB GPU slice. Resumes automatically from the last checkpoint,
# so if it hits the 36 h limit just submit it again.
#SBATCH --job-name=rocov2_train --partition=rtx --account=courses --qos=course
#SBATCH --gres=gpu:2g.48gb:1 --time=12:00:00 --cpus-per-task=8 --mem=160G
#SBATCH --output=train_%j.out
set -eo pipefail
source ./config.sh && source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi
python "$CODE/train.py" --out_dir "$WORK/run" --data_dir "$ROCOV2_DATA" --workers 4 ${EXTRA_ARGS}
