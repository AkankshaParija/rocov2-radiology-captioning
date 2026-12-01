#!/bin/bash
# Scores the two Kaggle models' test captions (ClipCap, B1) with the same ImageCLEF-style
# evaluate.py used for the replicated baseline, so all rows of the table are comparable.
#SBATCH --job-name=score_kaggle --partition=rtx --account=courses --qos=course
#SBATCH --gres=gpu:2g.48gb:1 --time=01:00:00 --cpus-per-task=4 --mem=32G
#SBATCH --output=score_kaggle_%j.out
set -eo pipefail
source ./config.sh && source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1
python "$CODE/evaluate.py" "$CODE/kaggle_preds/clipcap_clip_vitb32.csv" "$CODE/kaggle_preds/b1_clipcap_biomedclip.csv"
echo SCORING DONE
