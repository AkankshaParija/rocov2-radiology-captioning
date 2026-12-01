#!/bin/bash
# Generates test captions with the trained model and scores them ImageCLEF-style.
#SBATCH --job-name=rocov2_eval --partition=rtx --account=courses --qos=course
#SBATCH --gres=gpu:2g.48gb:1 --time=04:00:00 --cpus-per-task=8 --mem=64G
#SBATCH --output=eval_%j.out
set -eo pipefail
source ./config.sh && source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python "$CODE/predict.py" --model_dir "$WORK/run/final" --out_csv "$HOME/rocov2_official_baseline/preds_test_greedy.csv" --data_dir "$ROCOV2_DATA"
python "$CODE/evaluate.py" "$HOME/rocov2_official_baseline/preds_test_greedy.csv"
echo ALL DONE
