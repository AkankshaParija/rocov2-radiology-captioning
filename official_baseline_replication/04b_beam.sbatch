#!/bin/bash
# Same trained model, different decoding: beam search (4 beams, no repeated 3-grams) instead of greedy.
# Tests whether the gap to the paper comes from caption length / decoding. Writes to its own CSV,
# so the greedy results are untouched.
#SBATCH --job-name=rocov2_beam --partition=rtx --account=courses --qos=course
#SBATCH --gres=gpu:2g.48gb:1 --time=04:00:00 --cpus-per-task=8 --mem=64G
#SBATCH --output=beam_%j.out
set -eo pipefail
source ./config.sh && source "$VENV/bin/activate"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
OUT="$HOME/rocov2_official_baseline/preds_test_beam4.csv"
python "$CODE/predict.py" --model_dir "$WORK/run/final" --out_csv "$OUT" --data_dir "$ROCOV2_DATA" \
       --num_beams 4 --no_repeat_ngram 3 --batch_size 32
python "$CODE/evaluate.py" "$OUT"
echo ALL DONE
