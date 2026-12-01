#!/bin/bash
# Professor's Exp 2 / Exp 3 on one 48 GB GPU slice.
# Submit from ~/dl_exps on the HPC:
#   sbatch --export=ALL,EXP_RUN=exp2 prof_exp23.sbatch
#   sbatch --export=ALL,EXP_RUN=exp3 prof_exp23.sbatch
#   Exp 4 (train last k GPT-2 blocks, continuing from the trained Exp 2):
#   sbatch --export=ALL,EXP_RUN=exp2,UNFREEZE_LAYERS=1 prof_exp23.sbatch   (then 2 and 4)
#SBATCH --job-name=prof_exp23 --partition=rtx --account=courses --qos=course
#SBATCH --gres=gpu:2g.48gb:1 --time=08:00:00 --cpus-per-task=4 --mem=64G
#SBATCH --output=prof_%x_%j.out
set -eo pipefail
source ~/rocov2_official_baseline/config.sh && source "$VENV/bin/activate"
export EXP_DATA="$WORK/exp_data" EXP_WORK="$WORK/exp_out" TOKENIZERS_PARALLELISM=false
mkdir -p "$EXP_WORK"
echo "run: ${EXP_RUN:?set EXP_RUN=exp2 or exp3}"
# GPT-2 is the only new model (DeBERTa for BERTScore is already cached from the replication)
python - <<'PY'
import time
from huggingface_hub import snapshot_download
for a in range(20):
    try:
        print("gpt2 ->", snapshot_download("gpt2", allow_patterns=["*.json", "*.txt", "*.safetensors"])); break
    except Exception as e:
        print("retry", a, e); time.sleep(15)
PY
export HF_HUB_OFFLINE=1
nvidia-smi
python -u ~/dl_exps/prof_exp23.py
echo "JOB DONE: results in $EXP_WORK/prof_exp23*${UNFREEZE_LAYERS:+_ft$UNFREEZE_LAYERS}/$EXP_RUN"
