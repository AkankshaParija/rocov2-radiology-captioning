#!/bin/bash
# Paired significance tests over every test_predictions.csv in exp_data (Exp 1) and exp_out (Exp 2/3).
# Submit from ~/dl_exps:  sbatch significance.sbatch
#SBATCH --job-name=signif --partition=rtx --account=courses --qos=course
#SBATCH --gres=gpu:2g.48gb:1 --time=02:00:00 --cpus-per-task=4 --mem=48G
#SBATCH --output=signif_%j.out
set -eo pipefail
source ~/rocov2_official_baseline/config.sh && source "$VENV/bin/activate"
export EXP_DATA="$WORK/exp_data:$WORK/exp_out" EXP_WORK="$WORK/exp_out" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -u ~/dl_exps/significance_tests.py
echo "JOB DONE: $WORK/exp_out/significance"
