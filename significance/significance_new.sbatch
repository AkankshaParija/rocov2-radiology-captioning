#!/bin/bash
# Significance tests for Exp 4 (last GPT-2 layers) and Exp 5 (1b + Exp 2), vs 1b and Exp 2.
# Kaggle outputs (unfreeze1/2/4, prof_exp23_cap, prof_exp23_capb1) live in $WORK/exp_data/kaggle_new.
# Submit from ~/dl_exps after job 18085:  sbatch --dependency=afterany:18085 significance_new.sbatch
#SBATCH --job-name=signif2 --partition=rtx --account=courses --qos=course
#SBATCH --gres=gpu:2g.48gb:1 --time=03:00:00 --cpus-per-task=4 --mem=48G
#SBATCH --output=signif2_%j.out
set -eo pipefail
source ~/rocov2_official_baseline/config.sh && source "$VENV/bin/activate"
export EXP_DATA="$WORK/exp_data:$WORK/exp_out" EXP_WORK="$WORK/exp_out" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export SIG_NAME=significance_exp45
export ONLY=cap_prompt,exp2,unfreeze1,unfreeze2,unfreeze4,exp2_ft1,exp2_ft2,exp2_ft4,exp2_cap,exp2_capb1
python -u ~/dl_exps/significance_tests.py
echo "JOB DONE: $WORK/exp_out/significance_exp45"
