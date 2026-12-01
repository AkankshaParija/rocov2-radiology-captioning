#!/bin/bash
# Quick checks on the LOGIN node (takes seconds). Then submits a 5-minute GPU test job.
source "$(dirname "$0")/config.sh"
echo "== storage =="; df -h "$HOME" "$WORK" 2>/dev/null
echo "== python / conda / modules =="; which python3; python3 --version; which conda 2>/dev/null
(module avail 2>&1 | grep -i -E "python|cuda|anaconda|miniconda" | head -20) 2>/dev/null
echo "== submitting GPU test job =="
sbatch --partition=rtx --account=courses --qos=course --gres=gpu:2g.48gb:1 --time=00:10:00 \
  --cpus-per-task=2 --mem=8G --output="$WORK/logs/check_%j.out" --wrap='
nvidia-smi
echo "--- internet from compute node? ---"
curl -sI https://huggingface.co | head -1 || echo "NO INTERNET on compute node"
curl -sI https://pypi.org/simple/ | head -1 || echo "NO PyPI on compute node"
df -h '"$WORK"'
'
echo "Now run:  squeue -u \$USER   and, when it finished:  cat $WORK/logs/check_*.out"
