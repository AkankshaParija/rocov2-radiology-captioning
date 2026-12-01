#!/bin/bash
#SBATCH --job-name=setup --partition=rtx --account=courses --qos=course
#SBATCH --time=01:30:00 --cpus-per-task=4 --mem=16G --output=setup_%j.out
# Python 3.11 env on scratch (system python is 3.9). Submit with: sbatch 01_setup_env.sh
source ./config.sh
export PIP_CACHE_DIR="$WORK/pip_cache" CONDA_PKGS_DIRS="$WORK/conda_pkgs"   # keep caches off the 10 GB /home quota
source /etc/profile >/dev/null 2>&1
module load conda/miniforge3
conda create -y -p "$WORK/py311" python=3.11
"$WORK/py311/bin/python" -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# versions tested end-to-end on 2026-11-19 (transformers 5.x breaks VisionEncoderDecoder + GPT-2)
pip install "transformers==4.46.3" "accelerate==1.1.1" "datasets==3.1.0" "numpy<2.3" pillow sentencepiece \
            rouge-score pycocoevalcap bert-score nltk
python -c "import torch, transformers, datasets; print('torch', torch.__version__, 'cuda build', torch.version.cuda, '| transformers', transformers.__version__)"
echo "ENV READY: $VENV"
