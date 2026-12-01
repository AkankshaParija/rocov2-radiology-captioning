# ---- EDIT THIS ONE LINE: a folder on scratch/project storage with ~150 GB free ----
export WORK="/scratch/$USER/rocov2_work"
# -----------------------------------------------------------------------------------
export CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_HOME="$WORK/hf_cache"
export VENV="$WORK/venv"
mkdir -p "$WORK/logs" "$HF_HOME"
export HF_HUB_DISABLE_XET=1   # xet downloader crashes on the Lustre scratch (os error 14)
export ROCOV2_DATA="$WORK/rocov2_parquet"   # parquet files, read straight into memory
