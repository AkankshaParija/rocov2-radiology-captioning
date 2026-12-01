#!/bin/bash
# Downloads the ROCOv2 parquet files (~19 GB) and the three models (~13 GB), with retries:
# writes to /scratch fail intermittently (errno 14), and each retry resumes where it stopped.
# Finishes by READING every parquet file completely to prove nothing is corrupt.
#SBATCH --job-name=download --partition=rtx --account=courses --qos=course
#SBATCH --time=02:00:00 --cpus-per-task=4 --mem=16G --output=download_%j.out
set -eo pipefail
source ./config.sh && source "$VENV/bin/activate"
python - <<'PY'
import glob, os, time
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

data_dir = os.environ["ROCOV2_DATA"]

def get(what, **kw):
    for a in range(1, 41):
        try:
            path = snapshot_download(max_workers=2, **kw)
            print(f"OK {what} -> {path}", flush=True)
            return path
        except Exception as e:
            print(f"[retry {a}/40] {what}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(15)
    raise SystemExit(f"FAILED to download {what}")

get("dataset", repo_id="eltorio/ROCOv2-radiology", repo_type="dataset", local_dir=data_dir)
for m in ["google/vit-base-patch16-224-in21k", "stanford-crfm/BioMedLM", "microsoft/deberta-xlarge-mnli"]:
    get(m, repo_id=m)

expected = {"train": 59962, "validation": 9904, "test": 9927}
for split, n_exp in expected.items():
    files = sorted(glob.glob(f"{data_dir}/data/{split}-*.parquet"))
    n = 0
    for f in files:
        n += pq.read_table(f, columns=["image_id"]).num_rows
        pq.ParquetFile(f).read()          # full read: raises if any file is corrupt
    print(f"{split}: {len(files)} files, {n} rows (expected {n_exp})", flush=True)
    assert n == n_exp, f"{split} row count mismatch"
PY
echo DOWNLOAD DONE
