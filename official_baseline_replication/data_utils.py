"""Load ROCOv2 splits straight from the downloaded parquet files into memory.

The HPC's Lustre /scratch intermittently fails large writes (OSError errno 14), so we avoid
`datasets`' arrow cache entirely: files are only READ. The parquet files carry the HF feature
metadata, so the `image` column still decodes to PIL images.
"""
import glob, os, time


def load_split(split, data_dir, n=None):
    import pyarrow as pa, pyarrow.parquet as pq
    from datasets import Dataset
    files = sorted(glob.glob(os.path.join(data_dir, "data", f"{split}-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no {split}-*.parquet in {data_dir}/data")
    table = pa.concat_tables([pq.read_table(f) for f in files])
    if n:
        table = table.slice(0, n)
    return Dataset(table)


def retry(fn, what, attempts=8, wait=20):
    """Retry an operation that writes to flaky storage."""
    for a in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:   # not just OSError: safetensors reports errno 14 as SafetensorError
            print(f"[retry] {what} failed (attempt {a}/{attempts}): {type(e).__name__}: {e}", flush=True)
            if a == attempts:
                raise
            time.sleep(wait)
