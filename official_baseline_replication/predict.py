"""Generate captions for the ROCOv2 test split with a trained VisionEncoderDecoder model.

The ROCOv2 paper does not state its decoding settings. Default here is greedy decoding
(the HF default) with max 128 new tokens; --num_beams / --no_repeat_ngram can be changed,
and each setting writes its own CSV so they can be compared.

Usage: python predict.py --model_dir $WORK/rocov2_baseline/final --out_csv $WORK/preds_greedy.csv
"""
import argparse, csv, os, time
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, ViTImageProcessor, VisionEncoderDecoderModel

p = argparse.ArgumentParser()
p.add_argument("--model_dir", required=True)
p.add_argument("--out_csv", required=True)
p.add_argument("--dataset", default="eltorio/ROCOv2-radiology")
p.add_argument("--data_dir", default=os.environ.get("ROCOV2_DATA"), help="folder with data/*.parquet")
p.add_argument("--split", default="test")
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--max_new_tokens", type=int, default=128)
p.add_argument("--num_beams", type=int, default=1)
p.add_argument("--no_repeat_ngram", type=int, default=0)
p.add_argument("--max_n", type=int, default=None)
p.add_argument("--streaming_smoke", action="store_true")
p.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="fp16")
args = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.precision if dev == "cuda" else "fp32"]
tok = AutoTokenizer.from_pretrained(args.model_dir)
proc = ViTImageProcessor.from_pretrained(args.model_dir)
model = VisionEncoderDecoderModel.from_pretrained(args.model_dir, torch_dtype=dtype).to(dev).eval()

if args.streaming_smoke:
    rows = list(load_dataset(args.dataset, split=args.split, streaming=True).take(args.max_n or 16))
elif args.data_dir:
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from data_utils import load_split
    rows = load_split(args.split, args.data_dir, args.max_n)
else:
    ds = load_dataset(args.dataset, split=args.split)
    rows = ds.select(range(args.max_n)) if args.max_n else ds

gen_kwargs = dict(max_new_tokens=args.max_new_tokens, num_beams=args.num_beams, do_sample=False)
if args.no_repeat_ngram:
    gen_kwargs["no_repeat_ngram_size"] = args.no_repeat_ngram
os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
t0, n = time.time(), len(rows)
out_rows = []                      # kept in memory; written once at the end (flaky /scratch writes)
with torch.no_grad():
    for s in range(0, n, args.batch_size):
        batch = [rows[i] for i in range(s, min(s + args.batch_size, n))]
        pix = proc(images=[r["image"].convert("RGB") for r in batch], return_tensors="pt").pixel_values.to(dev, dtype)
        out = model.generate(pixel_values=pix, **gen_kwargs)
        caps = tok.batch_decode(out, skip_special_tokens=True)
        out_rows += [[r["image_id"], r["caption"], c.strip()] for r, c in zip(batch, caps)]
        if (s // args.batch_size) % 20 == 0:
            print(f"  {s + len(batch)}/{n}  ({(time.time()-t0)/60:.1f} min)", flush=True)


def write_csv():
    with open(args.out_csv, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image_id", "ground_truth", "generated"]); w.writerows(out_rows)


import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_utils import retry
retry(write_csv, "write predictions csv")
print("wrote", args.out_csv, len(out_rows), "rows, settings:", gen_kwargs)
