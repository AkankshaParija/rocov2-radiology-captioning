"""Replication of the official ROCOv2 caption-prediction baseline.

Source: Rückert et al., "ROCOv2: Radiology Objects in COntext Version 2", Scientific Data 11:688
(2024), section "Caption Prediction", Tables 2-3. Reported on the ROCOv2 test split:
BERTScore 0.6264, ROUGE 0.2352, BLEU 0.1772, METEOR 0.0821, CIDEr 0.2026, BLEURT 0.3113.

What the paper specifies (and we follow):
  * Vision encoder-decoder model (HF VisionEncoderDecoderModel)
  * encoder: google/vit-base-patch16-224-in21k   decoder: stanford-crfm/BioMedLM (2.7B, GPT-2 arch)
  * 2 epochs, batch size 2, gradient accumulation 2, max sequence length 128 tokens
  * Adafactor optimizer, fp16 mixed precision, HuggingFace Transformers
What the paper does NOT specify (our assumptions, logged in run_config.json):
  * learning rate (HF default 5e-5), schedule (HF default linear), warm-up (none)
  * an EOS token appended to each caption so the model learns to stop
  * decoding settings (see predict.py)

Usage (single GPU):
  python train.py --out_dir $WORK/rocov2_baseline
  # tiny local check with small models:
  python train.py --out_dir /tmp/x --decoder gpt2 --max_train 64 --max_eval 16 --epochs 1
"""
import argparse, json, os, sys, time
import torch
# PyTorch >= 2.6 refuses to unpickle numpy objects in our OWN checkpoint files (rng_state.pth etc.)
# when resuming; these files were written by this script, so loading them fully is safe.
_torch_load = torch.load
def _trusted_load(*a, **k):
    k["weights_only"] = False
    return _torch_load(*a, **k)
torch.load = _trusted_load
from datasets import load_dataset
from transformers import (AutoTokenizer, ViTImageProcessor, VisionEncoderDecoderModel,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)
from transformers.trainer_utils import get_last_checkpoint
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_utils import load_split as load_parquet_split, retry

p = argparse.ArgumentParser()
p.add_argument("--out_dir", required=True)
p.add_argument("--dataset", default="eltorio/ROCOv2-radiology")
p.add_argument("--data_dir", default=os.environ.get("ROCOV2_DATA"), help="folder with data/*.parquet (read into memory)")
p.add_argument("--encoder", default="google/vit-base-patch16-224-in21k")
p.add_argument("--decoder", default="stanford-crfm/BioMedLM")
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--batch_size", type=int, default=2)
p.add_argument("--grad_accum", type=int, default=2)
p.add_argument("--max_len", type=int, default=128)
p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="fp16")
p.add_argument("--grad_checkpointing", action="store_true", help="saves memory, ~30%% slower")
p.add_argument("--save_steps", type=int, default=5000)
p.add_argument("--workers", type=int, default=8)
p.add_argument("--max_train", type=int, default=None)
p.add_argument("--max_eval", type=int, default=None)
p.add_argument("--streaming_smoke", action="store_true", help="local test: stream a few rows instead of downloading")
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)


def load_split(split, n):
    if args.streaming_smoke:
        from datasets import Dataset
        rows = list(load_dataset(args.dataset, split=split, streaming=True).take(n))
        return Dataset.from_list(rows).cast(load_dataset(args.dataset, split=split, streaming=True).features)
    if args.data_dir:
        return load_parquet_split(split, args.data_dir, n)
    ds = load_dataset(args.dataset, split=split)
    return ds.select(range(min(n, len(ds)))) if n else ds


train_ds = load_split("train", args.max_train)
val_ds = load_split("validation", args.max_eval)
print(f"train {len(train_ds)}  validation {len(val_ds)}")

tok = AutoTokenizer.from_pretrained(args.decoder)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
proc = ViTImageProcessor.from_pretrained(args.encoder)

model = VisionEncoderDecoderModel.from_encoder_decoder_pretrained(args.encoder, args.decoder)
start_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
model.config.decoder_start_token_id = start_id
model.config.pad_token_id = tok.pad_token_id
model.config.eos_token_id = tok.eos_token_id
model.generation_config.decoder_start_token_id = start_id
model.generation_config.pad_token_id = tok.pad_token_id
model.generation_config.eos_token_id = tok.eos_token_id
if args.grad_checkpointing:
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
n_params = sum(p.numel() for p in model.parameters())
print(f"parameters: {n_params/1e9:.2f}B (all trainable)")


def collate(rows):
    imgs = [r["image"].convert("RGB") for r in rows]
    pix = proc(images=imgs, return_tensors="pt").pixel_values
    caps = [r["caption"].strip() + tok.eos_token for r in rows]
    enc = tok(caps, max_length=args.max_len, truncation=True, padding="longest", return_tensors="pt")
    labels = enc.input_ids.masked_fill(enc.attention_mask == 0, -100)
    # keep the EOS that we appended even though pad == eos
    lengths = enc.attention_mask.sum(1)
    for i, L in enumerate(lengths):
        labels[i, L - 1] = enc.input_ids[i, L - 1]
    return {"pixel_values": pix, "labels": labels}


targs = Seq2SeqTrainingArguments(
    output_dir=args.out_dir,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size * 2,
    gradient_accumulation_steps=args.grad_accum,
    learning_rate=args.lr,
    optim="adafactor",
    fp16=args.precision == "fp16",
    bf16=args.precision == "bf16",
    eval_strategy="epoch",
    save_strategy="steps",
    save_steps=args.save_steps,
    save_total_limit=1,
    logging_steps=50,
    report_to="none",
    remove_unused_columns=False,
    dataloader_num_workers=args.workers,
    seed=args.seed,
)
with open(os.path.join(args.out_dir, "run_config.json"), "w") as fh:
    json.dump(vars(args) | {"n_params": n_params, "decoder_start_token_id": start_id,
                            "assumptions": ["lr=HF default 5e-5, linear decay, no warmup",
                                            "EOS appended to captions"]}, fh, indent=2)

class RetryTrainer(Seq2SeqTrainer):
    """Checkpoint writes to /scratch can fail transiently (errno 14): retry instead of crashing."""
    def _save_checkpoint(self, *a, **k):
        return retry(lambda: super(RetryTrainer, self)._save_checkpoint(*a, **k), "checkpoint save")


trainer = RetryTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                         data_collator=collate)
def last_complete_checkpoint(d):
    """A crash mid-save leaves a half-written checkpoint; trainer_state.json is written last,
    so a checkpoint without it is incomplete and is removed instead of resumed from."""
    import glob, shutil
    good = []
    for c in glob.glob(os.path.join(d, "checkpoint-*")):
        if os.path.isfile(os.path.join(c, "trainer_state.json")):
            good.append(c)
        else:
            print("removing incomplete checkpoint", c)
            shutil.rmtree(c, ignore_errors=True)
    return max(good, key=lambda c: int(c.rsplit("-", 1)[1])) if good else None


last = last_complete_checkpoint(args.out_dir) if os.path.isdir(args.out_dir) else None
if last:
    print("resuming from", last)
t0 = time.time()
trainer.train(resume_from_checkpoint=last)
print(f"training done in {(time.time()-t0)/3600:.2f} h")
final = os.path.join(args.out_dir, "final")
retry(lambda: trainer.save_model(final), "final model save")
retry(lambda: (tok.save_pretrained(final), proc.save_pretrained(final)), "tokenizer save")
with open(os.path.join(args.out_dir, "log_history.json"), "w") as fh:
    json.dump(trainer.state.log_history, fh, indent=2)
print("saved final model to", final)
