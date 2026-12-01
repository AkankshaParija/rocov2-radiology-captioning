# %% [markdown]
# # Baseline: ClipCap on ROCOv2 (frozen GPT-2 + Transformer mapper)
#
# Re-implementation of ClipCap (Mokady, Hertz & Bermano, 2021, arXiv:2111.09734) in its
# **frozen-language-model** configuration ("Ours; Transformer"), trained on ROCOv2.
#
# * Image encoder (frozen): `ENCODER = "clip_vitb32"` = the original ClipCap encoder
#   (CLIP ViT-B/32), or `"biomedclip"` = our B1 (medical encoder, same everything else).
# * Mapping network (the only trained part): Transformer mapper, 8 layers, 8 heads,
#   prefix length K = 10 (paper, Sec. 4 "Implementation details").
# * Language model: GPT-2 small, frozen.
# * Training as in the paper: 10 epochs, batch 40, AdamW, lr 2e-5, 5000 warmup steps.
# * Captions capped at 64 GPT-2 tokens (our EDA: median caption is 17 words).
# * Decoding: beam search (3 beams) with no-repeat-3-gram.
# * Metrics on the official test split: BLEU-1..4, ROUGE-L, CIDEr, BERTScore.
#
# Model selection uses validation loss only; the test set is used once at the end.
#
# Runtime on a Kaggle T4: about 1 hour with ENCODER="clip_vitb32" (includes ~17 min
# to embed all images), about 40 min with "biomedclip" if the cached embeddings from the
# k-NN notebook are attached as input.

# %%
import os, subprocess, sys
if os.path.isdir("/kaggle/working") or os.path.isdir("/content"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "open_clip_torch", "datasets>=2.18", "pycocoevalcap", "bert-score"], check=False)

# %%
import json, math, time, random, glob, csv
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

# ---------------- config ----------------
RUN_ENCODERS = ["clip_vitb32", "biomedclip"]   # trained one after the other in a single run
ENCODER = RUN_ENCODERS[0]    # "clip_vitb32" (original ClipCap) or "biomedclip" (our B1)
MAPPER = "transformer"       # "transformer" (paper's frozen-GPT-2 default) or "mlp"
PREFIX_LEN = 10
MAPPER_LAYERS = 8
MAX_TOKENS = 64
EPOCHS = 10
BATCH_SIZE = 40
LR = 2e-5
WARMUP = 5000
NUM_BEAMS = 3
GEN_BATCH = 64
RUN_BERTSCORE = True
SMOKE = False                # True = tiny run (300 train / 50 test, 1 epoch) to check everything works
SEED = 0

HF_DATASET = "eltorio/ROCOv2-radiology"
ENCODERS = {"clip_vitb32": ("ViT-B-32", "openai"),
            "biomedclip": ("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", None)}
if os.path.isdir("/kaggle/working"):
    WORK = "/kaggle/working"
elif os.path.isdir("/content"):
    WORK = "/content"
else:
    WORK = "."
OUT_DIR = f"{WORK}/clipcap_{ENCODER}_{MAPPER}"
EMB_DIR = f"{WORK}/emb_{ENCODER}"
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(EMB_DIR, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print("device:", DEVICE, "| encoder:", ENCODER, "| mapper:", MAPPER, "| out:", OUT_DIR)

# %% [markdown]
# ## 1. Image embeddings (frozen encoder, computed once)

# %%
def find_cached(split):
    """Reuse embeddings from an attached Kaggle input (e.g. the k-NN notebook's knn_check/)."""
    if ENCODER != "biomedclip":
        return None
    for root in [EMB_DIR, "/kaggle/input", os.path.join(WORK, "knn_check")]:
        hits = glob.glob(f"{root}/**/{split}_emb.npy", recursive=True)
        if hits and os.path.exists(hits[0].replace("_emb.npy", "_meta.json")):
            return hits[0]
    return None


def embed_split(split):
    emb_path, meta_path = f"{EMB_DIR}/{split}_emb.npy", f"{EMB_DIR}/{split}_meta.json"
    cached = find_cached(split)
    if cached:
        print(f"[{split}] using cached embeddings: {cached}")
        return cached, cached.replace("_emb.npy", "_meta.json")
    if os.path.exists(emb_path) and os.path.exists(meta_path):
        return emb_path, meta_path
    import open_clip
    from datasets import load_dataset
    from torch.utils.data import DataLoader
    name, pretrained = ENCODERS[ENCODER]
    if pretrained:
        model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained)
    else:
        model, preprocess = open_clip.create_model_from_pretrained(name)
    model = model.to(DEVICE).eval()
    ds = load_dataset(HF_DATASET, split=split, streaming=True)
    if SMOKE:
        ds = ds.take(300 if split == "train" else 50)

    def collate(rows):
        return (torch.stack([preprocess(r["image"].convert("RGB")) for r in rows]),
                [{"id": r["image_id"], "caption": r["caption"]} for r in rows])

    loader = DataLoader(ds, batch_size=128, num_workers=0 if SMOKE else 2, collate_fn=collate)
    embs, metas, t0 = [], [], time.time()
    with torch.no_grad():
        for i, (imgs, meta) in enumerate(loader):
            with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
                f = model.encode_image(imgs.to(DEVICE))   # ClipCap uses the raw CLIP embedding
            embs.append(f.float().cpu().numpy().astype(np.float16)); metas.extend(meta)
            if i % 20 == 0:
                print(f"[{split}] {len(metas)} images, {len(metas)/(time.time()-t0):.0f} img/s")
    np.save(emb_path, np.concatenate(embs))
    with open(meta_path, "w") as fh:
        json.dump(metas, fh)
    print(f"[{split}] embedded {len(metas)} images in {(time.time()-t0)/60:.1f} min")
    return emb_path, meta_path


def load(split):
    e, m = embed_split(split)
    emb = np.load(e).astype(np.float32)
    with open(m) as fh:
        meta = json.load(fh)
    if SMOKE:
        n = 300 if split == "train" else 50
        emb, meta = emb[:n], meta[:n]
    return emb, meta

# %% [markdown]
# ## 2. Model: mapping network + frozen GPT-2

# %%
class TransformerMapper(nn.Module):
    """ClipCap's transformer mapper: the image embedding is projected to K tokens, concatenated
    with K learned constant tokens, passed through a transformer; the outputs at the constant
    positions are the prefix."""
    def __init__(self, dim_clip, dim_lm, prefix_len, clip_len, num_layers):
        super().__init__()
        self.clip_len, self.prefix_len = clip_len, prefix_len
        self.linear = nn.Linear(dim_clip, clip_len * dim_lm)
        self.prefix_const = nn.Parameter(torch.randn(prefix_len, dim_lm))
        layer = nn.TransformerEncoderLayer(dim_lm, nhead=8, dim_feedforward=2 * dim_lm, dropout=0.0,
                                           activation="relu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers)

    def forward(self, x):
        x = self.linear(x).view(x.shape[0], self.clip_len, -1)
        prefix = self.prefix_const.unsqueeze(0).expand(x.shape[0], -1, -1)
        return self.transformer(torch.cat([x, prefix], dim=1))[:, self.clip_len:]


class MLPMapper(nn.Module):
    """ClipCap's MLP mapper (single hidden layer, tanh)."""
    def __init__(self, dim_clip, dim_lm, prefix_len):
        super().__init__()
        self.prefix_len, self.dim_lm = prefix_len, dim_lm
        h = dim_lm * prefix_len // 2
        self.net = nn.Sequential(nn.Linear(dim_clip, h), nn.Tanh(), nn.Linear(h, dim_lm * prefix_len))

    def forward(self, x):
        return self.net(x).view(x.shape[0], self.prefix_len, self.dim_lm)


class ClipCap(nn.Module):
    def __init__(self, dim_clip):
        super().__init__()
        from transformers import GPT2LMHeadModel
        self.gpt = GPT2LMHeadModel.from_pretrained("gpt2")
        for p in self.gpt.parameters():
            p.requires_grad = False          # frozen language model (paper's --only_prefix)
        d = self.gpt.config.n_embd
        self.mapper = (TransformerMapper(dim_clip, d, PREFIX_LEN, PREFIX_LEN, MAPPER_LAYERS)
                       if MAPPER == "transformer" else MLPMapper(dim_clip, d, PREFIX_LEN))

    def train(self, mode=True):
        super().train(mode); self.gpt.eval()  # keep GPT-2 in eval mode (no dropout)
        return self

    def forward(self, img, tokens, mask):
        prefix = self.mapper(img)
        emb = torch.cat([prefix, self.gpt.transformer.wte(tokens)], dim=1)
        att = torch.cat([torch.ones(mask.shape[0], PREFIX_LEN, device=mask.device, dtype=mask.dtype), mask], 1)
        logits = self.gpt(inputs_embeds=emb, attention_mask=att).logits
        # position PREFIX_LEN-1+t predicts token t; prefix positions get no loss (label -100)
        logits = logits[:, PREFIX_LEN - 1:-1]
        labels = tokens.masked_fill(mask == 0, -100)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1), ignore_index=-100)

# %% [markdown]
# ## 3. Data

# %%
def tokenize(meta, tok):
    eos = tok.eos_token_id
    T = np.full((len(meta), MAX_TOKENS), eos, dtype=np.int64)   # GPT-2 has no pad token: pad with EOS
    M = np.zeros((len(meta), MAX_TOKENS), dtype=np.int64)
    for i, m in enumerate(meta):
        ids = tok.encode(m["caption"].strip())[:MAX_TOKENS - 1] + [eos]   # EOS teaches the model to stop
        T[i, :len(ids)] = ids; M[i, :len(ids)] = 1
    return torch.from_numpy(T), torch.from_numpy(M)


def batches(X, T, M, bs, shuffle):
    idx = torch.randperm(len(X)) if shuffle else torch.arange(len(X))
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        yield X[b].to(DEVICE), T[b].to(DEVICE), M[b].to(DEVICE)

# %% [markdown]
# ## 4. Train (checkpoint every epoch, keep best by validation loss)

# %%
def train_model():
    from transformers import GPT2Tokenizer, get_linear_schedule_with_warmup
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    Xtr, mtr = load("train"); Xva, mva = load("validation")
    Ttr, Mtr = tokenize(mtr, tok); Tva, Mva = tokenize(mva, tok)
    Xtr, Xva = torch.from_numpy(Xtr), torch.from_numpy(Xva)
    print(f"train {len(Xtr)}, val {len(Xva)}, embedding dim {Xtr.shape[1]}, "
          f"captions truncated at {MAX_TOKENS} tokens: {(Mtr.sum(1) == MAX_TOKENS).float().mean():.1%}")

    model = ClipCap(Xtr.shape[1]).to(DEVICE)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_train/1e6:.1f}M (GPT-2 frozen)")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    epochs = 1 if SMOKE else EPOCHS
    steps = epochs * math.ceil(len(Xtr) / BATCH_SIZE)
    sched = get_linear_schedule_with_warmup(opt, min(WARMUP, steps // 10 if SMOKE else WARMUP), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")

    ckpt = f"{OUT_DIR}/last.pt"
    start, history, best = 0, [], float("inf")
    if os.path.exists(ckpt):                      # resume if a previous run was interrupted
        st = torch.load(ckpt, map_location=DEVICE)
        model.mapper.load_state_dict(st["mapper"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start, history, best = st["epoch"] + 1, st["history"], st["best"]
        print(f"resumed from epoch {start}")

    for ep in range(start, epochs):
        model.train(); t0, tot, n = time.time(), 0.0, 0
        for i, (x, t, m) in enumerate(batches(Xtr, Ttr, Mtr, BATCH_SIZE, True)):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                loss = model(x, t, m)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); n += 1
            if i % 300 == 0:
                print(f"  epoch {ep+1} step {i} loss {loss.item():.3f}")
        model.eval(); vt, vn = 0.0, 0
        with torch.no_grad():
            for x, t, m in batches(Xva, Tva, Mva, 128, False):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                    vt += model(x, t, m).item() * len(x); vn += len(x)
        history.append({"epoch": ep + 1, "train_loss": tot / n, "val_loss": vt / vn, "minutes": (time.time() - t0) / 60})
        print(f"epoch {ep+1}: train loss {tot/n:.4f}, val loss {vt/vn:.4f}, {(time.time()-t0)/60:.1f} min")
        if vt / vn < best:
            best = vt / vn
            torch.save(model.mapper.state_dict(), f"{OUT_DIR}/best_mapper.pt")
        torch.save({"mapper": model.mapper.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "history": history, "best": best}, ckpt)
    with open(f"{OUT_DIR}/history.json", "w") as fh:
        json.dump(history, fh, indent=2)
    model.mapper.load_state_dict(torch.load(f"{OUT_DIR}/best_mapper.pt", map_location=DEVICE))
    return model, tok, history

# %% [markdown]
# ## 5. Generate captions for the test set and evaluate

# %%
@torch.no_grad()
def generate(model, tok, X):
    model.eval(); out = []
    for s in range(0, len(X), GEN_BATCH):
        x = torch.from_numpy(X[s:s + GEN_BATCH]).to(DEVICE)
        prefix = model.mapper(x)
        ids = model.gpt.generate(inputs_embeds=prefix, attention_mask=torch.ones(prefix.shape[:2], dtype=torch.long, device=DEVICE),
                                 max_new_tokens=MAX_TOKENS, num_beams=NUM_BEAMS, no_repeat_ngram_size=3,
                                 eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id, do_sample=False)
        out.extend(tok.decode(i, skip_special_tokens=True).strip() for i in ids)
        if (s // GEN_BATCH) % 20 == 0:
            print(f"  generated {len(out)}/{len(X)}")
    return out


def _norm(t):
    return " ".join("".join(ch.lower() if ch.isalnum() else " " for ch in t).split())


def caption_metrics(preds, refs):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider
    gts = {i: [_norm(r) or "empty"] for i, r in enumerate(refs)}
    res = {i: [_norm(p) or "empty"] for i, p in enumerate(preds)}
    b = Bleu(4).compute_score(gts, res, verbose=0)[0]
    out = {"BLEU1": b[0], "BLEU2": b[1], "BLEU3": b[2], "BLEU4": b[3],
           "ROUGE_L": Rouge().compute_score(gts, res)[0], "CIDEr": Cider().compute_score(gts, res)[0]}
    if RUN_BERTSCORE:
        from bert_score import score
        out["BERTScore_F1"] = float(score(preds, refs, lang="en", verbose=False,
                                          device="cuda" if DEVICE == "cuda" else "cpu")[2].mean())
    return out


def run():
    model, tok, history = train_model()
    Xte, mte = load("test")
    print("\nGenerating test captions ...")
    preds = generate(model, tok, Xte)
    refs = [m["caption"] for m in mte]
    with open(f"{OUT_DIR}/test_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image_id", "ground_truth", "generated"])
        w.writerows([m["id"], r, p] for m, r, p in zip(mte, refs, preds))
    metrics = caption_metrics(preds, refs)
    metrics |= {"encoder": ENCODER, "mapper": MAPPER, "prefix_len": PREFIX_LEN, "epochs": len(history),
                "best_val_loss": min(h["val_loss"] for h in history), "n_test": len(refs),
                "avg_generated_words": float(np.mean([len(p.split()) for p in preds])),
                "avg_reference_words": float(np.mean([len(r.split()) for r in refs]))}
    with open(f"{OUT_DIR}/test_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.figure(figsize=(5, 3.2))
        plt.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], marker="o", label="train")
        plt.plot([h["epoch"] for h in history], [h["val_loss"] for h in history], marker="o", label="validation")
        plt.xlabel("epoch"); plt.ylabel("caption loss"); plt.title(f"ClipCap ({ENCODER}) on ROCOv2")
        plt.legend(); plt.tight_layout(); plt.savefig(f"{OUT_DIR}/loss_curve.png", dpi=150)
    except Exception as e:
        print("plot skipped:", e)

    print("\n===== TEST RESULTS =====")
    for k, v in metrics.items():
        print(f"  {k:20s} {v:.4f}" if isinstance(v, float) else f"  {k:20s} {v}")
    print("\n===== EXAMPLES =====")
    for m, r, p in list(zip(mte, refs, preds))[:10]:
        print(f"[{m['id']}]\n  truth    : {r}\n  generated: {p}")
    print(f"\nSaved everything in {OUT_DIR}")
    return metrics

# %% [markdown]
# ## 6. Run both encoders and compare

# %%
if __name__ == "__main__" or "ipykernel" in sys.modules:
    all_metrics = {}
    for ENCODER in RUN_ENCODERS:
        OUT_DIR = f"{WORK}/clipcap_{ENCODER}_{MAPPER}"
        EMB_DIR = f"{WORK}/emb_{ENCODER}"
        os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(EMB_DIR, exist_ok=True)
        print(f"\n################ ENCODER = {ENCODER} ################")
        all_metrics[ENCODER] = run()
    cols = ["BLEU1", "BLEU4", "ROUGE_L", "CIDEr", "BERTScore_F1", "best_val_loss", "avg_generated_words"]
    names = {"clip_vitb32": "ClipCap (CLIP ViT-B/32)", "biomedclip": "B1: ClipCap + BiomedCLIP"}
    print("\n================ SUMMARY (official ROCOv2 test split) ================")
    print(f"{'model':28s}" + "".join(f"{c:>14s}" for c in cols))
    for enc, m in all_metrics.items():
        print(f"{names.get(enc, enc):28s}" + "".join(f"{m.get(c, float('nan')):14.4f}" for c in cols))
    with open(f"{WORK}/summary_metrics.json", "w") as fh:
        json.dump(all_metrics, fh, indent=2)
