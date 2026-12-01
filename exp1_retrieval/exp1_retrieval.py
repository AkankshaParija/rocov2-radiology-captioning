# %% [markdown]
# # Experiment 1: does retrieval help B1? (image-average vs SmallCap-style caption prompt)
#
# Starting point is **B1** = frozen BiomedCLIP + Transformer mapper (trained) + frozen GPT-2.
# Three runs, identical except for what retrieval adds:
#
# | run          | retrieval                                   | how it is used                                               |
# |--------------|---------------------------------------------|--------------------------------------------------------------|
# | `control`    | none                                        | B1 trained to 25 epochs in total (the fair baseline)          |
# | `img_avg`    | top-3 most similar **training images**      | similarity-weighted average of their embeddings, concatenated |
# |              | (BiomedCLIP image-to-image)                 | with the input embedding, fed to the mapper (Exp 1a)          |
# | `cap_prompt` | top-3 most similar **training captions**    | given to frozen GPT-2 as text: "Similar images show: c1 | c2 |  |
# |              | (BiomedCLIP image-to-text, as in SmallCap)  | c3. This image shows:" after the image prefix (Exp 1b)        |
#
# * BiomedCLIP and GPT-2 stay frozen; only the mapper is trained.
# * The mapper starts from B1's trained weights (as asked: "fine-tune the existing mapper").
#   For `img_avg` the new input columns start at zero, so training starts exactly at B1.
# * **No self-retrieval:** a training image never retrieves itself or its own caption.
# * Model selection on validation loss; the test set is used once. Scoring = ImageCLEF-style,
#   identical to all our other rows.
#
# Kaggle: GPU T4 x1, Internet ON. **Add Input -> your earlier ClipCap/B1 notebook output**
# (it contains `emb_biomedclip/` and `clipcap_biomedclip_transformer/best_mapper.pt`).
# Without it the notebook still runs, but recomputes embeddings and trains from scratch (slower).
# Training: B1's 10 epochs + up to 15 more = 25 in total, with early stopping (patience 3).
# Run ONE variant per Kaggle session (set RUN_VARIANT below; the three notebooks
# exp1_control / exp1_img_avg / exp1_cap_prompt already have it set). Runtime per session:
# control and img_avg about 2 h, cap_prompt about 3.5-4 h.
#
# Reference: Ramos et al., "SmallCap: Lightweight Image Captioning Prompted with Retrieval
# Augmentation", CVPR 2023 (prompt format, k = 3-4 retrieved captions).

# %%
import os, subprocess, sys
if os.path.isdir("/kaggle/working") or os.path.isdir("/content"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "open_clip_torch", "datasets>=2.18", "pycocoevalcap", "bert-score", "rouge-score"], check=False)

# %%
import json, math, time, random, glob, csv, re, string
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

# ---------------- config ----------------
RUN_VARIANT = "all"            # "control", "img_avg", "cap_prompt" or "all"
VARIANTS = ["control", "img_avg", "cap_prompt"] if RUN_VARIANT == "all" else [RUN_VARIANT]
K = 3                          # retrieved neighbours (SmallCap: 3-4 is best)
EXTRA_EPOCHS = 15             # on top of B1's 10 -> 25 epochs in total (B1 was still improving at 10)
SCRATCH_EPOCHS = 25            # used only if B1's mapper is not attached
PATIENCE = 3                   # stop early if validation loss has not improved for 3 epochs
BATCH_SIZE = 40
LR = 2e-5
WARMUP = 500
PREFIX_LEN = 10
MAPPER_LAYERS = 8
MAX_TOKENS = 64                # caption tokens
CAP_TOKENS = 24                # tokens kept per retrieved caption in the prompt
TEMP = 0.05                    # softmax temperature for the similarity weights (img_avg)
NUM_BEAMS = 3
GEN_BATCH = 64
RUN_BERTSCORE = True
BERTSCORE_MODEL = "microsoft/deberta-xlarge-mnli"
SMOKE = False                  # True = tiny local check
SEED = 0
EXTRA_SEARCH = []              # extra folders to look for B1 files (local testing)

HF_DATASET = "eltorio/ROCOv2-radiology"
BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else ("/content" if os.path.isdir("/content") else ".")
OUT = f"{WORK}/exp1"
os.makedirs(OUT, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print("device:", DEVICE, "| out:", OUT, "| smoke:", SMOKE)

# %% [markdown]
# ## 1. B1's embeddings and mapper (from the attached input, or recomputed)

# %%
SEARCH = ["/kaggle/input", WORK] + EXTRA_SEARCH


def find(pattern):
    for root in SEARCH:
        hits = sorted(glob.glob(f"{root}/**/{pattern}", recursive=True))
        if hits:
            return hits[0]
    return None


def embed_split(split):
    """Fallback: embed images with frozen BiomedCLIP (same as the B1 notebook)."""
    import open_clip
    from datasets import load_dataset
    from torch.utils.data import DataLoader
    model, preprocess = open_clip.create_model_from_pretrained(BIOMEDCLIP)
    model = model.to(DEVICE).eval()
    ds = load_dataset(HF_DATASET, split=split, streaming=True)

    def collate(rows):
        return (torch.stack([preprocess(r["image"].convert("RGB")) for r in rows]),
                [{"id": r["image_id"], "caption": r["caption"]} for r in rows])

    embs, metas = [], []
    with torch.no_grad():
        for i, (imgs, meta) in enumerate(DataLoader(ds, batch_size=128, num_workers=2, collate_fn=collate)):
            with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
                embs.append(model.encode_image(imgs.to(DEVICE)).float().cpu().numpy().astype(np.float16))
            metas.extend(meta)
            if i % 50 == 0:
                print(f"  [{split}] {len(metas)} images")
    d = f"{WORK}/emb_biomedclip"; os.makedirs(d, exist_ok=True)
    np.save(f"{d}/{split}_emb.npy", np.concatenate(embs))
    with open(f"{d}/{split}_meta.json", "w") as fh:
        json.dump(metas, fh)


def load(split):
    e = find(f"emb_biomedclip/{split}_emb.npy")
    if e is None:
        print(f"[{split}] no cached BiomedCLIP embeddings found -> computing them (slow)")
        embed_split(split); e = find(f"emb_biomedclip/{split}_emb.npy")
    print(f"[{split}] embeddings: {e}")
    X = np.load(e).astype(np.float32)
    with open(e.replace("_emb.npy", "_meta.json")) as fh:
        meta = json.load(fh)
    if SMOKE:
        n = {"train": 400, "validation": 60, "test": 30}[split]
        X, meta = X[:n], meta[:n]
    return torch.from_numpy(X), meta


Xtr, mtr = load("train"); Xva, mva = load("validation"); Xte, mte = load("test")
B1_CKPT = find("clipcap_biomedclip_transformer/best_mapper.pt")
EPOCHS = (1 if SMOKE else EXTRA_EPOCHS) if B1_CKPT else (1 if SMOKE else SCRATCH_EPOCHS)
print("B1 mapper:", B1_CKPT or "NOT FOUND -> training from scratch", "| epochs:", EPOCHS)
TRAIN_CAPS = [m["caption"] for m in mtr]

# %% [markdown]
# ## 2. Retrieval (BiomedCLIP; the datastore is always the TRAINING set)

# %%
@torch.no_grad()
def topk(Q, D, k, exclude_self):
    """Cosine top-k of each row of Q among rows of D; exclude_self masks the diagonal (Q is D)."""
    Q = F.normalize(Q.to(DEVICE), dim=-1); Dt = F.normalize(D.to(DEVICE), dim=-1).T.contiguous()
    vals, idxs = [], []
    for s in range(0, len(Q), 2048):
        sim = Q[s:s + 2048] @ Dt
        if exclude_self:
            r = torch.arange(sim.shape[0], device=DEVICE)
            sim[r, r + s] = -float("inf")
        v, i = sim.topk(k, dim=1); vals.append(v.cpu()); idxs.append(i.cpu())
    return torch.cat(vals), torch.cat(idxs)


# image-to-image neighbours (Exp 1a)
I2I = {"train": topk(Xtr, Xtr, K, True), "validation": topk(Xva, Xtr, K, False), "test": topk(Xte, Xtr, K, False)}

# image-to-text neighbours (Exp 1b): training captions embedded with BiomedCLIP's text tower
import open_clip
_clip, _ = open_clip.create_model_from_pretrained(BIOMEDCLIP)
_clip = _clip.to(DEVICE).eval(); _tok = open_clip.get_tokenizer(BIOMEDCLIP)
with torch.no_grad():
    T = []
    for s in range(0, len(TRAIN_CAPS), 256):
        with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
            T.append(_clip.encode_text(_tok(TRAIN_CAPS[s:s + 256]).to(DEVICE)).float().cpu())
    Ttxt = torch.cat(T)
del _clip; torch.cuda.empty_cache() if DEVICE == "cuda" else None
I2T = {"train": topk(Xtr, Ttxt, K, True), "validation": topk(Xva, Ttxt, K, False), "test": topk(Xte, Ttxt, K, False)}
print("retrieval done. example test image:", mte[0]["caption"][:80])
for j in I2T["test"][1][0].tolist():
    print("   retrieved caption:", TRAIN_CAPS[j][:80])

# %% [markdown]
# ## 3. Model: B1's mapper + frozen GPT-2, optionally with a retrieved-caption prompt

# %%
class TransformerMapper(nn.Module):
    """ClipCap's transformer mapper (same as B1)."""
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


class RetCap(nn.Module):
    def __init__(self, dim_in):
        super().__init__()
        from transformers import GPT2LMHeadModel
        self.gpt = GPT2LMHeadModel.from_pretrained("gpt2")
        for p in self.gpt.parameters():
            p.requires_grad = False
        self.mapper = TransformerMapper(dim_in, self.gpt.config.n_embd, PREFIX_LEN, PREFIX_LEN, MAPPER_LAYERS)

    def train(self, mode=True):
        super().train(mode); self.gpt.eval()
        return self

    def inputs(self, img, ids):
        """[image prefix (10)] + [token embeddings of ids]"""
        return torch.cat([self.mapper(img), self.gpt.transformer.wte(ids)], dim=1)

    def forward(self, img, ids, att, lossmask):
        emb = self.inputs(img, ids)
        att = torch.cat([torch.ones(att.shape[0], PREFIX_LEN, device=att.device, dtype=att.dtype), att], 1)
        logits = self.gpt(inputs_embeds=emb, attention_mask=att).logits[:, PREFIX_LEN - 1:-1]
        labels = ids.masked_fill(lossmask == 0, -100)       # loss only on the caption tokens
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1), ignore_index=-100)


def load_b1(model, dim_in):
    if not B1_CKPT:
        return
    sd = torch.load(B1_CKPT, map_location="cpu")
    if dim_in != sd["linear.weight"].shape[1]:           # img_avg: extra input columns start at zero
        w = torch.zeros(sd["linear.weight"].shape[0], dim_in)
        w[:, :sd["linear.weight"].shape[1]] = sd["linear.weight"]
        sd["linear.weight"] = w
    model.mapper.load_state_dict(sd)

# %% [markdown]
# ## 4. Build the inputs for each run

# %%
from transformers import GPT2Tokenizer
tok = GPT2Tokenizer.from_pretrained("gpt2")
EOS, FILL = tok.eos_token_id, tok.encode(" ")[0]
HEAD, SEP, TAIL = tok.encode("Similar images show:"), tok.encode(" |"), tok.encode(". This image shows:")


def caption_ids(meta):
    T = np.full((len(meta), MAX_TOKENS), EOS, dtype=np.int64); M = np.zeros_like(T)
    for i, m in enumerate(meta):
        ids = tok.encode(m["caption"].strip())[:MAX_TOKENS - 1] + [EOS]   # same tokenisation as B1
        T[i, :len(ids)] = ids; M[i, :len(ids)] = 1
    return torch.from_numpy(T), torch.from_numpy(M)


def prompt_ids(neigh):
    """Fixed-length prompt (every retrieved caption padded to CAP_TOKENS), so no padding sits
    between the image prefix and the caption and positions match at training and generation."""
    rows = []
    for nb in neigh.tolist():
        p = list(HEAD)
        for j, ci in enumerate(nb):
            c = tok.encode(" " + TRAIN_CAPS[ci].strip())[:CAP_TOKENS]
            p += c + [FILL] * (CAP_TOKENS - len(c)) + (SEP if j < len(nb) - 1 else [])
        rows.append(p + TAIL)
    return torch.tensor(rows, dtype=torch.long)


def img_avg_input(X, split):
    v, i = I2I[split]
    w = torch.softmax(v / TEMP, dim=1).unsqueeze(-1)       # similarity weights over the K neighbours
    return torch.cat([X, (w * Xtr[i]).sum(1)], dim=1)


CAPS = {"train": caption_ids(mtr), "validation": caption_ids(mva), "test": caption_ids(mte)}
RAW = {"train": Xtr, "validation": Xva, "test": Xte}


def build(variant, split):
    X = img_avg_input(RAW[split], split) if variant == "img_avg" else RAW[split]
    P = prompt_ids(I2T[split][1]) if variant == "cap_prompt" else torch.zeros(len(X), 0, dtype=torch.long)
    return X, P

# %% [markdown]
# ## 5. Train, generate, score

# %%
def batches(X, P, T, M, bs, shuffle):
    idx = torch.randperm(len(X)) if shuffle else torch.arange(len(X))
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        ids = torch.cat([P[b], T[b]], 1)
        att = torch.cat([torch.ones_like(P[b]), M[b]], 1)
        loss = torch.cat([torch.zeros_like(P[b]), M[b]], 1)
        yield X[b].to(DEVICE), ids.to(DEVICE), att.to(DEVICE), loss.to(DEVICE)


def train(variant, out_dir):
    (Xt, Pt), (Xv, Pv) = build(variant, "train"), build(variant, "validation")
    model = RetCap(Xt.shape[1]).to(DEVICE); load_b1(model, Xt.shape[1])
    from transformers import get_linear_schedule_with_warmup
    opt = torch.optim.AdamW(model.mapper.parameters(), lr=LR)
    steps = EPOCHS * math.ceil(len(Xt) / BATCH_SIZE)
    sched = get_linear_schedule_with_warmup(opt, min(WARMUP, steps // 10), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    print(f"[{variant}] input dim {Xt.shape[1]}, prompt tokens {Pt.shape[1]}, epochs {EPOCHS}")

    def val_loss():
        model.eval(); tot, n = 0.0, 0
        with torch.no_grad():
            for x, ids, att, lm in batches(Xv, Pv, *CAPS["validation"], 128, False):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                    tot += model(x, ids, att, lm).item() * len(x); n += len(x)
        return tot / n

    best = val_loss(); history = [{"epoch": 0, "val_loss": best}]; bad = 0
    print(f"  start val loss {best:.4f}")
    torch.save(model.mapper.state_dict(), f"{out_dir}/best_mapper.pt")
    for ep in range(EPOCHS):
        model.train(); t0, tot, n = time.time(), 0.0, 0
        for i, (x, ids, att, lm) in enumerate(batches(Xt, Pt, *CAPS["train"], BATCH_SIZE, True)):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                loss = model(x, ids, att, lm)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); n += 1
            if i % 300 == 0:
                print(f"  epoch {ep+1} step {i} loss {loss.item():.3f}")
        v = val_loss()
        history.append({"epoch": ep + 1, "train_loss": tot / n, "val_loss": v, "minutes": (time.time() - t0) / 60})
        print(f"  epoch {ep+1}: train {tot/n:.4f}  val {v:.4f}  ({(time.time()-t0)/60:.1f} min)")
        if v < best - 1e-4:
            best, bad = v, 0; torch.save(model.mapper.state_dict(), f"{out_dir}/best_mapper.pt")
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"  early stop: no validation improvement for {PATIENCE} epochs")
                break
    model.mapper.load_state_dict(torch.load(f"{out_dir}/best_mapper.pt", map_location=DEVICE))
    with open(f"{out_dir}/history.json", "w") as fh:
        json.dump(history, fh, indent=2)
    return model, history


@torch.no_grad()
def generate(model, X, P):
    model.eval(); out = []
    for s in range(0, len(X), GEN_BATCH):
        emb = model.inputs(X[s:s + GEN_BATCH].to(DEVICE), P[s:s + GEN_BATCH].to(DEVICE))
        ids = model.gpt.generate(inputs_embeds=emb, attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=DEVICE),
                                 max_new_tokens=MAX_TOKENS, num_beams=NUM_BEAMS, no_repeat_ngram_size=3,
                                 eos_token_id=EOS, pad_token_id=EOS, do_sample=False)
        out.extend(tok.decode(i, skip_special_tokens=True).strip() for i in ids)
        if (s // GEN_BATCH) % 40 == 0:
            print(f"  generated {len(out)}/{len(X)}")
    return out


_link = re.compile(r"(https?://\S+|www\.\S+)")
_num = re.compile(r"\d+(?:[.,]\d+)*")
_punct = str.maketrans({c: " " for c in string.punctuation})


def clean(t):
    t = _num.sub(" number ", _link.sub(" ", t.lower()))
    return " ".join(t.translate(_punct).split())


def score(preds, refs):
    """ImageCLEF-style, identical to evaluate.py / zeroshot_baselines.py."""
    P = [clean(x) for x in preds]; R = [clean(x) for x in refs]
    out = {}
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=False)
    r = [sc.score(ref, pr) for pr, ref in zip(P, R)]
    out["ROUGE1_F"] = float(np.mean([x["rouge1"].fmeasure for x in r]))
    out["ROUGE_L_F"] = float(np.mean([x["rougeL"].fmeasure for x in r]))
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    gts = {i: [x or "empty"] for i, x in enumerate(R)}
    res = {i: [x or "empty"] for i, x in enumerate(P)}
    b = Bleu(4).compute_score(gts, res, verbose=0)[0]
    out["BLEU1"], out["BLEU4"] = b[0], b[3]
    out["CIDEr"] = Cider().compute_score(gts, res)[0]
    if RUN_BERTSCORE:
        from bert_score import score as bs
        _bsm = sys.modules["bert_score.score"]; _orig = _bsm.get_tokenizer
        def _tok512(*a, **k):
            t = _orig(*a, **k); t.model_max_length = 512; return t
        _bsm.get_tokenizer = _tok512
        out["BERTScore_F1"] = float(bs([x or "empty" for x in P], [x or "empty" for x in R], model_type=BERTSCORE_MODEL,
                                       batch_size=32, device=DEVICE, verbose=False)[2].mean())
    out["avg_words_generated"] = float(np.mean([len(x.split()) for x in preds]))
    out["n"] = len(P)
    return out

# %% [markdown]
# ## 6. Run all three variants

# %%
RESULTS = {}
for variant in VARIANTS:
    print(f"\n################ {variant} ################")
    d = f"{OUT}/{variant}"; os.makedirs(d, exist_ok=True)
    model, history = train(variant, d)
    Xt, Pt = build(variant, "test")
    preds = generate(model, Xt, Pt)
    refs = [m["caption"] for m in mte]
    with open(f"{d}/test_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "ground_truth", "generated"] + [f"retrieved_{j+1}" for j in range(K)])
        nb = (I2T if variant == "cap_prompt" else I2I)["test"][1].tolist()
        w.writerows([m["id"], r, p] + [TRAIN_CAPS[j] for j in n] for m, r, p, n in zip(mte, refs, preds, nb))
    best_ep = min(history, key=lambda h: h["val_loss"])["epoch"]
    RESULTS[variant] = score(preds, refs) | {"best_val_loss": min(h["val_loss"] for h in history),
                                              "start_val_loss": history[0]["val_loss"],
                                              "extra_epochs_run": len(history) - 1, "best_extra_epoch": best_ep,
                                              "total_epochs_incl_B1": (10 if B1_CKPT else 0) + best_ep}
    with open(f"{d}/test_metrics.json", "w") as fh:
        json.dump(RESULTS[variant], fh, indent=2)
    print(json.dumps(RESULTS[variant], indent=2))
    for m, r, p in list(zip(mte, refs, preds))[:3]:
        print(f"  truth: {r[:100]}\n  gen  : {p[:100]}")
    del model; torch.cuda.empty_cache() if DEVICE == "cuda" else None

with open(f"{OUT}/summary.json", "w") as fh:
    json.dump(RESULTS, fh, indent=2)

# %% [markdown]
# ## 7. Summary

# %%
NAMES = {"control": "B1 trained to 25 epochs, no retrieval (control)",
         "img_avg": "Exp 1a: top-3 images, weighted average",
         "cap_prompt": "Exp 1b: top-3 captions as prompt (SmallCap-style)"}
print(f"\n{'Model':52s} {'BERTScore':>9s} {'ROUGE-1':>8s} {'CIDEr':>7s} {'BLEU-1':>7s} {'val loss':>9s} {'epochs':>7s}")
print(f"{'B1 (earlier run, 10 epochs)':52s} {0.618:9.3f} {0.253:8.3f} {0.236:7.3f} {0.147:7.3f} {'':>9s} {10:7d}")
for v, r in RESULTS.items():
    print(f"{NAMES[v]:52s} {r.get('BERTScore_F1', float('nan')):9.3f} {r['ROUGE1_F']:8.3f} {r['CIDEr']:7.3f} "
          f"{r['BLEU1']:7.3f} {r['best_val_loss']:9.4f} {r['total_epochs_incl_B1']:7d}")
print("\nDONE - download the 'exp1' folder from the Output panel")
