# %% [markdown]
# # Experiment 4: fine-tune the last GPT-2 layers of our best model (1b cap_prompt)
#
# Until now GPT-2 was always frozen; only the mapper was trained. Here we start from **Exp 1b
# cap_prompt** (B1 + the top-3 retrieved training captions as a prompt, our best BERTScore/BLEU-1
# model) and additionally train the **last k Transformer blocks of GPT-2** (k = 1, 2 or 4 of 12).
#
# | what                              | trained?                                  |
# |-----------------------------------|-------------------------------------------|
# | BiomedCLIP image encoder          | frozen (pre-computed embeddings)          |
# | mapper (from 1b)                  | yes, LR 2e-5 (same as 1b)                 |
# | GPT-2 last k blocks + final norm  | yes, LR 1e-5 (lower, so GPT-2 keeps its English) |
# | GPT-2 other blocks                | frozen                                    |
# | GPT-2 word/position embeddings    | frozen (the word embeddings are tied to the output layer) |
#
# Everything else is identical to 1b: same retrieval (BiomedCLIP image-to-text top-3, never the
# image's own caption), same prompt, same batch size, same decoding (beam 3, no repeated 3-grams),
# up to 15 extra epochs with early stopping on validation loss (patience 3), same ImageCLEF-style
# scoring. The start validation loss must equal 1b's best (about 3.266): the script checks this.
#
# Inspiration: ClipCap (Mokady et al. 2021) also tests a fine-tuned GPT-2; Lee et al. 2019
# ("What Would Elsa Do? Freezing Layers During Transformer Fine-Tuning") find that training only
# the last ~quarter of the layers recovers most of the benefit of full fine-tuning.
#
# Kaggle: GPU T4 x1, Internet ON. Inputs: **b1-files** (emb_biomedclip/ + B1 mapper) and
# **exp2c-inputs** (contains exp1/cap_prompt/best_mapper.pt = the trained 1b mapper).
# Run ONE setting per session: set UNFREEZE_LAYERS below (1, 2 or 4).
# A tiny end-to-end check runs first (about 3 min) so a bug shows up early, not after hours.
# Runtime: about 14-16 min per epoch -> 3-4 h per run including test generation and scoring.

# %%
import os, subprocess, sys
if os.path.isdir("/kaggle/working") or os.path.isdir("/content"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "open_clip_torch", "pycocoevalcap", "bert-score", "rouge-score"], check=False)

# %%
import json, math, time, random, glob, csv, re, string
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less memory fragmentation
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

# ---------------- config ----------------
UNFREEZE_LAYERS = int(os.environ.get("UNFREEZE_LAYERS", 1))   # 1, 2 or 4 (of GPT-2's 12 blocks)
LR_MAPPER = 2e-5               # same as 1b
LR_GPT = 1e-5                  # lower for the GPT-2 blocks
K = 3                          # retrieved captions in the prompt (same as 1b)
EXTRA_EPOCHS = 15
PATIENCE = 3
BATCH_SIZE = 40
WARMUP = 500
PREFIX_LEN = 10
MAPPER_LAYERS = 8
MAX_TOKENS = 64
CAP_TOKENS = 24
NUM_BEAMS = 3
GEN_BATCH = 64
RUN_BERTSCORE = True
BERTSCORE_MODEL = "microsoft/deberta-xlarge-mnli"
SMOKE_FIRST = True             # tiny end-to-end run before the real one
EXPECTED_START_VAL = 3.266     # 1b's best validation loss
SEED = 0
EXTRA_SEARCH = [p for p in os.environ.get("EXP_DATA", "").split(":") if p]

BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
WORK = os.environ.get("EXP_WORK") or ("/kaggle/working" if os.path.isdir("/kaggle/working")
                                      else ("/content" if os.path.isdir("/content") else "."))
OUT = f"{WORK}/gpt2ft"
os.makedirs(OUT, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
assert UNFREEZE_LAYERS in range(1, 13), "UNFREEZE_LAYERS must be between 1 and 12"
print("device:", DEVICE, "| out:", OUT, "| unfreeze last", UNFREEZE_LAYERS, "GPT-2 blocks")

# %% [markdown]
# ## 1. Inputs: B1's embeddings and the trained 1b mapper

# %%
SEARCH = ["/kaggle/input", "/content", WORK] + EXTRA_SEARCH


def find(pattern, required=True):
    for root in SEARCH:
        if not os.path.isdir(root):
            continue
        hits = sorted(glob.glob(f"{root}/**/{pattern}", recursive=True))
        if hits:
            return hits[0]
    if required:
        raise FileNotFoundError(f"{pattern} not found under {SEARCH}: attach the b1-files and exp2c-inputs datasets")
    return None


def load(split):
    e = find(f"emb_biomedclip/{split}_emb.npy")
    print(f"[{split}] embeddings: {e}")
    X = np.load(e).astype(np.float32)
    with open(e.replace("_emb.npy", "_meta.json")) as fh:
        meta = json.load(fh)
    return torch.from_numpy(X), meta


Xtr, mtr = load("train"); Xva, mva = load("validation"); Xte, mte = load("test")
START_CKPT = find("exp1/cap_prompt/best_mapper.pt")
print("start mapper (Exp 1b):", START_CKPT)
TRAIN_CAPS = [m["caption"] for m in mtr]

# %% [markdown]
# ## 2. Retrieval: identical to 1b (BiomedCLIP image-to-text, datastore = training captions)

# %%
@torch.no_grad()
def topk(Q, D, k, exclude_self):
    Q = F.normalize(Q.to(DEVICE), dim=-1); Dt = F.normalize(D.to(DEVICE), dim=-1).T.contiguous()
    vals, idxs = [], []
    for s in range(0, len(Q), 2048):
        sim = Q[s:s + 2048] @ Dt
        if exclude_self:
            r = torch.arange(sim.shape[0], device=DEVICE)
            sim[r, r + s] = -float("inf")
        v, i = sim.topk(k, dim=1); vals.append(v.cpu()); idxs.append(i.cpu())
    return torch.cat(vals), torch.cat(idxs)


import open_clip
_clip, _ = open_clip.create_model_from_pretrained(BIOMEDCLIP)
_clip = _clip.to(DEVICE).eval(); _tok = open_clip.get_tokenizer(BIOMEDCLIP)
with torch.no_grad():
    T = []
    for s in range(0, len(TRAIN_CAPS), 256):
        with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
            T.append(_clip.encode_text(_tok(TRAIN_CAPS[s:s + 256]).to(DEVICE)).float().cpu())
    Ttxt = torch.cat(T)
del _clip
if DEVICE == "cuda":
    torch.cuda.empty_cache()
I2T = {"train": topk(Xtr, Ttxt, K, True), "validation": topk(Xva, Ttxt, K, False), "test": topk(Xte, Ttxt, K, False)}
print("retrieval done. example test image:", mte[0]["caption"][:80])
for j in I2T["test"][1][0].tolist():
    print("   retrieved caption:", TRAIN_CAPS[j][:80])

# %% [markdown]
# ## 3. Model: 1b's mapper + GPT-2 with the last k blocks trainable

# %%
class TransformerMapper(nn.Module):
    """ClipCap's transformer mapper (same as B1 / 1b)."""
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


class FTCap(nn.Module):
    def __init__(self, dim_in, n_unfreeze):
        super().__init__()
        from transformers import GPT2LMHeadModel
        self.gpt = GPT2LMHeadModel.from_pretrained("gpt2")
        for p in self.gpt.parameters():
            p.requires_grad = False
        n_layers = len(self.gpt.transformer.h)
        self.trainable_gpt = [f"transformer.h.{i}." for i in range(n_layers - n_unfreeze, n_layers)] + ["transformer.ln_f."]
        for name, p in self.gpt.named_parameters():
            if any(name.startswith(pfx) for pfx in self.trainable_gpt):
                p.requires_grad = True                  # wte/wpe (tied to lm_head) stay frozen
        self.mapper = TransformerMapper(dim_in, self.gpt.config.n_embd, PREFIX_LEN, PREFIX_LEN, MAPPER_LAYERS)

    def train(self, mode=True):
        # GPT-2's dropout stays off, as in 1b (so the only change vs 1b is which weights are trained)
        super().train(mode); self.gpt.eval()
        return self

    def gpt_params(self):
        return [p for p in self.gpt.parameters() if p.requires_grad]

    def gpt_state(self):
        return {k: v.detach().cpu().clone() for k, v in self.gpt.named_parameters() if v.requires_grad}

    def inputs(self, img, ids):
        return torch.cat([self.mapper(img), self.gpt.transformer.wte(ids)], dim=1)

    def forward(self, img, ids, att, lossmask, reduction="mean"):
        emb = self.inputs(img, ids)
        att = torch.cat([torch.ones(att.shape[0], PREFIX_LEN, device=att.device, dtype=att.dtype), att], 1)
        logits = self.gpt(inputs_embeds=emb, attention_mask=att).logits[:, PREFIX_LEN - 1:-1]
        labels = ids.masked_fill(lossmask == 0, -100)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1), ignore_index=-100,
                               reduction=reduction)


def save_ckpt(model, path):
    torch.save({"mapper": model.mapper.state_dict(), "gpt_trainable": model.gpt_state(),
                "unfreeze_layers": UNFREEZE_LAYERS}, path)


def load_ckpt(model, path):
    ck = torch.load(path, map_location=DEVICE)
    model.mapper.load_state_dict(ck["mapper"])
    missing = model.gpt.load_state_dict(ck["gpt_trainable"], strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys

# %% [markdown]
# ## 4. Inputs: caption tokens and the fixed-length retrieved-caption prompt (as in 1b)

# %%
from transformers import GPT2Tokenizer
tok = GPT2Tokenizer.from_pretrained("gpt2")
EOS, FILL = tok.eos_token_id, tok.encode(" ")[0]
HEAD, SEP, TAIL = tok.encode("Similar images show:"), tok.encode(" |"), tok.encode(". This image shows:")


def caption_ids(meta):
    T = np.full((len(meta), MAX_TOKENS), EOS, dtype=np.int64); M = np.zeros_like(T)
    for i, m in enumerate(meta):
        ids = tok.encode(m["caption"].strip())[:MAX_TOKENS - 1] + [EOS]
        T[i, :len(ids)] = ids; M[i, :len(ids)] = 1
    return torch.from_numpy(T), torch.from_numpy(M)


def prompt_ids(neigh):
    rows = []
    for nb in neigh.tolist():
        p = list(HEAD)
        for j, ci in enumerate(nb):
            c = tok.encode(" " + TRAIN_CAPS[ci].strip())[:CAP_TOKENS]
            p += c + [FILL] * (CAP_TOKENS - len(c)) + (SEP if j < len(nb) - 1 else [])
        rows.append(p + TAIL)
    return torch.tensor(rows, dtype=torch.long)


RAW = {"train": Xtr, "validation": Xva, "test": Xte}
META = {"train": mtr, "validation": mva, "test": mte}
DATA = {}
for s in ["train", "validation", "test"]:
    T_, M_ = caption_ids(META[s])
    DATA[s] = {"X": RAW[s], "P": prompt_ids(I2T[s][1]), "T": T_, "M": M_}
print("prompt tokens per image:", DATA["train"]["P"].shape[1])


def subset(d, n):
    return {k: v[:n] for k, v in d.items()}

# %% [markdown]
# ## 5. Train, generate, score

# %%
def batches(d, bs, shuffle):
    X, P, T, M = d["X"], d["P"], d["T"], d["M"]
    idx = torch.randperm(len(X)) if shuffle else torch.arange(len(X))
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        ids = torch.cat([P[b], T[b]], 1)
        att = torch.cat([torch.ones_like(P[b]), M[b]], 1)
        loss = torch.cat([torch.zeros_like(P[b]), M[b]], 1)
        yield X[b].to(DEVICE), ids.to(DEVICE), att.to(DEVICE), loss.to(DEVICE)


def train(dtr, dva, epochs, out_dir):
    model = FTCap(dtr["X"].shape[1], UNFREEZE_LAYERS).to(DEVICE)
    model.mapper.load_state_dict(torch.load(START_CKPT, map_location="cpu"))
    n_map = sum(p.numel() for p in model.mapper.parameters())
    n_gpt = sum(p.numel() for p in model.gpt_params())
    print(f"trainable: mapper {n_map/1e6:.1f}M + GPT-2 {n_gpt/1e6:.1f}M ({model.trainable_gpt})")
    decay = lambda p: p.ndim >= 2                       # no weight decay on biases / norms
    opt = torch.optim.AdamW([
        {"params": list(model.mapper.parameters()), "lr": LR_MAPPER},
        {"params": [p for p in model.gpt_params() if decay(p)], "lr": LR_GPT, "weight_decay": 0.01},
        {"params": [p for p in model.gpt_params() if not decay(p)], "lr": LR_GPT, "weight_decay": 0.0}])
    from transformers import get_linear_schedule_with_warmup
    steps = epochs * math.ceil(len(dtr["X"]) / BATCH_SIZE)
    sched = get_linear_schedule_with_warmup(opt, min(WARMUP, steps // 10), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")

    def val_loss():
        """Same number as 1b's validation (token-mean per batch of 128, weighted by batch size),
        but each batch of 128 is processed in chunks of 32 so it fits in memory next to the optimizer."""
        model.eval(); opt.zero_grad(set_to_none=True)
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        tot, n = 0.0, 0
        with torch.no_grad():
            for x, ids, att, lm in batches(dva, 128, False):
                s, c = 0.0, 0
                for j in range(0, len(x), 32):
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                        s += model(x[j:j + 32], ids[j:j + 32], att[j:j + 32], lm[j:j + 32], reduction="sum").item()
                    c += int(lm[j:j + 32].sum())
                tot += (s / c) * len(x); n += len(x)
        return tot / n

    best = val_loss(); history = [{"epoch": 0, "val_loss": best}]; bad = 0
    print(f"  start val loss {best:.4f} (1b's best: {EXPECTED_START_VAL})")
    save_ckpt(model, f"{out_dir}/best_model.pt")
    for ep in range(epochs):
        model.train(); t0, tot, n = time.time(), 0.0, 0
        for i, (x, ids, att, lm) in enumerate(batches(dtr, BATCH_SIZE, True)):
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
            best, bad = v, 0; save_ckpt(model, f"{out_dir}/best_model.pt")
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"  early stop: no validation improvement for {PATIENCE} epochs")
                break
    load_ckpt(model, f"{out_dir}/best_model.pt")
    with open(f"{out_dir}/history.json", "w") as fh:
        json.dump(history, fh, indent=2)
    return model, history, n_gpt


@torch.no_grad()
def generate(model, d):
    model.eval(); out = []
    X, P = d["X"], d["P"]
    for s in range(0, len(X), GEN_BATCH):
        emb = model.inputs(X[s:s + GEN_BATCH].to(DEVICE), P[s:s + GEN_BATCH].to(DEVICE))
        ids = model.gpt.generate(inputs_embeds=emb, attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=DEVICE),
                                 max_new_tokens=MAX_TOKENS, num_beams=NUM_BEAMS, no_repeat_ngram_size=3,
                                 eos_token_id=EOS, pad_token_id=EOS, do_sample=False)   # same decoding as 1b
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


def score(preds, refs, bertscore=RUN_BERTSCORE):
    """ImageCLEF-style, identical to exp1_retrieval.py."""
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
    if bertscore:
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
# ## 6. Run (tiny check first, then the real run)

# %%
def run(dtr, dva, dte, epochs, out_dir, bertscore=RUN_BERTSCORE):
    os.makedirs(out_dir, exist_ok=True)
    model, history, n_gpt = train(dtr, dva, epochs, out_dir)
    preds = generate(model, dte)
    meta = META["test"][:len(preds)]
    refs = [m["caption"] for m in meta]
    with open(f"{out_dir}/test_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "ground_truth", "generated"] + [f"retrieved_{j+1}" for j in range(K)])
        nb = I2T["test"][1].tolist()
        w.writerows([m["id"], r, p] + [TRAIN_CAPS[j] for j in n] for m, r, p, n in zip(meta, refs, preds, nb))
    res = score(preds, refs, bertscore)
    best_ep = min(history, key=lambda h: h["val_loss"])["epoch"]
    res |= {"unfreeze_layers": UNFREEZE_LAYERS, "trainable_gpt2_params": n_gpt,
            "lr_mapper": LR_MAPPER, "lr_gpt": LR_GPT,
            "best_val_loss": min(h["val_loss"] for h in history), "start_val_loss": history[0]["val_loss"],
            "extra_epochs_run": len(history) - 1, "best_extra_epoch": best_ep,
            "total_epochs_incl_B1_and_1b": 18 + best_ep}
    with open(f"{out_dir}/test_metrics.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))
    for r, p in list(zip(refs, preds))[:3]:
        print(f"  truth: {r[:100]}\n  gen  : {p[:100]}")
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return res


if SMOKE_FIRST:
    print("\n######## tiny check (400 train / 60 val / 30 test, 1 epoch) ########")
    run(subset(DATA["train"], 400), subset(DATA["validation"], 60), subset(DATA["test"], 30), 1,
        f"{OUT}/smoke", bertscore=False)
    print("tiny check OK\n")

print(f"\n######## real run: last {UNFREEZE_LAYERS} GPT-2 block(s) trainable ########")
RES = run(DATA["train"], DATA["validation"], DATA["test"], EXTRA_EPOCHS, f"{OUT}/unfreeze{UNFREEZE_LAYERS}")
if abs(RES["start_val_loss"] - EXPECTED_START_VAL) > 0.01:
    print(f"WARNING: start val loss {RES['start_val_loss']:.4f} differs from 1b's {EXPECTED_START_VAL}: "
          "check that the right 1b mapper was loaded")

# %% [markdown]
# ## 7. Summary

# %%
print(f"\n{'Model':48s} {'BERTScore':>9s} {'ROUGE-1':>8s} {'CIDEr':>7s} {'BLEU-1':>7s} {'val loss':>9s}")
print(f"{'Exp 1b cap_prompt (start point, GPT-2 frozen)':48s} {0.627:9.3f} {0.250:8.3f} {0.245:7.3f} {0.169:7.3f} {3.266:9.4f}")
print(f"{f'1b + last {UNFREEZE_LAYERS} GPT-2 block(s) trained':48s} {RES.get('BERTScore_F1', float('nan')):9.3f} "
      f"{RES['ROUGE1_F']:8.3f} {RES['CIDEr']:7.3f} {RES['BLEU1']:7.3f} {RES['best_val_loss']:9.4f}")
print(f"\nDONE - download the 'gpt2ft' folder from the Output panel (results in gpt2ft/unfreeze{UNFREEZE_LAYERS})")
