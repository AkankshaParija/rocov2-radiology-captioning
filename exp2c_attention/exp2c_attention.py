# %% [markdown]
# # Experiment 2c: concept-aware retrieval + attention fusion (built on Exp 1b)
#
# Exp 1 showed that retrieved **captions** help (1b cap_prompt: BERTScore 0.618 -> 0.627) while
# averaged retrieved **image embeddings** do not (1a). So 2c fuses over captions, plus the
# predicted UMLS concepts from Exp 2a v2.
#
# Model = Exp 1b (frozen BiomedCLIP -> trained mapper -> 10 prefix tokens, then the top-3
# retrieved captions as a text prompt, frozen GPT-2) **plus** a gated cross-attention block:
#
#     prefix (10 tokens) --cross-attention--> memory = [10 retrieved-caption tokens | 10 concept tokens]
#
# * caption token j = BiomedCLIP text embedding of retrieved caption j + its features
#   (image-text similarity, gap to the best one, concept match with the predicted concepts,
#   soft concept match, number of shared rare concepts) + rank embedding.
# * concept token k = BiomedCLIP text embedding of the k-th predicted concept's name
#   + (predicted weight, is-rare, IDF) + rank embedding.
# * The gates start at 0 (Flamingo-style), so at step 0 the model is **exactly Exp 1b**;
#   anything that changes is due to the fusion.
#
# Two runs (one per session, set RUN_VARIANT):
# | run     | memory                                      | answers                                 |
# |---------|---------------------------------------------|-----------------------------------------|
# | `full`  | 10 caption tokens (with concept features) + 10 concept tokens | full Exp 2c          |
# | `nocon` | 10 caption tokens, concept features zeroed, no concept tokens | what the concepts add |
#
# Inputs (Kaggle "Add Input"): **b1-files** (embeddings + B1 mapper), **rocov2-concepts**,
# **exp2c-inputs** (exp2c_inputs.zip: Exp 1b's mapper, Exp 1 predictions, Exp 2a v2 outputs).
# GPU T4, Internet ON. A tiny end-to-end check runs first (a few minutes), so a bug shows up
# before the long run. Runtime about 3.5-4.5 h.

# %%
import os, subprocess, sys
if os.path.isdir("/kaggle/working") or os.path.isdir("/content"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "open_clip_torch", "pycocoevalcap", "bert-score", "rouge-score"], check=False)

# %%
import json, math, time, random, glob, csv, re, string
from collections import Counter
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

# ---------------- config ----------------
RUN_VARIANT = "full"           # "full" (captions + concepts) or "nocon" (captions only)
K_PROMPT = 3                   # retrieved captions in the text prompt (same as Exp 1b)
N_CAND = 10                    # retrieved captions in the attention memory
N_CONC = 10                    # predicted concepts in the attention memory (rare recall@10 = 0.20)
M_SET = 3                      # predicted concept set used for the concept-match feature (as in 2b)
RARE_MAX_DF = 50
EXTRA_EPOCHS = 10              # on top of Exp 1b (which had converged); early stopping below
PATIENCE = 3
BATCH_SIZE = 40
LR_MAPPER = 2e-5               # same as B1 / Exp 1
LR_NEW = 1e-4                  # new fusion layers
FREEZE_MAPPER = False          # fix run: keep Exp 1b's (already converged) mapper frozen, train only the fusion
GATE_INIT = 0.0                # fix run: tanh(gate) at the start; 0 = start exactly at 1b, 0.1 = fusion already on
WARMUP = 500
XATTN_LAYERS = 2
PREFIX_LEN = 10
MAPPER_LAYERS = 8
MAX_TOKENS = 64
CAP_TOKENS = 24
NUM_BEAMS = 3
GEN_BATCH = 64
RUN_BERTSCORE = True
BERTSCORE_MODEL = "microsoft/deberta-xlarge-mnli"
SMOKE_FIRST = True             # tiny end-to-end run before the real one
SEED = 0
EXTRA_SEARCH = [p for p in os.environ.get("EXP_DATA", "").split(":") if p]   # e.g. HPC folders

BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
WORK = os.environ.get("EXP_WORK") or ("/kaggle/working" if os.path.isdir("/kaggle/working")
                                      else ("/content" if os.path.isdir("/content") else "."))
OUT = f"{WORK}/exp2c"
os.makedirs(OUT, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_CONCEPTS = RUN_VARIANT == "full"
assert RUN_VARIANT in ("full", "nocon")
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print("device:", DEVICE, "| variant:", RUN_VARIANT, "| freeze mapper:", FREEZE_MAPPER, "| gate init:", GATE_INIT, "| out:", OUT)

# %% [markdown]
# ## 1. Data: B1 embeddings, concepts, Exp 2a v2 predicted concepts, Exp 1b mapper

# %%
SEARCH = ["/kaggle/input", WORK] + EXTRA_SEARCH


def find(pattern, required=True):
    for root in SEARCH:
        hits = sorted(glob.glob(f"{root}/**/{pattern}", recursive=True))
        if hits:
            return hits[0]
    if required:
        raise FileNotFoundError(f"could not find {pattern} - is the input dataset attached?")
    return None


CSV = {"train": "train_concepts.csv", "validation": "valid_concepts.csv", "test": "test_concepts.csv"}


def load(split):
    e = find(f"emb_biomedclip/{split}_emb.npy")
    X = torch.from_numpy(np.load(e).astype(np.float32))
    with open(e.replace("_emb.npy", "_meta.json")) as fh:
        meta = json.load(fh)
    with open(find(f"rocov2_concepts/{CSV[split]}")) as fh:
        off = {r["ID"]: [c for c in r["CUIs"].split(";") if c] for r in csv.DictReader(fh)}
    for m in meta:
        m["cui"] = off.get(m["id"], [])
    print(f"[{split}] {len(meta)} images, embeddings {e}")
    return X, meta


Xtr, mtr = load("train"); Xva, mva = load("validation"); Xte, mte = load("test")
RAW = {"train": Xtr, "validation": Xva, "test": Xte}
META = {"train": mtr, "validation": mva, "test": mte}
TRAIN_CAPS = [m["caption"] for m in mtr]
TRAIN_SETS = [set(m["cui"]) for m in mtr]

# same vocabulary / IDF / rare definition as Exp 2a v2 (so its predicted indices line up)
N_TR = len(mtr)
DF = Counter(c for m in mtr for c in set(m["cui"]))
IDF = {c: math.log(N_TR / d) for c, d in DF.items()}
MAX_IDF = max(IDF.values())
RARE = {c for c, d in DF.items() if d <= RARE_MAX_DF}
VOCAB_LIST = sorted(DF)
_sj = find("exp2_v2/exp2a_v2_summary.json", required=False)
if _sj:
    with open(_sj) as fh:
        assert json.load(fh)["vocab"] == VOCAB_LIST, "concept vocabulary differs from Exp 2a v2"
print(f"{len(VOCAB_LIST)} concepts, {len(RARE)} rare")

PRED = {}
for s in ["train", "validation", "test"]:
    z = np.load(find(f"exp2_v2/retrieval_{s}.npz"))
    assert len(z["pred_cui_idx"]) == len(META[s]), f"{s}: Exp 2a v2 rows do not match the embeddings"
    PRED[s] = {"idx": z["pred_cui_idx"][:, :N_CONC].astype(np.int64),
               "score": z["pred_cui_score"][:, :N_CONC].astype(np.float32)}

START_CKPT = find("exp1/cap_prompt/best_mapper.pt", required=False)
if START_CKPT is None:
    START_CKPT = find("clipcap_biomedclip_transformer/best_mapper.pt")
    print("WARNING: Exp 1b mapper not found, starting from B1 instead")
print("start mapper:", START_CKPT)

# %% [markdown]
# ## 2. Retrieval (identical to Exp 1b: BiomedCLIP image-to-text, training captions, no self-retrieval)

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


@torch.no_grad()
def encode_text(texts):
    out = []
    for s in range(0, len(texts), 256):
        with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
            out.append(_clip.encode_text(_tok(texts[s:s + 256]).to(DEVICE)).float().cpu())
    return torch.cat(out)


Ttxt = encode_text(TRAIN_CAPS)
names = {}
with open(find("rocov2_concepts/cui_mapping.csv")) as fh:
    for r in csv.DictReader(fh):
        names[r["CUI"]] = r["Canonical name"]
CONC_EMB = F.normalize(encode_text([names.get(c, c) for c in VOCAB_LIST]), dim=-1)
TXT_EMB = F.normalize(Ttxt, dim=-1)
del _clip; torch.cuda.empty_cache() if DEVICE == "cuda" else None

I2T = {"train": topk(Xtr, Ttxt, N_CAND, True), "validation": topk(Xva, Ttxt, N_CAND, False),
       "test": topk(Xte, Ttxt, N_CAND, False)}
print("retrieval done")

# %% [markdown]
# ## 3. Memory features (candidate captions and predicted concepts)

# %%
def features(split):
    v, idx = I2T[split]
    n = len(idx)
    cf = np.zeros((n, N_CAND, 5), np.float32)
    cf[..., 0] = v.numpy()
    cf[..., 1] = (v - v[:, :1]).numpy()
    kf = np.zeros((n, N_CONC, 3), np.float32)
    if USE_CONCEPTS:
        pidx, psc = PRED[split]["idx"], PRED[split]["score"]
        w_all = np.exp(psc - psc.max(1, keepdims=True)); w_all /= w_all.sum(1, keepdims=True)
        idx_l = idx.tolist()
        for q in range(n):
            top = [VOCAB_LIST[i] for i in pidx[q]]
            w = w_all[q]
            s3 = set(top[:M_SET]); G = sum(IDF.get(c, 0) for c in s3)
            for r, j in enumerate(idx_l[q]):
                cs = TRAIN_SETS[j]
                tp = sum(IDF.get(c, 0) for c in cs & s3); p = sum(IDF.get(c, 0) for c in cs)
                cf[q, r, 2] = 0.0 if p + G == 0 else 2 * tp / (p + G)
                cf[q, r, 3] = sum(wk for c, wk in zip(top, w) if c in cs)
                cf[q, r, 4] = sum(1 for c in top if c in cs and c in RARE)
            kf[q, :, 0] = w
            kf[q, :, 1] = [c in RARE for c in top]
            kf[q, :, 2] = [IDF.get(c, 0) / MAX_IDF for c in top]
    return {"ci": idx, "cf": torch.from_numpy(cf), "ki": torch.from_numpy(PRED[split]["idx"]),
            "kf": torch.from_numpy(kf)}


t0 = time.time()
MEM = {s: features(s) for s in ["train", "validation", "test"]}
print(f"memory features in {(time.time()-t0)/60:.1f} min")

# %% [markdown]
# ## 4. Model: Exp 1b + gated cross-attention over the memory

# %%
class TransformerMapper(nn.Module):
    """ClipCap's transformer mapper (same as B1 / Exp 1)."""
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


class Memory(nn.Module):
    def __init__(self, d, d_txt):
        super().__init__()
        self.cap_txt, self.cap_f = nn.Linear(d_txt, d), nn.Linear(5, d)
        self.con_txt, self.con_f = nn.Linear(d_txt, d), nn.Linear(3, d)
        self.cap_rank, self.con_rank = nn.Parameter(torch.zeros(N_CAND, d)), nn.Parameter(torch.zeros(N_CONC, d))
        self.kind = nn.Parameter(torch.zeros(2, d))
        self.ln = nn.LayerNorm(d)

    def forward(self, cap_emb, cap_f, con_emb=None, con_f=None):
        m = self.cap_txt(cap_emb) + self.cap_f(cap_f) + self.cap_rank + self.kind[0]
        if con_emb is not None:
            k = self.con_txt(con_emb) + self.con_f(con_f) + self.con_rank + self.kind[1]
            m = torch.cat([m, k], dim=1)
        return self.ln(m)


class GatedXAttn(nn.Module):
    """Flamingo-style: x + tanh(g) * CrossAttn(x, memory); gates start at 0 -> identity."""
    def __init__(self, d, heads=8):
        super().__init__()
        self.ln_q, self.ln_f = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        g0 = math.atanh(GATE_INIT)
        self.g_attn, self.g_ff = nn.Parameter(torch.full((1,), g0)), nn.Parameter(torch.full((1,), g0))

    def forward(self, x, mem):
        a, w = self.attn(self.ln_q(x), mem, mem, need_weights=True, average_attn_weights=True)
        x = x + torch.tanh(self.g_attn) * a
        x = x + torch.tanh(self.g_ff) * self.ff(self.ln_f(x))
        return x, w


class FusionCap(nn.Module):
    def __init__(self, dim_in, d_txt):
        super().__init__()
        from transformers import GPT2LMHeadModel
        self.gpt = GPT2LMHeadModel.from_pretrained("gpt2")
        for p in self.gpt.parameters():
            p.requires_grad = False
        d = self.gpt.config.n_embd
        self.mapper = TransformerMapper(dim_in, d, PREFIX_LEN, PREFIX_LEN, MAPPER_LAYERS)
        self.memory = Memory(d, d_txt)
        self.xattn = nn.ModuleList(GatedXAttn(d) for _ in range(XATTN_LAYERS))

    def train(self, mode=True):
        super().train(mode); self.gpt.eval()
        return self

    def inputs(self, img, mem_in, ids):
        prefix = self.mapper(img)
        mem = self.memory(*mem_in)
        w = None
        for blk in self.xattn:
            prefix, w = blk(prefix, mem)
        return torch.cat([prefix, self.gpt.transformer.wte(ids)], dim=1), w

    def forward(self, img, mem_in, ids, att, lossmask):
        emb, _ = self.inputs(img, mem_in, ids)
        att = torch.cat([torch.ones(att.shape[0], PREFIX_LEN, device=att.device, dtype=att.dtype), att], 1)
        logits = self.gpt(inputs_embeds=emb, attention_mask=att).logits[:, PREFIX_LEN - 1:-1]
        labels = ids.masked_fill(lossmask == 0, -100)
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1), ignore_index=-100)

# %% [markdown]
# ## 5. Inputs (text prompt identical to Exp 1b)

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


DATA = {}
for s in ["train", "validation", "test"]:
    T, M = caption_ids(META[s])
    DATA[s] = {"X": RAW[s], "P": prompt_ids(I2T[s][1][:, :K_PROMPT]), "T": T, "M": M, **MEM[s]}
TXT_EMB_D, CONC_EMB_D = TXT_EMB.to(DEVICE), CONC_EMB.to(DEVICE)


def subset(d, n):
    return {k: v[:n] for k, v in d.items()}


def mem_inputs(d, b):
    cap = (TXT_EMB_D[d["ci"][b].to(DEVICE)], d["cf"][b].to(DEVICE))
    if not USE_CONCEPTS:
        return cap
    return cap + (CONC_EMB_D[d["ki"][b].to(DEVICE)], d["kf"][b].to(DEVICE))


def batches(d, bs, shuffle):
    n = len(d["X"])
    idx = torch.randperm(n) if shuffle else torch.arange(n)
    for s in range(0, n, bs):
        b = idx[s:s + bs]
        P = d["P"][b]
        ids = torch.cat([P, d["T"][b]], 1)
        att = torch.cat([torch.ones_like(P), d["M"][b]], 1)
        lm = torch.cat([torch.zeros_like(P), d["M"][b]], 1)
        yield d["X"][b].to(DEVICE), mem_inputs(d, b), ids.to(DEVICE), att.to(DEVICE), lm.to(DEVICE)

# %% [markdown]
# ## 6. Train / generate / score

# %%
def train(dtr, dva, epochs, out_dir):
    model = FusionCap(dtr["X"].shape[1], TXT_EMB.shape[1]).to(DEVICE)
    model.mapper.load_state_dict(torch.load(START_CKPT, map_location="cpu"))
    from transformers import get_linear_schedule_with_warmup
    new = list(model.memory.parameters()) + list(model.xattn.parameters())
    groups = [{"params": new, "lr": LR_NEW}]
    if FREEZE_MAPPER:
        for p in model.mapper.parameters():
            p.requires_grad = False
    else:
        groups.append({"params": model.mapper.parameters(), "lr": LR_MAPPER})
    opt = torch.optim.AdamW(groups)
    steps = epochs * math.ceil(len(dtr["X"]) / BATCH_SIZE)
    sched = get_linear_schedule_with_warmup(opt, min(WARMUP, steps // 10), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params {sum(p.numel() for p in trainable)/1e6:.1f}M, epochs {epochs}")

    def val_loss():
        model.eval(); tot, n = 0.0, 0
        with torch.no_grad():
            for x, mi, ids, att, lm in batches(dva, 128, False):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                    tot += model(x, mi, ids, att, lm).item() * len(x); n += len(x)
        return tot / n

    def gates():
        return [round(float(torch.tanh(b.g_attn)), 4) for b in model.xattn]

    def state():
        return {k: v for k, v in model.state_dict().items() if not k.startswith("gpt.")}

    best = val_loss(); history = [{"epoch": 0, "val_loss": best}]; bad = 0
    print(f"  start val loss {best:.4f}  (equals Exp 1b's 3.266 when GATE_INIT = 0; a bit higher otherwise)")
    torch.save(state(), f"{out_dir}/best_fusion.pt")
    for ep in range(epochs):
        model.train(); t0, tot, n = time.time(), 0.0, 0
        for i, (x, mi, ids, att, lm) in enumerate(batches(dtr, BATCH_SIZE, True)):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                loss = model(x, mi, ids, att, lm)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); n += 1
            if i % 300 == 0:
                print(f"  epoch {ep+1} step {i} loss {loss.item():.3f}  attention gates {gates()}")
        v = val_loss()
        history.append({"epoch": ep + 1, "train_loss": tot / n, "val_loss": v, "gates": gates(),
                        "minutes": (time.time() - t0) / 60})
        print(f"  epoch {ep+1}: train {tot/n:.4f}  val {v:.4f}  gates {gates()}  ({(time.time()-t0)/60:.1f} min)")
        if v < best - 1e-4:
            best, bad = v, 0; torch.save(state(), f"{out_dir}/best_fusion.pt")
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"  early stop: no validation improvement for {PATIENCE} epochs")
                break
    model.load_state_dict(torch.load(f"{out_dir}/best_fusion.pt", map_location=DEVICE), strict=False)
    with open(f"{out_dir}/history.json", "w") as fh:
        json.dump(history, fh, indent=2)
    return model, history


@torch.no_grad()
def generate(model, d):
    """Returns captions and the last block's attention over the memory (mean over prefix tokens)."""
    model.eval(); out, attn = [], []
    n = len(d["X"])
    for s in range(0, n, GEN_BATCH):
        b = torch.arange(s, min(s + GEN_BATCH, n))
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            emb, w = model.inputs(d["X"][b].to(DEVICE), mem_inputs(d, b), d["P"][b].to(DEVICE))
        attn.append(w.float().mean(1).cpu())
        ids = model.gpt.generate(inputs_embeds=emb.float(), attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=DEVICE),
                                 max_new_tokens=MAX_TOKENS, num_beams=NUM_BEAMS, no_repeat_ngram_size=3,
                                 eos_token_id=EOS, pad_token_id=EOS, do_sample=False)
        out.extend(tok.decode(i, skip_special_tokens=True).strip() for i in ids)
        if (s // GEN_BATCH) % 40 == 0:
            print(f"  generated {len(out)}/{n}")
    return out, torch.cat(attn).numpy()


_link = re.compile(r"(https?://\S+|www\.\S+)")
_num = re.compile(r"\d+(?:[.,]\d+)*")
_punct = str.maketrans({c: " " for c in string.punctuation})


def clean(t):
    t = _num.sub(" number ", _link.sub(" ", t.lower()))
    return " ".join(t.translate(_punct).split())


def score(preds, refs, bertscore=RUN_BERTSCORE):
    """ImageCLEF-style, identical to Exp 1 / evaluate.py."""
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


def idf_f1(a, b):
    G = sum(IDF.get(c, 0) for c in a) + sum(IDF.get(c, 0) for c in b)
    return 0.0 if G == 0 else 2 * sum(IDF.get(c, 0) for c in set(a) & set(b)) / G


def attention_report(attn, d, meta):
    """Does the model attend to the retrieved captions whose (true) concepts match the image?"""
    ci = d["ci"].tolist()
    a_cap = attn[:, :N_CAND]
    share_cap = a_cap.sum(1)
    w = a_cap / np.clip(share_cap[:, None], 1e-8, None)
    quality = np.array([[idf_f1(TRAIN_SETS[j], m["cui"]) for j in row] for row, m in zip(ci, meta)])
    rep = {"attention_on_captions": float(share_cap.mean()),
           "attention_on_concepts": float(1 - share_cap.mean()) if USE_CONCEPTS else 0.0,
           "candidate_concept_F1_attention_weighted": float((w * quality).sum(1).mean()),
           "candidate_concept_F1_uniform": float(quality.mean()),
           "candidate_concept_F1_top1_similarity": float(quality[:, 0].mean()),
           "candidate_concept_F1_best_possible": float(quality.max(1).mean()),
           "attention_by_rank": [float(x) for x in w.mean(0)]}
    return rep

# %% [markdown]
# ## 7. Run (tiny check first, then the real run)

# %%
def run(dtr, dva, dte, epochs, out_dir, bertscore=RUN_BERTSCORE):
    os.makedirs(out_dir, exist_ok=True)
    model, history = train(dtr, dva, epochs, out_dir)
    preds, attn = generate(model, dte)
    meta = META["test"][:len(preds)]
    refs = [m["caption"] for m in meta]
    res = score(preds, refs, bertscore)
    best_ep = min(history, key=lambda h: h["val_loss"])["epoch"]
    res |= {"best_val_loss": min(h["val_loss"] for h in history), "start_val_loss": history[0]["val_loss"],
            "extra_epochs_run": len(history) - 1, "best_extra_epoch": best_ep,
            "final_gates": [round(float(torch.tanh(b.g_attn)), 4) for b in model.xattn],
            "attention": attention_report(attn, dte, meta)}
    with open(f"{out_dir}/test_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "ground_truth", "generated"] + [f"retrieved_{j+1}" for j in range(K_PROMPT)]
                   + ["most_attended_caption"] + (["top_predicted_concepts"] if USE_CONCEPTS else []))
        ci = dte["ci"].tolist(); ki = dte["ki"].tolist()
        for q, (m, r, p) in enumerate(zip(meta, refs, preds)):
            row = [m["id"], r, p] + [TRAIN_CAPS[j] for j in ci[q][:K_PROMPT]]
            row.append(TRAIN_CAPS[ci[q][int(attn[q, :N_CAND].argmax())]])
            if USE_CONCEPTS:
                row.append("; ".join(names.get(VOCAB_LIST[k], VOCAB_LIST[k]) for k in ki[q][:5]))
            w.writerow(row)
    with open(f"{out_dir}/test_metrics.json", "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))
    for m, r, p in list(zip(meta, refs, preds))[:3]:
        print(f"  truth: {r[:100]}\n  gen  : {p[:100]}")
    del model; torch.cuda.empty_cache() if DEVICE == "cuda" else None
    return res


if SMOKE_FIRST:
    print("\n######## tiny end-to-end check ########")
    run(subset(DATA["train"], 400), subset(DATA["validation"], 100), subset(DATA["test"], 16), 1,
        f"{WORK}/exp2c_smoke", bertscore=True)
    print("tiny check OK\n")

NAME = f"2c_{RUN_VARIANT}" + ("_fix" if FREEZE_MAPPER or GATE_INIT else "")
print(f"\n################ {NAME} ################")
RES = run(DATA["train"], DATA["validation"], DATA["test"], EXTRA_EPOCHS, f"{OUT}/{NAME}")

# %% [markdown]
# ## 8. Summary

# %%
print(f"\n{'Model':44s} {'BERTScore':>9s} {'ROUGE-1':>8s} {'CIDEr':>7s} {'BLEU-1':>7s} {'val loss':>9s}")
for nm, r in [("Exp 1 control", (0.618, 0.251, 0.244, 0.144, 3.294)),
              ("Exp 1b cap_prompt (start point)", (0.627, 0.250, 0.245, 0.169, 3.266))]:
    print(f"{nm:44s} {r[0]:9.3f} {r[1]:8.3f} {r[2]:7.3f} {r[3]:7.3f} {r[4]:9.4f}")
print(f"{'Exp ' + NAME:44s} {RES.get('BERTScore_F1', float('nan')):9.3f} {RES['ROUGE1_F']:8.3f} {RES['CIDEr']:7.3f} "
      f"{RES['BLEU1']:7.3f} {RES['best_val_loss']:9.4f}")
print("\nattention:", json.dumps(RES["attention"], indent=1))
print(f"\nDONE - download the 'exp2c' folder from the Output panel")
