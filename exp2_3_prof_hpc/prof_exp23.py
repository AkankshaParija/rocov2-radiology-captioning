# %% [markdown]
# # Professor's Exp 2 and Exp 3: Concept-Guided Adaptive Retrieval (+ Dual-Level Concept Consistency)
#
# Follows prof_plan.md exactly, built on **B1** (frozen BiomedCLIP -> mapper -> frozen GPT-2, no text prompt):
#
# 3.1 Concept-guided adaptive retrieval
#   * candidates: top-20 visually similar TRAINING images (BiomedCLIP image-image cosine, never the image itself)
#   * concept prediction: Exp 2a v2's separately trained predictor (training images: 5-fold out-of-fold)
#   * relevance network: scores each candidate from visual similarity, concept similarity (IDF-weighted match
#     between the input's predicted concepts and the candidate's UMLS annotations, soft match, shared rare
#     concepts) and the image embeddings themselves ("usefulness" is learned through the caption loss)
#   * attention fusion: softmax(relevance) weights -> weighted sum of the retrieved image embeddings ->
#     fused with the input embedding via a gate that starts at 0 (so training starts exactly at B1)
#   * mapper + frozen GPT-2 generate the caption
# 3.2.1 cross-image concept consistency loss: KL(target || relevance weights), target = softmax of the
#   concept agreement between the input's PREDICTED concepts and each candidate's annotations
# 3.2.2 prediction-level concept consistency loss: concept head on the fused representation used for
#   generation (mean of the mapper's 10 prefix tokens) vs the input's ground-truth UMLS concepts (ASL loss)
# 3.3 joint training: caption loss + lambda_xcc * L_xcc + lambda_pcc * L_pcc
#
# RUN (or env EXP_RUN): "exp2" (caption loss only), "exp3" (all three losses),
#                      "exp3_xcc" / "exp3_pcc" (one consistency loss each, optional ablations).
# Model selection uses validation CAPTION loss only (same rule for every run); test is used once.
#
# Runs anywhere: Kaggle/Colab, or the HPC via prof_exp23.sbatch (data folders given in EXP_DATA,
# outputs in EXP_WORK). A tiny end-to-end check runs first.

# %%
import os, subprocess, sys
if os.path.isdir("/kaggle/working") or os.path.isdir("/content"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycocoevalcap", "bert-score", "rouge-score",
                    "open_clip_torch"], check=False)

# %%
import json, math, time, random, glob, csv, re, string
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less memory fragmentation
from collections import Counter
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

# ---------------- config ----------------
RUN = os.environ.get("EXP_RUN", "exp3")
LOSSES = {"exp2": (0, 0), "exp3": (1, 1), "exp3_xcc": (1, 0), "exp3_pcc": (0, 1)}[RUN]
LAMBDA_XCC = 0.5               # cross-image concept consistency (KL over 20 candidates, ~0.5-2 at start)
LAMBDA_PCC = 0.1               # prediction-level concept consistency (ASL per positive concept, ~5-8 at start)
XCC_TARGET = os.environ.get("XCC_TARGET", "pred")            # "pred" = predicted input concepts (as in the plan); "true" = annotations
XCC_TEMP = 0.1                 # softmax temperature of the agreement target
N_CAND = int(os.environ.get("N_CAND", "20"))   # 20 as in plan 3.1; 3 = same number as Exp 1
# Exp 4: train the last k GPT-2 blocks (+ final norm), continuing from the trained run in START_CKPT.
# 0 = GPT-2 fully frozen and training starts from B1 (the original Exp 2 / Exp 3).
UNFREEZE_LAYERS = int(os.environ.get("UNFREEZE_LAYERS", "0"))
LR_GPT = 1e-5                  # lower than the mapper so GPT-2 keeps its English
# Exp 5 (1b + Exp 2): also give GPT-2 the top-3 retrieved training captions as a text prompt, exactly as in
# Exp 1b, and start from 1b's trained mapper (gate 0 -> training starts exactly at 1b, val 3.266).
CAP_PROMPT = int(os.environ.get("CAP_PROMPT", "0"))
# where the combined model starts: "1b" = trained Exp 1b mapper (fusion added on top; start val 3.266),
# "b1" = B1's mapper, prompt + fusion learned jointly from the start like 1b itself was (start val ~3.82)
CAP_START = os.environ.get("CAP_START", "1b")
assert CAP_START in ("1b", "b1")
K_PROMPT = 3
CAP_TOKENS = 24
N_CONC = 10
M_SET = 3
RARE_MAX_DF = 50
EXTRA_EPOCHS = 15              # on top of B1's 10 (same budget as Exp 1)
PATIENCE = 3
BATCH_SIZE = 40
LR_MAPPER = 2e-5
LR_NEW = 1e-4
WARMUP = 500
PREFIX_LEN = 10
MAPPER_LAYERS = 8
MAX_TOKENS = 64
NUM_BEAMS = 3
GEN_BATCH = 64
RUN_BERTSCORE = True
BERTSCORE_MODEL = "microsoft/deberta-xlarge-mnli"
SMOKE_FIRST = True
SEED = 0
EXTRA_SEARCH = [p for p in os.environ.get("EXP_DATA", "").split(":") if p]
WORK = os.environ.get("EXP_WORK") or ("/kaggle/working" if os.path.isdir("/kaggle/working")
                                      else ("/content" if os.path.isdir("/content") else "."))
OUT = (f"{WORK}/prof_exp23" + ("_true" if XCC_TARGET == "true" else "") + (f"_top{N_CAND}" if N_CAND != 20 else "")
       + (("_cap" if CAP_START == "1b" else "_capb1") if CAP_PROMPT else ""))
START_CKPT = None
if UNFREEZE_LAYERS:
    # continue from the trained run with the same settings (e.g. prof_exp23/exp2/best_model.pt)
    START_CKPT = os.environ.get("START_CKPT") or f"{OUT}/{RUN}/best_model.pt"
    assert os.path.exists(START_CKPT), f"trained {RUN} model not found at {START_CKPT} (set START_CKPT=...)"
    OUT += f"_ft{UNFREEZE_LAYERS}"
os.makedirs(OUT, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
print("device:", DEVICE, "| run:", RUN, "| neighbours:", N_CAND, "| xcc target:", XCC_TARGET, "| losses (xcc, pcc):", LOSSES, "| out:", OUT)
print("unfreeze last GPT-2 blocks:", UNFREEZE_LAYERS, "| caption prompt:", bool(CAP_PROMPT),
      "| start from:", START_CKPT or ("Exp 1b mapper" if CAP_PROMPT and CAP_START == "1b" else "B1 mapper"))


def retry(fn, *a, tries=6, **k):
    """HPC /scratch sometimes fails writes (errno 14): retry a few times."""
    for t in range(tries):
        try:
            return fn(*a, **k)
        except (OSError, RuntimeError) as e:     # torch.save reports a broken write as RuntimeError
            print(f"  write failed ({e}), retry {t+1}/{tries}"); time.sleep(5 * (t + 1))
    return fn(*a, **k)


def write_text(path, text):
    def _w():
        with open(path, "w", newline="") as fh:
            fh.write(text)
    retry(_w)

# %% [markdown]
# ## 1. Data

# %%
SEARCH = ["/kaggle/input", WORK] + EXTRA_SEARCH


def find(pattern, required=True):
    for root in SEARCH:
        hits = sorted(glob.glob(f"{root}/**/{pattern}", recursive=True))
        if hits:
            return hits[0]
    if required:
        raise FileNotFoundError(f"could not find {pattern} (searched {SEARCH})")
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
    print(f"[{split}] {len(meta)} images")
    return X, meta


Xtr, mtr = load("train"); Xva, mva = load("validation"); Xte, mte = load("test")
RAW = {"train": Xtr, "validation": Xva, "test": Xte}
META = {"train": mtr, "validation": mva, "test": mte}
TRAIN_SETS = [set(m["cui"]) for m in mtr]
N_TR = len(mtr)
DF = Counter(c for m in mtr for c in set(m["cui"]))
IDF = {c: math.log(N_TR / d) for c, d in DF.items()}
RARE = {c for c, d in DF.items() if d <= RARE_MAX_DF}
VOCAB_LIST = sorted(DF); VIDX = {c: i for i, c in enumerate(VOCAB_LIST)}
_sj = find("exp2_v2/exp2a_v2_summary.json", required=False)
if _sj:
    with open(_sj) as fh:
        assert json.load(fh)["vocab"] == VOCAB_LIST, "concept vocabulary differs from Exp 2a v2"
RARE_IDX = torch.tensor([VIDX[c] for c in VOCAB_LIST if c in RARE])

PRED = {}
for s in ["train", "validation", "test"]:
    z = np.load(find(f"exp2_v2/retrieval_{s}.npz"))
    assert len(z["pred_cui_idx"]) == len(META[s])
    PRED[s] = {"idx": z["pred_cui_idx"][:, :N_CONC].astype(np.int64), "score": z["pred_cui_score"][:, :N_CONC].astype(np.float32)}

B1_CKPT = find("clipcap_biomedclip_transformer/best_mapper.pt")
if CAP_PROMPT and CAP_START == "1b":   # start from Exp 1b's mapper, which was trained with the caption prompt
    B1_CKPT = find("exp1/cap_prompt/best_mapper.pt")
print("start mapper:", B1_CKPT, f"| {len(VOCAB_LIST)} concepts, {len(RARE)} rare")
TRAIN_CAPS = [m["caption"] for m in mtr]

# %% [markdown]
# ## 2. Candidates (top-20 visual) and their features

# %%
@torch.no_grad()
def topk(Q, D, k, exclude_self):
    Q = F.normalize(Q.to(DEVICE), dim=-1); Dt = F.normalize(D.to(DEVICE), dim=-1).T.contiguous()
    vals, idxs = [], []
    for s in range(0, len(Q), 2048):
        sim = Q[s:s + 2048] @ Dt
        if exclude_self:
            r = torch.arange(sim.shape[0], device=DEVICE); sim[r, r + s] = -float("inf")
        v, i = sim.topk(k, dim=1); vals.append(v.cpu()); idxs.append(i.cpu())
    return torch.cat(vals), torch.cat(idxs)


def idf_f1(a, b):
    G = sum(IDF.get(c, 0) for c in a) + sum(IDF.get(c, 0) for c in b)
    return 0.0 if G == 0 else 2 * sum(IDF.get(c, 0) for c in set(a) & set(b)) / G


def build(split):
    v, idx = topk(RAW[split], Xtr, N_CAND, split == "train")
    n = len(idx)
    f = np.zeros((n, N_CAND, 6), np.float32)
    f[..., 0] = v.numpy(); f[..., 1] = (v - v[:, :1]).numpy(); f[..., 5] = np.arange(N_CAND) / N_CAND
    true_agree = np.zeros((n, N_CAND), np.float32)
    pidx, psc = PRED[split]["idx"], PRED[split]["score"]
    w_all = np.exp(psc - psc.max(1, keepdims=True)); w_all /= w_all.sum(1, keepdims=True)
    idx_l = idx.tolist()
    for q in range(n):
        top = [VOCAB_LIST[i] for i in pidx[q]]
        s3 = set(top[:M_SET]); gt = META[split][q]["cui"]
        for r, j in enumerate(idx_l[q]):
            cs = TRAIN_SETS[j]
            f[q, r, 2] = idf_f1(s3, cs)                                   # predicted-concept agreement
            f[q, r, 3] = sum(wk for c, wk in zip(top, w_all[q]) if c in cs)
            f[q, r, 4] = sum(1 for c in top if c in cs and c in RARE)
            true_agree[q, r] = idf_f1(gt, cs)                             # used for analysis / XCC_TARGET="true"
    Y = torch.zeros(n, len(VOCAB_LIST), dtype=torch.uint8)   # 0/1, made float per batch
    for q, m in enumerate(META[split]):
        for c in m["cui"]:
            if c in VIDX:
                Y[q, VIDX[c]] = 1
    return {"X": RAW[split], "ci": idx, "cf": torch.from_numpy(f), "true_agree": torch.from_numpy(true_agree), "Y": Y}


t0 = time.time()
DATA = {s: build(s) for s in ["train", "validation", "test"]}
print(f"candidates + features in {(time.time()-t0)/60:.1f} min")
XTR_D = Xtr.to(DEVICE)

I2T = None
if CAP_PROMPT:   # image-to-text top-3 training captions, identical to Exp 1b (never the image's own caption)
    import open_clip
    BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    _clip, _ = open_clip.create_model_from_pretrained(BIOMEDCLIP)
    _clip = _clip.to(DEVICE).eval(); _otok = open_clip.get_tokenizer(BIOMEDCLIP)
    with torch.no_grad():
        _T = []
        for s in range(0, len(TRAIN_CAPS), 256):
            with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
                _T.append(_clip.encode_text(_otok(TRAIN_CAPS[s:s + 256]).to(DEVICE)).float().cpu())
        Ttxt = torch.cat(_T)
    del _clip
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    I2T = {s: topk(RAW[s], Ttxt, K_PROMPT, s == "train")[1] for s in ["train", "validation", "test"]}
    print("caption prompt retrieval done; test image 0 gets:", [TRAIN_CAPS[j][:50] for j in I2T["test"][0].tolist()])

# %% [markdown]
# ## 3. Model: relevance network + attention fusion + B1 mapper + frozen GPT-2 (+ concept head)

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


class AdaptiveRetrievalFusion(nn.Module):
    """Relevance network over the 20 candidates + attention-weighted fusion with the input embedding."""
    def __init__(self, d=512, n_feat=6, hidden=256):
        super().__init__()
        self.q, self.k = nn.Linear(d, hidden), nn.Linear(d, hidden)
        self.rel = nn.Sequential(nn.Linear(2 * hidden + n_feat, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.value = nn.Linear(d, d)
        with torch.no_grad():
            self.value.weight.copy_(torch.eye(d)); self.value.bias.zero_()
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x, cand, feats):
        qn, cn = F.normalize(x, dim=-1), F.normalize(cand, dim=-1)
        q = self.q(qn).unsqueeze(1).expand(-1, cand.shape[1], -1); k = self.k(cn)
        logits = self.rel(torch.cat([q * k, q - k, feats], -1)).squeeze(-1) + 10 * (qn.unsqueeze(1) * cn).sum(-1)
        w = torch.softmax(logits, dim=-1)                                   # relevance weights over candidates
        r = self.value((w.unsqueeze(-1) * cand).sum(1))
        return x + torch.tanh(self.gate) * (r - x), w, logits


class ProfCap(nn.Module):
    def __init__(self, n_concepts):
        super().__init__()
        from transformers import GPT2LMHeadModel
        self.gpt = GPT2LMHeadModel.from_pretrained("gpt2")
        for p in self.gpt.parameters():
            p.requires_grad = False
        n_layers = len(self.gpt.transformer.h)
        self.trainable_gpt = ([f"transformer.h.{i}." for i in range(n_layers - UNFREEZE_LAYERS, n_layers)]
                              + ["transformer.ln_f."]) if UNFREEZE_LAYERS else []
        for name, p in self.gpt.named_parameters():
            if any(name.startswith(pfx) for pfx in self.trainable_gpt):
                p.requires_grad = True                  # wte/wpe (tied to lm_head) stay frozen
        d = self.gpt.config.n_embd
        self.fusion = AdaptiveRetrievalFusion()
        self.mapper = TransformerMapper(512, d, PREFIX_LEN, PREFIX_LEN, MAPPER_LAYERS)
        self.concept_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1024), nn.GELU(), nn.Linear(1024, n_concepts))

    def train(self, mode=True):
        super().train(mode); self.gpt.eval()
        return self

    def prefix(self, x, cand, feats):
        fused, w, logits = self.fusion(x, cand, feats)
        return self.mapper(fused), w, logits

    def forward(self, x, cand, feats, ids, att, lm):
        pre, w, rel_logits = self.prefix(x, cand, feats)
        emb = torch.cat([pre, self.gpt.transformer.wte(ids)], dim=1)
        att = torch.cat([torch.ones(att.shape[0], PREFIX_LEN, device=att.device, dtype=att.dtype), att], 1)
        logits = self.gpt(inputs_embeds=emb, attention_mask=att).logits[:, PREFIX_LEN - 1:-1]
        labels = ids.masked_fill(lm == 0, -100)
        cap = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1), ignore_index=-100)
        return cap, rel_logits, self.concept_head(pre.float().mean(1))


def asl_per_positive(logits, y, gamma_neg=4.0, clip=0.05):
    """Asymmetric loss (Ridnik et al. 2021, as in Exp 2a v2), summed over concepts, divided by #positives."""
    p = torch.sigmoid(logits.float()); p_neg = (p - clip).clamp(min=0)
    pos = y * torch.log(p.clamp(min=1e-8))
    neg = (1 - y) * torch.log((1 - p_neg).clamp(min=1e-8)) * p_neg ** gamma_neg
    return (-(pos + neg).sum(1) / y.sum(1).clamp(min=1)).mean()


def xcc_loss(rel_logits, agree):
    """KL(target || relevance weights) on images where at least one candidate agrees."""
    keep = agree.max(1).values > 0
    if keep.sum() == 0:
        return rel_logits.sum() * 0
    t = torch.softmax(agree[keep] / XCC_TEMP, dim=-1)
    return F.kl_div(F.log_softmax(rel_logits[keep].float(), -1), t, reduction="batchmean")

# %% [markdown]
# ## 4. Train / generate / score

# %%
from transformers import GPT2Tokenizer
tok = GPT2Tokenizer.from_pretrained("gpt2")
EOS = tok.eos_token_id


def caption_ids(meta):
    T = np.full((len(meta), MAX_TOKENS), EOS, dtype=np.int64); M = np.zeros_like(T)
    for i, m in enumerate(meta):
        ids = tok.encode(m["caption"].strip())[:MAX_TOKENS - 1] + [EOS]
        T[i, :len(ids)] = ids; M[i, :len(ids)] = 1
    return torch.from_numpy(T), torch.from_numpy(M)


FILL = tok.encode(" ")[0]
HEAD, SEP, TAIL = tok.encode("Similar images show:"), tok.encode(" |"), tok.encode(". This image shows:")


def prompt_ids(neigh):
    """Exp 1b's fixed-length prompt: every retrieved caption padded to CAP_TOKENS."""
    rows = []
    for nb in neigh.tolist():
        p = list(HEAD)
        for j, ci in enumerate(nb):
            c = tok.encode(" " + TRAIN_CAPS[ci].strip())[:CAP_TOKENS]
            p += c + [FILL] * (CAP_TOKENS - len(c)) + (SEP if j < len(nb) - 1 else [])
        rows.append(p + TAIL)
    return torch.tensor(rows, dtype=torch.long)


for s in DATA:
    DATA[s]["T"], DATA[s]["M"] = caption_ids(META[s])
    DATA[s]["P"] = prompt_ids(I2T[s]) if CAP_PROMPT else torch.zeros(len(META[s]), 0, dtype=torch.long)
print("prompt tokens per image:", DATA["train"]["P"].shape[1])


def subset(d, n):
    return {k: v[:n] for k, v in d.items()}


def batches(d, bs, shuffle):
    n = len(d["X"])
    idx = torch.randperm(n) if shuffle else torch.arange(n)
    for s in range(0, n, bs):
        b = idx[s:s + bs]
        agree = d["cf"][b][..., 2] if XCC_TARGET == "pred" else d["true_agree"][b]
        P, T, M = d["P"][b], d["T"][b], d["M"][b]
        ids = torch.cat([P, T], 1)                                # [prompt (empty without CAP_PROMPT)] + caption
        att = torch.cat([torch.ones_like(P), M], 1)
        lm = torch.cat([torch.zeros_like(P), M], 1)              # loss only on caption tokens
        yield (d["X"][b].to(DEVICE), XTR_D[d["ci"][b].to(DEVICE)], d["cf"][b].to(DEVICE), ids.to(DEVICE),
               att.to(DEVICE), lm.to(DEVICE), agree.to(DEVICE), d["Y"][b].to(DEVICE).float())


def losses(model, batch):
    x, cand, cf, ids, att, lm, agree, Y = batch
    cap, rel_logits, clog = model(x, cand, cf, ids, att, lm)
    lx = xcc_loss(rel_logits, agree) if LOSSES[0] else cap * 0
    lp = asl_per_positive(clog, Y) if LOSSES[1] else cap * 0
    return cap, lx, lp


def train(dtr, dva, epochs, out_dir):
    model = ProfCap(len(VOCAB_LIST)).to(DEVICE)
    if START_CKPT:
        res = model.load_state_dict(torch.load(START_CKPT, map_location="cpu"), strict=False)
        assert not res.unexpected_keys and not [k for k in res.missing_keys if not k.startswith("gpt.")], res
    else:
        model.mapper.load_state_dict(torch.load(B1_CKPT, map_location="cpu"))
    from transformers import get_linear_schedule_with_warmup
    new = list(model.fusion.parameters()) + list(model.concept_head.parameters())
    groups = [{"params": model.mapper.parameters(), "lr": LR_MAPPER}, {"params": new, "lr": LR_NEW}]
    gpt_p = [p for p in model.gpt.parameters() if p.requires_grad]
    if gpt_p:
        groups += [{"params": [p for p in gpt_p if p.ndim >= 2], "lr": LR_GPT, "weight_decay": 0.01},
                   {"params": [p for p in gpt_p if p.ndim < 2], "lr": LR_GPT, "weight_decay": 0.0}]
        print(f"GPT-2 trainable: {sum(p.numel() for p in gpt_p)/1e6:.1f}M ({model.trainable_gpt})")
    opt = torch.optim.AdamW(groups)
    steps = epochs * math.ceil(len(dtr["X"]) / BATCH_SIZE)
    sched = get_linear_schedule_with_warmup(opt, min(WARMUP, steps // 10), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    print(f"trainable params {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M, epochs {epochs}")

    def evaluate():
        model.eval(); tot = np.zeros(3); n = 0
        opt.zero_grad(set_to_none=True)          # free gradient memory before the big validation batches
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        with torch.no_grad():
            for b in batches(dva, 128, False):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                    l = losses(model, b)
                tot += np.array([float(v) for v in l]) * len(b[0]); n += len(b[0])
        return tot / n

    keep_gpt = {"gpt." + n for n, p in model.gpt.named_parameters() if p.requires_grad}

    def state():   # everything except the frozen GPT-2 weights
        return {k: v for k, v in model.state_dict().items() if not k.startswith("gpt.") or k in keep_gpt}

    v = evaluate(); best = v[0]; bad = 0
    history = [{"epoch": 0, "val_caption_loss": v[0], "val_xcc": v[1], "val_pcc": v[2]}]
    print(f"  start val caption loss {best:.4f}  (should be " +
          ("the start run's best val loss, Exp 2: 3.2851)" if START_CKPT else
           ("Exp 1b's 3.266)" if CAP_PROMPT and CAP_START == "1b" else
            ("B1 + prompt, as at the start of 1b: 3.821)" if CAP_PROMPT else "B1's 3.323)"))))
    retry(torch.save, state(), f"{out_dir}/best_model.pt")
    for ep in range(epochs):
        model.train(); t0, tot, n = time.time(), np.zeros(3), 0
        for i, b in enumerate(batches(dtr, BATCH_SIZE, True)):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
                cap, lx, lp = losses(model, b)
                loss = cap + LAMBDA_XCC * lx + LAMBDA_PCC * lp
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += np.array([cap.item(), lx.item(), lp.item()]); n += 1
            if i % 300 == 0:
                print(f"  epoch {ep+1} step {i} caption {cap.item():.3f} xcc {lx.item():.3f} pcc {lp.item():.3f} "
                      f"gate {float(torch.tanh(model.fusion.gate)):.4f}")
        v = evaluate()
        history.append({"epoch": ep + 1, "train_caption_loss": tot[0] / n, "train_xcc": tot[1] / n, "train_pcc": tot[2] / n,
                        "val_caption_loss": v[0], "val_xcc": v[1], "val_pcc": v[2],
                        "gate": float(torch.tanh(model.fusion.gate)), "minutes": (time.time() - t0) / 60})
        print(f"  epoch {ep+1}: train caption {tot[0]/n:.4f}  val caption {v[0]:.4f}  val xcc {v[1]:.4f}  "
              f"val pcc {v[2]:.4f}  gate {history[-1]['gate']:.4f}  ({history[-1]['minutes']:.1f} min)")
        if v[0] < best - 1e-4:
            best, bad = v[0], 0; retry(torch.save, state(), f"{out_dir}/best_model.pt")
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"  early stop: no validation improvement for {PATIENCE} epochs")
                break
    model.load_state_dict(torch.load(f"{out_dir}/best_model.pt", map_location=DEVICE), strict=False)
    write_text(f"{out_dir}/history.json", json.dumps(history, indent=2))
    return model, history


@torch.no_grad()
def generate(model, d):
    model.eval(); out, W, CL = [], [], []
    n = len(d["X"])
    for s in range(0, n, GEN_BATCH):
        b = torch.arange(s, min(s + GEN_BATCH, n))
        x, cand, cf = d["X"][b].to(DEVICE), XTR_D[d["ci"][b].to(DEVICE)], d["cf"][b].to(DEVICE)
        pre, w, _ = model.prefix(x, cand, cf)
        W.append(w.float().cpu()); CL.append(model.concept_head(pre.float().mean(1)).float().cpu())
        emb = torch.cat([pre.float(), model.gpt.transformer.wte(d["P"][b].to(DEVICE))], dim=1)   # + caption prompt (1b)
        ids = model.gpt.generate(inputs_embeds=emb, attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=DEVICE),
                                 max_new_tokens=MAX_TOKENS, num_beams=NUM_BEAMS, no_repeat_ngram_size=3,
                                 eos_token_id=EOS, pad_token_id=EOS, do_sample=False)
        out.extend(tok.decode(i, skip_special_tokens=True).strip() for i in ids)
        if (s // GEN_BATCH) % 40 == 0:
            print(f"  generated {len(out)}/{n}")
    return out, torch.cat(W).numpy(), torch.cat(CL)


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


def retrieval_report(W, d):
    """Do the learned relevance weights favour candidates whose TRUE concepts match the image?"""
    q = d["true_agree"].numpy()[:len(W)]
    top1 = q[np.arange(len(W)), W.argmax(1)]
    return {"candidate_concept_F1_relevance_weighted": float((W * q).sum(1).mean()),
            "candidate_concept_F1_uniform_top20": float(q.mean()),
            "candidate_concept_F1_uniform_top3_visual(Exp1)": float(q[:, :3].mean()),
            "top1_by_relevance_concept_F1": float(top1.mean()),
            "top1_by_visual_similarity_concept_F1": float(q[:, 0].mean()),
            "best_possible_concept_F1": float(q.max(1).mean()),
            "weight_entropy": float(-(W * np.log(W + 1e-9)).sum(1).mean()),
            "mean_weight_by_visual_rank": [round(float(x), 4) for x in W.mean(0)]}


def concept_head_report(CL, d):
    Y = d["Y"][:len(CL)].float()
    top = CL.topk(M_SET, dim=1).indices
    pred = torch.zeros_like(Y).scatter_(1, top, 1)
    tp = (pred * Y).sum(); P = tp / pred.sum(); R = tp / Y.sum()
    rare = torch.zeros(Y.shape[1], dtype=torch.bool); rare[RARE_IDX] = True
    rare_r = (pred[:, rare] * Y[:, rare]).sum() / Y[:, rare].sum().clamp(min=1)
    return {"precision@3": float(P), "recall@3": float(R), "F1@3": float(2 * P * R / (P + R + 1e-9)),
            "rare_recall@3": float(rare_r)}

# %% [markdown]
# ## 5. Run (tiny check first, then the real run)

# %%
def run(dtr, dva, dte, epochs, out_dir, bertscore=RUN_BERTSCORE):
    os.makedirs(out_dir, exist_ok=True)
    model, history = train(dtr, dva, epochs, out_dir)
    preds, W, CL = generate(model, dte)
    meta = META["test"][:len(preds)]
    refs = [m["caption"] for m in meta]
    res = score(preds, refs, bertscore)
    best_ep = min(history, key=lambda h: h["val_caption_loss"])["epoch"]
    res |= {"run": RUN, "losses_xcc_pcc": LOSSES, "lambda_xcc": LAMBDA_XCC, "lambda_pcc": LAMBDA_PCC,
            "xcc_target": XCC_TARGET, "best_val_caption_loss": min(h["val_caption_loss"] for h in history),
            "start_val_caption_loss": history[0]["val_caption_loss"], "extra_epochs_run": len(history) - 1,
            "best_extra_epoch": best_ep, "total_epochs_incl_B1": None if START_CKPT else (18 if CAP_PROMPT and CAP_START == "1b" else 10) + best_ep,
            "cap_start": CAP_START if CAP_PROMPT else None,
            "caption_prompt": bool(CAP_PROMPT),
            "unfreeze_layers": UNFREEZE_LAYERS, "start_checkpoint": START_CKPT,
            "trainable_gpt2_params": sum(p.numel() for p in model.gpt.parameters() if p.requires_grad),
            "final_gate": float(torch.tanh(model.fusion.gate)),
            "retrieval": retrieval_report(W, dte), "concept_head": concept_head_report(CL, dte) if LOSSES[1] else None}
    rows = [["image_id", "ground_truth", "generated", "most_relevant_retrieved_caption", "relevance_weight"]]
    ci = dte["ci"].tolist()
    for q, (m, r, p) in enumerate(zip(meta, refs, preds)):
        j = int(W[q].argmax())
        rows.append([m["id"], r, p, mtr[ci[q][j]]["caption"], round(float(W[q, j]), 4)])
    import io
    buf = io.StringIO(); csv.writer(buf).writerows(rows)
    write_text(f"{out_dir}/test_predictions.csv", buf.getvalue())
    write_text(f"{out_dir}/test_metrics.json", json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    for m, r, p in list(zip(meta, refs, preds))[:3]:
        print(f"  truth: {r[:100]}\n  gen  : {p[:100]}")
    del model; torch.cuda.empty_cache() if DEVICE == "cuda" else None
    return res


if SMOKE_FIRST:
    print("\n######## tiny end-to-end check ########")
    run(subset(DATA["train"], 400), subset(DATA["validation"], 100), subset(DATA["test"], 16), 1,
        f"{WORK}/prof_exp23_smoke_{RUN}", bertscore=True)
    print("tiny check OK\n")

print(f"\n################ {RUN} ################")
RES = run(DATA["train"], DATA["validation"], DATA["test"], EXTRA_EPOCHS, f"{OUT}/{RUN}")

# %%
print(f"\n{'Model':40s} {'BERTScore':>9s} {'ROUGE-1':>8s} {'CIDEr':>7s} {'BLEU-1':>7s}")
for nm, r in [("B1", (0.618, 0.253, 0.236, 0.147)), ("Exp 1 control", (0.618, 0.251, 0.244, 0.144)),
              ("Exp 1a img_avg (prof Exp 1)", (0.620, 0.250, 0.234, 0.147))]:
    print(f"{nm:40s} {r[0]:9.3f} {r[1]:8.3f} {r[2]:7.3f} {r[3]:7.3f}")
print(f"{'prof ' + RUN:40s} {RES.get('BERTScore_F1', float('nan')):9.3f} {RES['ROUGE1_F']:8.3f} {RES['CIDEr']:7.3f} {RES['BLEU1']:7.3f}")
print("DONE")
