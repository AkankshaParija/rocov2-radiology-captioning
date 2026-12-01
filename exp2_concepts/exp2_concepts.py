# %% [markdown]
# # Experiment 2, steps 2a + 2b: concept predictor and concept-aware retrieval (CPU only)
#
# **2a. Concept predictor.** An MLP on the frozen BiomedCLIP image embedding predicts the
# image's UMLS concepts (official ROCOv2 labels, ~1,950 CUIs). Its logits are fused with
# BiomedCLIP's own zero-shot score for each concept NAME (`logit + alpha * z`; this helped
# rare concepts in our earlier check). alpha and the decision threshold are tuned on validation.
#
# **Honest training-set predictions (out-of-fold).** Exp 2c trains on the training set, so
# it needs concept predictions for training images too. A predictor that has seen an image
# predicts its concepts almost perfectly, but at test time it is much worse; the fusion
# model would learn to over-trust concepts. So training images get **5-fold out-of-fold**
# predictions: each fifth is predicted by a model trained on the other four-fifths.
#
# **2b. Concept-aware retrieval (no training).** For each image: top-20 visually similar
# training images (never itself) -> re-rank by
# `(1 - lambda) * visual similarity + lambda * concept match`, where concept match is the
# IDF-weighted agreement between the image's *predicted* concepts and the candidate's *true*
# concepts. lambda is tuned on validation. We then check on test whether re-ranking retrieves
# neighbours with more correct concepts than plain visual retrieval.
#
# Outputs (in `exp2/`) are the inputs for Exp 2c (the attention-fusion model).
#
# Runs on CPU or GPU (uses the GPU automatically if present). Kaggle: Internet ON, inputs = your `b1-files` and `rocov2-concepts`
# datasets (they provide `emb_biomedclip/` and `rocov2_concepts/`). Runtime about 30-45 min on CPU.

# %%
import os, subprocess, sys
if os.path.isdir("/kaggle/working") or os.path.isdir("/content"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch", "pycocoevalcap"], check=False)

# %%
import json, math, time, glob, csv
from collections import Counter
import numpy as np
import torch, torch.nn as nn

# ---------------- config ----------------
FOLDS = 5
K_CAND = 20                    # visual candidates per image
K_KEEP = 3                     # neighbours kept after re-ranking (passed to Exp 2c)
RARE_MAX_DF = 50               # a CUI is "rare" if it appears in <= 50 training images
PRED_TOP = 30                  # predicted CUIs kept per image (soft concept query)
ALPHAS = [0.0, 0.5, 1.0, 2.0, 4.0]
THRESHOLDS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
HIDDEN = 1024
MAX_EPOCHS = 30
PATIENCE = 3
SMOKE = False
SEED = 0
EXTRA_SEARCH = []

BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else ("/content" if os.path.isdir("/content") else ".")
OUT = f"{WORK}/exp2"
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(SEED); np.random.seed(SEED)
torch.set_num_threads(os.cpu_count() or 4)
DEV = "cuda" if torch.cuda.is_available() else "cpu"     # GPU if the runtime has one, else CPU
print("device:", DEV)
SEARCH = ["/kaggle/input", WORK] + EXTRA_SEARCH


def find(pattern):
    for root in SEARCH:
        hits = sorted(glob.glob(f"{root}/**/{pattern}", recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{pattern} not found under {SEARCH} - is the b1-files dataset attached?")

# %% [markdown]
# ## 1. Data: embeddings + official concepts

# %%
CSV = {"train": "train_concepts.csv", "validation": "valid_concepts.csv", "test": "test_concepts.csv"}


def load(split):
    e = find(f"emb_biomedclip/{split}_emb.npy")
    X = np.load(e).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)                  # cosine space
    with open(e.replace("_emb.npy", "_meta.json")) as fh:
        meta = json.load(fh)
    with open(find(f"rocov2_concepts/{CSV[split]}")) as fh:
        off = {r["ID"]: [c for c in r["CUIs"].split(";") if c] for r in csv.DictReader(fh)}
    for m in meta:
        m["cui"] = off.get(m["id"], [])
    if SMOKE:
        n = {"train": 2000, "validation": 300, "test": 300}[split]
        X, meta = X[:n], meta[:n]
    print(f"[{split}] {len(meta)} images, {sum(m['id'] not in off for m in meta)} without official concepts")
    return X, meta


Xtr, mtr = load("train"); Xva, mva = load("validation"); Xte, mte = load("test")
N = len(mtr)
df = Counter(c for m in mtr for c in set(m["cui"]))
IDF = {c: math.log(N / d) for c, d in df.items()}
RARE = {c for c, d in df.items() if d <= RARE_MAX_DF}
VOCAB = {c: i for i, c in enumerate(sorted(df))}
INV = {i: c for c, i in VOCAB.items()}
print(f"distinct CUIs {len(VOCAB)}, rare CUIs {len(RARE)}")


def multi_hot(meta):
    Y = np.zeros((len(meta), len(VOCAB)), dtype=np.float32)
    for i, m in enumerate(meta):
        for c in m["cui"]:
            if c in VOCAB:
                Y[i, VOCAB[c]] = 1
    return Y


Ytr, Yva, Yte = multi_hot(mtr), multi_hot(mva), multi_hot(mte)

# %% [markdown]
# ## 2a. Concept predictor (MLP + zero-shot fusion), out-of-fold on train

# %%
def train_mlp(X, Y, Xv, Yv):
    model = nn.Sequential(nn.Linear(X.shape[1], HIDDEN), nn.GELU(), nn.Dropout(0.3), nn.Linear(HIDDEN, Y.shape[1])).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    X, Y, Xv, Yv = (torch.from_numpy(a).to(DEV) for a in (X, Y, Xv, Yv))
    best, state, bad = 1e9, None, 0
    for ep in range(1 if SMOKE else MAX_EPOCHS):
        model.train(); perm = torch.randperm(len(X), device=DEV)
        for s in range(0, len(perm), 512):
            b = perm[s:s + 512]
            opt.zero_grad(); lossf(model(X[b]), Y[b]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xv), Yv).item()
        if vl < best - 1e-5:
            best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    print(f"    stopped after {ep+1} epochs, val BCE {best:.5f}")
    return model


def mlp_logits(model, X):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(X[s:s + 8192]).to(DEV)).cpu().numpy() for s in range(0, len(X), 8192)])


t0 = time.time()
print("final predictor (all training images) ...")
final = train_mlp(Xtr, Ytr, Xva, Yva)
H = {"validation": mlp_logits(final, Xva), "test": mlp_logits(final, Xte)}
print(f"out-of-fold predictions for the training set ({FOLDS} folds) ...")
H["train"] = np.zeros((N, len(VOCAB)), dtype=np.float32)
folds = np.array_split(np.random.permutation(N), FOLDS)
for f, hold in enumerate(folds):
    keep = np.setdiff1d(np.arange(N), hold)
    print(f"  fold {f+1}/{FOLDS}")
    H["train"][hold] = mlp_logits(train_mlp(Xtr[keep], Ytr[keep], Xva, Yva), Xtr[hold])
print(f"predictors trained in {(time.time()-t0)/60:.1f} min")

# zero-shot: BiomedCLIP text embedding of every concept name
import open_clip
with open(find("rocov2_concepts/cui_mapping.csv")) as fh:
    NAMES = {r["CUI"]: r["Canonical name"] for r in csv.DictReader(fh)}
clip, _ = open_clip.create_model_from_pretrained(BIOMEDCLIP)
ctok = open_clip.get_tokenizer(BIOMEDCLIP)
clip.eval()
texts = [f"this is an image of {NAMES.get(INV[i], INV[i])}" for i in range(len(VOCAB))]
with torch.no_grad():
    T = np.concatenate([clip.encode_text(ctok(texts[s:s + 256]), normalize=True).numpy()
                        for s in range(0, len(texts), 256)]).astype(np.float32)
del clip
Ztr_raw = Xtr @ T.T
mu, sd = Ztr_raw.mean(0), Ztr_raw.std(0) + 1e-6                     # per-concept standardisation (train stats)
Z = {"train": (Ztr_raw - mu) / sd, "validation": (Xva @ T.T - mu) / sd, "test": (Xte @ T.T - mu) / sd}
del Ztr_raw


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sets_from_probs(P, thr):
    out = []
    for p in P:
        idx = np.where(p >= thr)[0]
        out.append([INV[i] for i in (idx if len(idx) else [int(p.argmax())])])
    return out


def prf(pred_sets, gt_sets, restrict=None):
    """Sample-averaged precision / recall / F1 (restrict = only these CUIs count)."""
    P, R, F = [], [], []
    for p, g in zip(pred_sets, gt_sets):
        p, g = set(p), set(g)
        if restrict is not None:
            p, g = p & restrict, g & restrict
            if not g:
                continue
        if not g and not p:
            continue
        tp = len(p & g); pr = tp / len(p) if p else 0.0; rc = tp / len(g) if g else 0.0
        P.append(pr); R.append(rc); F.append(0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
    return float(np.mean(P)) if P else 0.0, float(np.mean(R)) if R else 0.0, float(np.mean(F)) if F else 0.0


gt = {"train": [m["cui"] for m in mtr], "validation": [m["cui"] for m in mva], "test": [m["cui"] for m in mte]}
# tune alpha and threshold on validation (concept F1)
best = (-1, None, None)
for a in ALPHAS:
    Pv = sigmoid(H["validation"] + a * Z["validation"])
    for t in THRESHOLDS:
        f1 = prf(sets_from_probs(Pv, t), gt["validation"])[2]
        if f1 > best[0]:
            best = (f1, a, t)
_, ALPHA, THR = best
print(f"tuned on validation: alpha {ALPHA}, threshold {THR}")
PROB = {s: sigmoid(H[s] + ALPHA * Z[s]).astype(np.float32) for s in ["train", "validation", "test"]}
PROB_MLP = {s: sigmoid(H[s]).astype(np.float32) for s in ["train", "validation", "test"]}

DET = {}
for s in ["train", "validation", "test"]:
    for name, P in [("mlp_only", PROB_MLP[s]), ("mlp+zeroshot", PROB[s])]:
        a = prf(sets_from_probs(P, THR), gt[s]); r = prf(sets_from_probs(P, THR), gt[s], RARE)
        DET[f"{s}/{name}"] = {"precision": a[0], "recall": a[1], "F1": a[2], "rare_recall": r[1], "rare_F1": r[2]}
print("\n===== 2a: concept prediction (train = out-of-fold) =====")
print(f"{'split / predictor':28s} {'P':>7s} {'R':>7s} {'F1':>7s} {'rareR':>7s} {'rareF1':>7s}")
for k, v in DET.items():
    print(f"{k:28s} {v['precision']:7.3f} {v['recall']:7.3f} {v['F1']:7.3f} {v['rare_recall']:7.3f} {v['rare_F1']:7.3f}")

# %% [markdown]
# ## 2b. Concept-aware retrieval: top-20 visual -> re-rank with predicted concepts

# %%
def topk_visual(Q, k, exclude_self):
    D = torch.from_numpy(Xtr).to(DEV); vals, idxs = [], []
    for s in range(0, len(Q), 2048):
        sim = torch.from_numpy(Q[s:s + 2048]).to(DEV) @ D.T
        if exclude_self:
            r = torch.arange(sim.shape[0], device=DEV); sim[r, r + s] = -float("inf")
        v, i = sim.topk(k, dim=1); vals.append(v.cpu().numpy()); idxs.append(i.cpu().numpy())
    return np.concatenate(vals), np.concatenate(idxs)


def soft_query(p):
    idx = np.argsort(-p)[:PRED_TOP]
    return {INV[i]: float(p[i]) for i in idx}


def concept_match(sims, idxs, P):
    """IDF-weighted soft F1 between each image's predicted concepts and each candidate's true ones."""
    out = np.zeros_like(sims)
    for q in range(len(idxs)):
        g = soft_query(P[q]); G = sum(IDF.get(c, 0) * v for c, v in g.items())
        for r, j in enumerate(idxs[q]):
            cs = set(mtr[j]["cui"])
            tp = sum(IDF.get(c, 0) * g.get(c, 0) for c in cs); p = sum(IDF.get(c, 0) for c in cs)
            out[q, r] = 0.0 if p + G == 0 else 2 * tp / (p + G)
    return out


def rerank(sims, cm, lam):
    lo, hi = sims.min(1, keepdims=True), sims.max(1, keepdims=True)
    return np.argsort(-((1 - lam) * (sims - lo) / (hi - lo + 1e-8) + lam * cm), axis=1)


def neighbour_quality(order, idxs, split, k):
    """Concept quality of the top-k neighbours: F1 of their pooled true CUIs vs the image's true CUIs."""
    chosen = np.take_along_axis(idxs, order[:, :k], 1)
    pooled = [sorted({c for j in row for c in mtr[j]["cui"]}) for row in chosen]
    top1 = [mtr[row[0]]["cui"] for row in chosen]
    a = prf(top1, gt[split]); r = prf(top1, gt[split], RARE); rk = prf(pooled, gt[split], RARE)
    return {"top1_concept_F1": a[2], "top1_rare_F1": r[2], f"top{k}_rare_recall": rk[1]}, chosen


RET = {}
for s in ["validation", "test", "train"]:
    t0 = time.time()
    sims, idxs = topk_visual({"train": Xtr, "validation": Xva, "test": Xte}[s], K_CAND, s == "train")
    RET[s] = {"sims": sims, "idxs": idxs, "cm": concept_match(sims, idxs, PROB[s])}
    if s == "test":                                               # upper bound, for the report only
        RET[s]["cm_oracle"] = concept_match(sims, idxs, Yte)
    print(f"[{s}] retrieval + concept match in {(time.time()-t0)/60:.1f} min")

curve = {l: neighbour_quality(rerank(RET["validation"]["sims"], RET["validation"]["cm"], l),
                              RET["validation"]["idxs"], "validation", K_KEEP)[0]["top1_rare_F1"] for l in LAMBDAS}
LAM = max(curve, key=curve.get)
print("\n[validation] top-1 rare F1 by lambda:", {k: round(v, 4) for k, v in curve.items()}, "-> best", LAM)

ROWS = {}
for name, cm_key, lam in [("visual only", "cm", 0.0), (f"visual + predicted concepts (lambda {LAM})", "cm", LAM),
                          ("visual + TRUE concepts (upper bound, lambda 0.5)", "cm_oracle", 0.5)]:
    ROWS[name] = neighbour_quality(rerank(RET["test"]["sims"], RET["test"][cm_key], lam), RET["test"]["idxs"], "test", K_KEEP)[0]
print("\n===== 2b: retrieval quality on TEST (top-20 visual candidates, re-ranked) =====")
cols = ["top1_concept_F1", "top1_rare_F1", f"top{K_KEEP}_rare_recall"]
print(f"{'retrieval':52s}" + "".join(f"{c:>20s}" for c in cols))
for k, v in ROWS.items():
    print(f"{k:52s}" + "".join(f"{v[c]:20.4f}" for c in cols))

# %% [markdown]
# ## 3. Save everything Exp 2c needs

# %%
for s in ["train", "validation", "test"]:
    r = RET[s]
    order = rerank(r["sims"], r["cm"], LAM)
    top_idx = np.argsort(-PROB[s], axis=1)[:, :PRED_TOP]
    np.savez_compressed(f"{OUT}/retrieval_{s}.npz",
                        cand_idx=r["idxs"].astype(np.int32),            # top-20 visual candidates (train indices)
                        cand_visual_sim=r["sims"].astype(np.float16),
                        cand_concept_match=r["cm"].astype(np.float16),
                        reranked_order=order.astype(np.int8),           # positions into cand_idx, best first
                        pred_cui_idx=top_idx.astype(np.int16),          # top-30 predicted CUIs (vocab index)
                        pred_cui_prob=np.take_along_axis(PROB[s], top_idx, 1).astype(np.float16))
with open(f"{OUT}/exp2ab_summary.json", "w") as fh:
    json.dump({"alpha": ALPHA, "threshold": THR, "lambda": LAM, "lambda_curve_val": curve,
               "concept_prediction": DET, "retrieval_test": ROWS, "vocab": [INV[i] for i in range(len(VOCAB))],
               "rare_max_df": RARE_MAX_DF, "train_predictions": "5-fold out-of-fold"}, fh, indent=1)
print(f"\nSaved retrieval_*.npz and exp2ab_summary.json in {OUT}")
print("DONE - paste the two tables above (2a and 2b)")
