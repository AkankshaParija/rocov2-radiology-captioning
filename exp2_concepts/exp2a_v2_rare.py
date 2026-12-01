# %% [markdown]
# # Experiment 2a v2: a concept predictor that can find RARE concepts (then 2b again)
#
# v1 found common concepts (F1 0.59) but **0% of rare ones**, so concept-aware retrieval was
# switched off (lambda = 0). Three fixes, all tuned on validation, test used once:
#
# 1. **Asymmetric loss (ASL)** instead of plain BCE. With ~1,950 labels and ~3 positives per
#    image, BCE mostly learns "absent". ASL down-weights easy negatives so rare positives
#    still produce a learning signal (Ridnik et al., ICCV 2021).
# 2. **Score relative to how common a concept is ("lift").** A rare concept predicted at 3%
#    is far above its 0.05% base rate. Ranking score:
#    `s_c = logit_c + alpha * zeroshot_c - beta * logit(prior_c)`
#    (beta = 0: raw probability; beta = 1: full lift.)
# 3. **Predict the top-M concepts per image** (M tuned) instead of a probability threshold
#    that rare concepts never pass, and tune for **both** overall and rare-concept F1
#    (objective = mean of the two), so the zero-shot boost is not thrown away again.
#
# Training images get **5-fold out-of-fold** predictions (as in v1). Then 2b is re-run:
# top-20 visual candidates re-ranked with the new predicted concepts; lambda tuned on validation.
#
# Colab: GPU runtime (A100/L4/T4). Same setup cell as before (mount Drive, unzip b1_files.zip
# and rocov2_concepts.zip, unmount). Runtime about 15-25 min on a GPU.

# %%
import os, subprocess, sys
if os.path.isdir("/kaggle/working") or os.path.isdir("/content"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch"], check=False)

# %%
import json, math, time, glob, csv
from collections import Counter
import numpy as np
import torch, torch.nn as nn

# ---------------- config ----------------
FOLDS = 5
K_CAND = 20
K_KEEP = 3
RARE_MAX_DF = 50
LOSSES = ["bce", "asl"]
ALPHAS = [0.0, 0.5, 1.0, 2.0, 4.0]          # weight of the zero-shot score
BETAS = [0.0, 0.5, 1.0]                      # 0 = raw probability ranking, 1 = full "lift"
MS = [3, 5, 8, 10]                           # concepts predicted per image
LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
HIDDEN = 1024
MAX_EPOCHS = 30
PATIENCE = 3
SEED = 0
EXTRA_SEARCH = []

BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else ("/content" if os.path.isdir("/content") else ".")
OUT = f"{WORK}/exp2_v2"
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(SEED); np.random.seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV)
SEARCH = ["/kaggle/input", WORK] + EXTRA_SEARCH


def find(pattern):
    for root in SEARCH:
        hits = sorted(glob.glob(f"{root}/**/{pattern}", recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{pattern} not found under {SEARCH}")

# %% [markdown]
# ## 1. Data

# %%
CSV = {"train": "train_concepts.csv", "validation": "valid_concepts.csv", "test": "test_concepts.csv"}


def load(split):
    e = find(f"emb_biomedclip/{split}_emb.npy")
    X = np.load(e).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    with open(e.replace("_emb.npy", "_meta.json")) as fh:
        meta = json.load(fh)
    with open(find(f"rocov2_concepts/{CSV[split]}")) as fh:
        off = {r["ID"]: [c for c in r["CUIs"].split(";") if c] for r in csv.DictReader(fh)}
    for m in meta:
        m["cui"] = off.get(m["id"], [])
    print(f"[{split}] {len(meta)} images")
    return X, meta


Xtr, mtr = load("train"); Xva, mva = load("validation"); Xte, mte = load("test")
N = len(mtr)
df = Counter(c for m in mtr for c in set(m["cui"]))
IDF = {c: math.log(N / d) for c, d in df.items()}
RARE = {c for c, d in df.items() if d <= RARE_MAX_DF}
VOCAB = {c: i for i, c in enumerate(sorted(df))}
INV = {i: c for c, i in VOCAB.items()}
PRIOR = np.array([df[INV[i]] / N for i in range(len(VOCAB))], dtype=np.float32)
LOGIT_PRIOR = np.log(PRIOR / (1 - PRIOR))
print(f"distinct CUIs {len(VOCAB)}, rare CUIs {len(RARE)}")


def multi_hot(meta):
    Y = np.zeros((len(meta), len(VOCAB)), dtype=np.float32)
    for i, m in enumerate(meta):
        for c in m["cui"]:
            if c in VOCAB:
                Y[i, VOCAB[c]] = 1
    return Y


Ytr, Yva, Yte = multi_hot(mtr), multi_hot(mva), multi_hot(mte)
GT = {"train": [m["cui"] for m in mtr], "validation": [m["cui"] for m in mva], "test": [m["cui"] for m in mte]}

# %% [markdown]
# ## 2. Predictors (BCE and ASL)

# %%
def asl_loss(logits, y, gamma_neg=4.0, gamma_pos=0.0, clip=0.05):
    """Asymmetric loss (Ridnik et al. 2021): easy negatives are down-weighted and shifted."""
    p = torch.sigmoid(logits)
    p_neg = (p - clip).clamp(min=0)
    pos = y * torch.log(p.clamp(min=1e-8)) * (1 - p) ** gamma_pos
    neg = (1 - y) * torch.log((1 - p_neg).clamp(min=1e-8)) * p_neg ** gamma_neg
    return -(pos + neg).sum(1).mean()


def bce_loss(logits, y):
    return nn.functional.binary_cross_entropy_with_logits(logits, y)


LOSS_FN = {"bce": bce_loss, "asl": asl_loss}


def train_mlp(X, Y, Xv, Yv, loss_name):
    lossf = LOSS_FN[loss_name]
    model = nn.Sequential(nn.Linear(X.shape[1], HIDDEN), nn.GELU(), nn.Dropout(0.3), nn.Linear(HIDDEN, Y.shape[1])).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    X, Y, Xv, Yv = (torch.from_numpy(a).to(DEV) for a in (X, Y, Xv, Yv))
    best, state, bad = 1e18, None, 0
    for ep in range(MAX_EPOCHS):
        model.train(); perm = torch.randperm(len(X), device=DEV)
        for s in range(0, len(perm), 512):
            b = perm[s:s + 512]
            opt.zero_grad(); lossf(model(X[b]), Y[b]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xv), Yv).item()
        if vl < best * (1 - 1e-5):
            best, bad, state = vl, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    print(f"    [{loss_name}] stopped after {ep+1} epochs, val loss {best:.5f}")
    return model


def logits_of(model, X):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(X[s:s + 8192]).to(DEV)).cpu().numpy() for s in range(0, len(X), 8192)])


t0 = time.time()
H = {}
for ln in LOSSES:
    print(f"training full predictor with {ln} ...")
    m = train_mlp(Xtr, Ytr, Xva, Yva, ln)
    H[ln] = {"validation": logits_of(m, Xva), "test": logits_of(m, Xte)}
print(f"predictors trained in {(time.time()-t0)/60:.1f} min")

# zero-shot scores from BiomedCLIP's text tower (concept names)
import open_clip
with open(find("rocov2_concepts/cui_mapping.csv")) as fh:
    NAMES = {r["CUI"]: r["Canonical name"] for r in csv.DictReader(fh)}
clip, _ = open_clip.create_model_from_pretrained(BIOMEDCLIP)
ctok = open_clip.get_tokenizer(BIOMEDCLIP)
clip = clip.to(DEV).eval()
texts = [f"this is an image of {NAMES.get(INV[i], INV[i])}" for i in range(len(VOCAB))]
with torch.no_grad():
    T = np.concatenate([clip.encode_text(ctok(texts[s:s + 256]).to(DEV), normalize=True).float().cpu().numpy()
                        for s in range(0, len(texts), 256)])
del clip
if DEV == "cuda":
    torch.cuda.empty_cache()
Ztr = Xtr @ T.T
MU, SD = Ztr.mean(0), Ztr.std(0) + 1e-6
Z = {"train": (Ztr - MU) / SD, "validation": (Xva @ T.T - MU) / SD, "test": (Xte @ T.T - MU) / SD}
del Ztr

# %% [markdown]
# ## 3. Tune loss, alpha, beta and M on validation (objective = mean of overall F1 and rare F1)

# %%
def prf(pred_sets, gt_sets, restrict=None):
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


def score(logits, z, alpha, beta):
    return logits + alpha * z - beta * LOGIT_PRIOR


def top_sets(S, M):
    idx = np.argpartition(-S, M, axis=1)[:, :M]
    return [[INV[i] for i in row] for row in idx]


def rare_recall_at(S, gt, k=10):
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    hits = tot = 0
    for row, g in zip(idx, gt):
        g = set(g) & RARE
        if g:
            hits += len(g & {INV[i] for i in row}); tot += len(g)
    return hits / max(tot, 1)


def report(S, gt, M):
    sets = top_sets(S, M)
    a, r = prf(sets, gt), prf(sets, gt, RARE)
    return {"precision": a[0], "recall": a[1], "F1": a[2], "rare_recall": r[1], "rare_F1": r[2],
            "rare_recall@10": rare_recall_at(S, gt)}


grid = []
for ln in LOSSES:
    for a in ALPHAS:
        for b in BETAS:
            S = score(H[ln]["validation"], Z["validation"], a, b)
            for M in MS:
                sets = top_sets(S, M)
                f_all, f_rare = prf(sets, GT["validation"])[2], prf(sets, GT["validation"], RARE)[2]
                grid.append({"loss": ln, "alpha": a, "beta": b, "M": M, "F1": f_all, "rare_F1": f_rare,
                             "objective": 0.5 * (f_all + f_rare)})
grid.sort(key=lambda g: -g["objective"])
BEST = grid[0]
print("top 8 settings on validation:")
for g in grid[:8]:
    print(f"  loss {g['loss']:4s} alpha {g['alpha']:<4} beta {g['beta']:<4} M {g['M']:<3} "
          f"F1 {g['F1']:.4f}  rare F1 {g['rare_F1']:.4f}  objective {g['objective']:.4f}")
LN, ALPHA, BETA, M = BEST["loss"], BEST["alpha"], BEST["beta"], BEST["M"]
print(f"-> chosen: loss {LN}, alpha {ALPHA}, beta {BETA}, M {M}")

# v1 for reference: BCE, no zero-shot, probability >= 0.4 (v1's tuned threshold)
def threshold_sets(logits, thr=0.4):
    p = 1 / (1 + np.exp(-logits)); out = []
    for row in p:
        idx = np.where(row >= thr)[0]
        out.append([INV[i] for i in (idx if len(idx) else [int(row.argmax())])])
    return out


v1_sets = threshold_sets(H["bce"]["test"])
a, r = prf(v1_sets, GT["test"]), prf(v1_sets, GT["test"], RARE)
DET = {"v1 (BCE, threshold 0.4)": {"precision": a[0], "recall": a[1], "F1": a[2], "rare_recall": r[1], "rare_F1": r[2],
                                    "rare_recall@10": rare_recall_at(H["bce"]["test"], GT["test"])},
       f"v2 ({LN}, alpha {ALPHA}, beta {BETA}, top-{M})": report(score(H[LN]["test"], Z["test"], ALPHA, BETA), GT["test"], M)}
print("\n===== 2a v2: concept prediction on TEST =====")
print(f"{'predictor':42s} {'P':>7s} {'R':>7s} {'F1':>7s} {'rareR':>7s} {'rareF1':>7s} {'rareR@10':>9s}")
for k, v in DET.items():
    print(f"{k:42s} {v['precision']:7.3f} {v['recall']:7.3f} {v['F1']:7.3f} {v['rare_recall']:7.3f} "
          f"{v['rare_F1']:7.3f} {v['rare_recall@10']:9.3f}")

# %% [markdown]
# ## 4. Out-of-fold predictions for the training set (chosen loss)

# %%
t0 = time.time()
Htr = np.zeros((N, len(VOCAB)), dtype=np.float32)
for f, hold in enumerate(np.array_split(np.random.permutation(N), FOLDS)):
    keep = np.setdiff1d(np.arange(N), hold)
    print(f"  fold {f+1}/{FOLDS}")
    Htr[hold] = logits_of(train_mlp(Xtr[keep], Ytr[keep], Xva, Yva, LN), Xtr[hold])
print(f"out-of-fold done in {(time.time()-t0)/60:.1f} min")
SC = {"train": score(Htr, Z["train"], ALPHA, BETA),
      "validation": score(H[LN]["validation"], Z["validation"], ALPHA, BETA),
      "test": score(H[LN]["test"], Z["test"], ALPHA, BETA)}
r_tr = report(SC["train"], GT["train"], M)
print(f"train (out-of-fold): F1 {r_tr['F1']:.3f}, rare F1 {r_tr['rare_F1']:.3f}  (should be close to test)")
del Htr

# %% [markdown]
# ## 5. 2b again: re-rank the top-20 visual candidates with the new predicted concepts

# %%
PRED = {s: top_sets(SC[s], M) for s in SC}


def topk_visual(Q, exclude_self):
    D = torch.from_numpy(Xtr).to(DEV); vals, idxs = [], []
    for s in range(0, len(Q), 2048):
        sim = torch.from_numpy(Q[s:s + 2048]).to(DEV) @ D.T
        if exclude_self:
            r = torch.arange(sim.shape[0], device=DEV); sim[r, r + s] = -float("inf")
        v, i = sim.topk(K_CAND, dim=1); vals.append(v.cpu().numpy()); idxs.append(i.cpu().numpy())
    return np.concatenate(vals), np.concatenate(idxs)


def concept_match(idxs, query_sets):
    """IDF-weighted F1 between each image's (predicted or true) concept set and each candidate's true set."""
    out = np.zeros(idxs.shape, dtype=np.float32)
    for q, qs in enumerate(query_sets):
        qs = set(qs); G = sum(IDF.get(c, 0) for c in qs)
        for r, j in enumerate(idxs[q]):
            cs = set(mtr[j]["cui"])
            tp = sum(IDF.get(c, 0) for c in cs & qs); p = sum(IDF.get(c, 0) for c in cs)
            out[q, r] = 0.0 if p + G == 0 else 2 * tp / (p + G)
    return out


def rerank(sims, cm, lam):
    lo, hi = sims.min(1, keepdims=True), sims.max(1, keepdims=True)
    return np.argsort(-((1 - lam) * (sims - lo) / (hi - lo + 1e-8) + lam * cm), axis=1)


def quality(order, idxs, split):
    chosen = np.take_along_axis(idxs, order[:, :K_KEEP], 1)
    top1 = [mtr[row[0]]["cui"] for row in chosen]
    pooled = [sorted({c for j in row for c in mtr[j]["cui"]}) for row in chosen]
    return {"top1_concept_F1": prf(top1, GT[split])[2], "top1_rare_F1": prf(top1, GT[split], RARE)[2],
            f"top{K_KEEP}_rare_recall": prf(pooled, GT[split], RARE)[1]}


RET = {}
for s, Q in [("validation", Xva), ("test", Xte), ("train", Xtr)]:
    t0 = time.time()
    sims, idxs = topk_visual(Q, s == "train")
    RET[s] = {"sims": sims, "idxs": idxs, "cm": concept_match(idxs, PRED[s])}
    print(f"[{s}] retrieval + concept match in {(time.time()-t0)/60:.1f} min")
RET["test"]["cm_oracle"] = concept_match(RET["test"]["idxs"], GT["test"])

curve = {l: quality(rerank(RET["validation"]["sims"], RET["validation"]["cm"], l), RET["validation"]["idxs"], "validation")
         for l in LAMBDAS}
LAM = max(curve, key=lambda l: curve[l]["top1_rare_F1"])
print("\n[validation] by lambda:")
for l, q in curve.items():
    print(f"  lambda {l:<4} top1 F1 {q['top1_concept_F1']:.4f}  top1 rare F1 {q['top1_rare_F1']:.4f}  "
          f"top{K_KEEP} rare recall {q[f'top{K_KEEP}_rare_recall']:.4f}")
print(f"-> chosen lambda {LAM}")

ROWS = {"visual only": quality(rerank(RET["test"]["sims"], RET["test"]["cm"], 0.0), RET["test"]["idxs"], "test"),
        f"visual + v2 predicted concepts (lambda {LAM})": quality(rerank(RET["test"]["sims"], RET["test"]["cm"], LAM), RET["test"]["idxs"], "test"),
        "visual + TRUE concepts (upper bound, lambda 0.5)": quality(rerank(RET["test"]["sims"], RET["test"]["cm_oracle"], 0.5), RET["test"]["idxs"], "test")}
print("\n===== 2b v2: retrieval quality on TEST =====")
cols = ["top1_concept_F1", "top1_rare_F1", f"top{K_KEEP}_rare_recall"]
print(f"{'retrieval':52s}" + "".join(f"{c:>20s}" for c in cols))
for k, v in ROWS.items():
    print(f"{k:52s}" + "".join(f"{v[c]:20.4f}" for c in cols))

# %% [markdown]
# ## 6. Save (same format as v1, so Exp 2c can use either)

# %%
for s in ["train", "validation", "test"]:
    r = RET[s]
    order = rerank(r["sims"], r["cm"], LAM)
    top_idx = np.argsort(-SC[s], axis=1)[:, :30]
    np.savez_compressed(f"{OUT}/retrieval_{s}.npz",
                        cand_idx=r["idxs"].astype(np.int32),
                        cand_visual_sim=r["sims"].astype(np.float16),
                        cand_concept_match=r["cm"].astype(np.float16),
                        reranked_order=order.astype(np.int8),
                        pred_cui_idx=top_idx.astype(np.int16),
                        pred_cui_score=np.take_along_axis(SC[s], top_idx, 1).astype(np.float16))
with open(f"{OUT}/exp2a_v2_summary.json", "w") as fh:
    json.dump({"chosen": {"loss": LN, "alpha": ALPHA, "beta": BETA, "M": M, "lambda": LAM},
               "validation_grid_top20": grid[:20], "concept_prediction_test": DET, "train_oof": r_tr,
               "lambda_curve_val": {str(k): v for k, v in curve.items()}, "retrieval_test": ROWS,
               "vocab": [INV[i] for i in range(len(VOCAB))]}, fh, indent=1)
print(f"\nSaved in {OUT}. DONE - paste the 2a v2 and 2b v2 tables (and the 'top 8 settings' list)")
