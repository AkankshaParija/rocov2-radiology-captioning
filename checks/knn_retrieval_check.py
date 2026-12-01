# %% [markdown]
# # k-NN retrieval check: does IDF concept weighting help retrieval?
#
# A training-free test of R-CPT's main novelty claim, run before training anything.
#
# Each validation/test image retrieves training images with frozen BiomedCLIP,
# and we copy the chosen neighbour's caption (and its ground-truth CUIs) as the
# prediction. We then compare how the neighbour is picked:
#
# | method          | how the neighbour is picked                                  | needs query CUIs? |
# |-----------------|--------------------------------------------------------------|-------------------|
# | visual_top1     | highest BiomedCLIP cosine similarity                         | no                |
# | consensus_unif  | visual + lambda * agreement with the top-K neighbours' CUIs  | no                |
# | consensus_idf   | same, but rare CUIs weighted by IDF  <- the novelty          | no                |
# | oracle_unif     | visual + lambda * overlap with the query's GT CUIs           | yes (upper bound) |
# | oracle_idf      | same, IDF-weighted                                           | yes (upper bound) |
#
# "Consensus" picks the candidate whose concepts best match what the visually
# similar neighbourhood agrees on (an expected-F1 score), in the spirit of
# Devlin et al. 2015, "Exploring Nearest Neighbor Approaches for Image Captioning".
# The oracle rows show how much room concept-aware retrieval has at all; they
# correspond to the "GT vs predicted concepts" ablation.
#
# **What to look at:** rare-concept F1 (`rare_F1`) of consensus_idf vs
# consensus_unif vs visual_top1. If IDF doesn't beat uniform there, the
# IDF-weighting claim needs rethinking before R-CPT is built.
#
# lambda is tuned on **validation only**; test is evaluated once with the chosen lambda.
#
# Runtime on a Kaggle/Colab T4: about 30-50 min total, mostly streaming the
# ~18.6 GB of images and running BiomedCLIP once. Embeddings are cached, so
# re-running the analysis takes seconds.

# %%
# Install dependencies, only on Kaggle/Colab (never touches a local Python install).
import os, subprocess, sys
if os.path.isdir("/kaggle/working") or os.path.isdir("/content"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "open_clip_torch", "datasets>=2.18", "pycocoevalcap", "bert-score"], check=False)

# %%
import os, json, math, time, random
from collections import Counter
import numpy as np

# ---------------- config ----------------
HF_DATASET = "eltorio/ROCOv2-radiology"
BIOMEDCLIP = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
SPLITS = ["train", "validation", "test"]

if os.path.isdir("/kaggle/working"):
    OUT_DIR = "/kaggle/working/knn_check"
elif os.path.isdir("/content"):
    OUT_DIR = "/content/knn_check"      # tip: point this at Google Drive to survive disconnects
else:
    OUT_DIR = "./knn_check"
os.makedirs(OUT_DIR, exist_ok=True)

BATCH_SIZE = 128
NUM_WORKERS = 2          # streaming shards are split across workers
MAX_PER_SPLIT = None     # e.g. 2000 for a quick smoke test; None = full split
TOP_K = 50               # visual candidates per query for re-ranking / consensus
RARE_MAX_DF = 50         # a CUI is "rare" if it appears in <= this many training images
LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
RUN_BERTSCORE = False    # slow; turn on for the final test numbers
# The HF copy of ROCOv2 ships only the "manual" concepts (~20 modality/view tags).
# True = replace them with the official full concept files (~1,950 CUIs) from Zenodo,
# joined on image_id. Embeddings don't change, so cached ones are reused.
USE_OFFICIAL_CONCEPTS = True
ZENODO = "https://zenodo.org/records/10821435/files/{}?download=1"
CONCEPTS_DIR = os.path.join(os.path.dirname(OUT_DIR.rstrip("/")) or ".", "rocov2_concepts")
SEED = 0
random.seed(SEED); np.random.seed(SEED)


# %% [markdown]
# ## 1. Embed every split with frozen BiomedCLIP (cached)

# %%
def embed_split(split):
    """Stream one split, embed images with BiomedCLIP, save embeddings plus metadata."""
    emb_path = f"{OUT_DIR}/{split}_emb.npy"
    meta_path = f"{OUT_DIR}/{split}_meta.json"
    if os.path.exists(emb_path) and os.path.exists(meta_path):
        print(f"[{split}] cached, skipping")
        return

    import torch, open_clip
    from datasets import load_dataset
    from torch.utils.data import DataLoader

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no GPU found, embedding will be slow (hours).")
    model, preprocess = open_clip.create_model_from_pretrained(BIOMEDCLIP)
    model = model.to(device).eval()

    ds = load_dataset(HF_DATASET, split=split, streaming=True)
    if MAX_PER_SPLIT:
        ds = ds.take(MAX_PER_SPLIT)

    def collate(rows):
        imgs = torch.stack([preprocess(r["image"].convert("RGB")) for r in rows])
        meta = [{"id": r["image_id"], "caption": r["caption"], "cui": list(r["cui"] or [])} for r in rows]
        return imgs, meta

    workers = 0 if MAX_PER_SPLIT else NUM_WORKERS   # take() + workers can drop/duplicate rows
    loader = DataLoader(ds, batch_size=BATCH_SIZE, num_workers=workers, collate_fn=collate)
    embs, metas, t0 = [], [], time.time()
    with torch.no_grad(), torch.autocast(device_type=device, enabled=(device == "cuda")):
        for i, (imgs, meta) in enumerate(loader):
            f = model.encode_image(imgs.to(device), normalize=True)
            embs.append(f.float().cpu().numpy().astype(np.float16))
            metas.extend(meta)
            if i % 20 == 0:
                print(f"[{split}] {len(metas)} images, {len(metas)/(time.time()-t0):.0f} img/s")

    np.save(emb_path, np.concatenate(embs))
    with open(meta_path, "w") as fh:
        json.dump(metas, fh)
    print(f"[{split}] done: {len(metas)} images in {(time.time()-t0)/60:.1f} min")


def official_concepts(split):
    """{image_id: [CUIs]} from the official ROCOv2 release (downloaded once, ~4.5 MB)."""
    import csv, urllib.request
    fn = {"train": "train_concepts.csv", "validation": "valid_concepts.csv",
          "test": "test_concepts.csv"}[split]
    path = os.path.join(CONCEPTS_DIR, fn)
    if not os.path.exists(path):
        os.makedirs(CONCEPTS_DIR, exist_ok=True)
        urllib.request.urlretrieve(ZENODO.format(fn), path)
    with open(path) as fh:
        return {r["ID"]: [c for c in r["CUIs"].split(";") if c] for r in csv.DictReader(fh)}


def load_split(split):
    emb = np.load(f"{OUT_DIR}/{split}_emb.npy").astype(np.float32)
    with open(f"{OUT_DIR}/{split}_meta.json") as fh:
        meta = json.load(fh)
    if USE_OFFICIAL_CONCEPTS:
        off = official_concepts(split)
        missing = sum(m["id"] not in off for m in meta)
        for m in meta:
            m["cui"] = off.get(m["id"], m["cui"])
        print(f"[{split}] official concepts loaded; {missing} images not in the official file kept HF tags")
    return emb, meta


# %% [markdown]
# ## 2. Concept statistics (is there any concept signal beyond modality?)

# %%
def concept_stats(train_meta):
    """IDF per CUI from train, plus a printout of how informative CUIs really are."""
    N = len(train_meta)
    df = Counter(c for m in train_meta for c in set(m["cui"]))
    idf = {c: math.log(N / d) for c, d in df.items()}
    rare = {c for c, d in df.items() if d <= RARE_MAX_DF}

    n_cui = [len(set(m["cui"])) for m in train_meta]
    top10 = [c for c, _ in df.most_common(10)]
    beyond_top10 = sum(any(c not in top10 for c in m["cui"]) for m in train_meta)
    with_rare = sum(any(c in rare for c in m["cui"]) for m in train_meta)
    print(f"train images: {N}, distinct CUIs: {len(df)}")
    print(f"CUIs per image: mean {np.mean(n_cui):.2f}, median {np.median(n_cui):.0f}, "
          f"images with only 1 CUI: {np.mean(np.array(n_cui) == 1):.1%}")
    print(f"top-10 CUIs (likely modality tags): {[(c, df[c]) for c in top10]}")
    print(f"images with >=1 CUI outside the top 10: {beyond_top10/N:.1%}")
    print(f"rare CUIs (df <= {RARE_MAX_DF}): {len(rare)}; images with >=1 rare CUI: {with_rare/N:.1%}")
    return idf, rare


# %% [markdown]
# ## 3. Retrieval and re-ranking

# %%
def topk_visual(q_emb, db_emb, k, chunk=2048):
    """Cosine top-k (embeddings are L2-normalised). Uses torch on GPU if available."""
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        db = torch.from_numpy(db_emb).to(dev)
        sims, idxs = [], []
        for s in range(0, len(q_emb), chunk):
            q = torch.from_numpy(q_emb[s:s + chunk]).to(dev)
            v, i = (q @ db.T).topk(k, dim=1)
            sims.append(v.cpu().numpy()); idxs.append(i.cpu().numpy())
        return np.concatenate(sims), np.concatenate(idxs)
    except ImportError:
        S = q_emb @ db_emb.T
        idx = np.argsort(-S, axis=1)[:, :k]
        return np.take_along_axis(S, idx, 1), idx


def weighted_f1(pred, gt_weight, w):
    """Expected weighted F1 of a predicted CUI set against soft ground truth.
    pred: set of CUIs; gt_weight: {cui: weight in [0,1]}; w: {cui: importance}."""
    tp = sum(w.get(c, 0.0) * gt_weight.get(c, 0.0) for c in pred)
    p = sum(w.get(c, 0.0) for c in pred)
    g = sum(w.get(c, 0.0) * v for c, v in gt_weight.items())
    return 0.0 if p + g == 0 else 2 * tp / (p + g)


def rerank_scores(sims, idxs, db_cuis, idf, mode, query_cuis=None):
    """Concept score for each of the top-K candidates of each query, in [0, 1].
    mode: 'consensus_unif' | 'consensus_idf' | 'oracle_unif' | 'oracle_idf'."""
    use_idf = mode.endswith("idf")
    out = np.zeros_like(sims)
    for qi in range(len(idxs)):
        cand = [set(db_cuis[j]) for j in idxs[qi]]
        weights = idf if use_idf else None
        if mode.startswith("oracle"):
            gt = {c: 1.0 for c in query_cuis[qi]}
        else:
            # soft GT: similarity-weighted share of the K neighbours that carry each CUI
            s = np.maximum(sims[qi], 0)
            s = s / (s.sum() + 1e-8)
            gt = Counter()
            for sj, cs in zip(s, cand):
                for c in cs:
                    gt[c] += sj
        w = weights if weights is not None else {c: 1.0 for cs in cand for c in cs} | {c: 1.0 for c in gt}
        if mode.startswith("consensus"):
            # leave the candidate out of its own consensus, so it can't vote for itself:
            # gt_r[c] = (gt[c] - s_r*[c in C_r]) / (1 - s_r); computed in closed form below
            G = sum(w.get(c, 0.0) * v for c, v in gt.items())
            for r, cs in enumerate(cand):
                s_r = s[r]
                z = 1.0 / (1.0 - s_r + 1e-8)
                p = sum(w.get(c, 0.0) for c in cs)
                tp = sum(w.get(c, 0.0) * (gt[c] - s_r) for c in cs) * z
                g = (G - s_r * p) * z
                out[qi, r] = 0.0 if p + g <= 0 else 2 * tp / (p + g)
        else:
            for r, cs in enumerate(cand):
                out[qi, r] = weighted_f1(cs, gt, w)
    return out


def pick(sims, concept_scores, lam):
    """Final score = (1-lam) * min-max-normalised visual sim + lam * concept score."""
    lo, hi = sims.min(1, keepdims=True), sims.max(1, keepdims=True)
    vis = (sims - lo) / (hi - lo + 1e-8)
    return np.argmax((1 - lam) * vis + lam * concept_scores, axis=1)


# %% [markdown]
# ## 4. Metrics

# %%
def concept_prf(pred_sets, gt_sets, restrict=None):
    """Sample-averaged P/R/F1. With `restrict`, only CUIs in that set count, and only
    queries whose GT has at least one such CUI are scored."""
    P, R, F = [], [], []
    for p, g in zip(pred_sets, gt_sets):
        p, g = set(p), set(g)
        if restrict is not None:
            p, g = p & restrict, g & restrict
            if not g:
                continue
        if not g and not p:
            continue
        tp = len(p & g)
        pr = tp / len(p) if p else 0.0
        rc = tp / len(g) if g else 0.0
        P.append(pr); R.append(rc); F.append(0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
    n = len(F)
    return (np.mean(P) if n else 0.0, np.mean(R) if n else 0.0, np.mean(F) if n else 0.0, n)


def _norm(t):
    return " ".join("".join(ch.lower() if ch.isalnum() else " " for ch in t).split())


def caption_metrics(preds, refs, bertscore=False):
    """BLEU-4, ROUGE-L, CIDEr via pycocoevalcap (no Java needed for these three)."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.cider.cider import Cider
    gts = {i: [_norm(r) or "empty"] for i, r in enumerate(refs)}
    res = {i: [_norm(p) or "empty"] for i, p in enumerate(preds)}
    out = {"BLEU4": Bleu(4).compute_score(gts, res, verbose=0)[0][3],
           "ROUGE_L": Rouge().compute_score(gts, res)[0],
           "CIDEr": Cider().compute_score(gts, res)[0]}
    if bertscore:
        from bert_score import score
        out["BERTScore_F1"] = float(score(preds, refs, lang="en", verbose=False)[2].mean())
    return out


def evaluate(choice, idxs, db_meta, q_meta, rare, with_captions=True, bertscore=False):
    chosen = idxs[np.arange(len(idxs)), choice]
    pred_cuis = [db_meta[j]["cui"] for j in chosen]
    gt_cuis = [m["cui"] for m in q_meta]
    _, _, f_all, _ = concept_prf(pred_cuis, gt_cuis)
    _, r_rare, f_rare, n_rare = concept_prf(pred_cuis, gt_cuis, restrict=rare)
    row = {"concept_F1": f_all, "rare_F1": f_rare, "rare_recall": r_rare, "n_rare_queries": n_rare}
    if with_captions:
        row |= caption_metrics([db_meta[j]["caption"] for j in chosen],
                               [m["caption"] for m in q_meta], bertscore)
    return row


# %% [markdown]
# ## 5. Run: embed, tune lambda on validation, evaluate on test once

# %%
METHODS = ["consensus_unif", "consensus_idf", "oracle_unif", "oracle_idf"]


def run():
    for split in SPLITS:
        embed_split(split)
    tr_emb, tr_meta = load_split("train")
    idf, rare = concept_stats(tr_meta)
    db_cuis = [m["cui"] for m in tr_meta]

    # leakage check: test/val ids must not be in train, and count near-duplicate images
    tr_ids = {m["id"] for m in tr_meta}
    results = {}
    best_lam = {}
    for split in ["validation", "test"]:
        q_emb, q_meta = load_split(split)
        assert not ({m["id"] for m in q_meta} & tr_ids), f"{split} ids overlap train!"
        sims, idxs = topk_visual(q_emb, tr_emb, TOP_K)
        print(f"[{split}] near-duplicates of train (cos > 0.99): {(sims[:, 0] > 0.99).mean():.2%}")
        q_cuis = [m["cui"] for m in q_meta]
        cscores = {m: rerank_scores(sims, idxs, db_cuis, idf, m, q_cuis) for m in METHODS}

        if split == "validation":
            # tune lambda on rare_F1 (concept metrics only: fast)
            for m in METHODS:
                curve = {lam: evaluate(pick(sims, cscores[m], lam), idxs, tr_meta, q_meta, rare,
                                       with_captions=False)["rare_F1"] for lam in LAMBDAS}
                best_lam[m] = max(curve, key=curve.get)
                print(f"[val] {m:15s} rare_F1 by lambda: "
                      + ", ".join(f"{l}:{v:.3f}" for l, v in curve.items()) + f"  -> best {best_lam[m]}")

        bs = RUN_BERTSCORE and split == "test"
        rows = {"visual_top1": evaluate(np.zeros(len(idxs), dtype=int), idxs, tr_meta, q_meta, rare,
                                        bertscore=bs)}
        for m in METHODS:
            rows[m] = evaluate(pick(sims, cscores[m], best_lam[m]), idxs, tr_meta, q_meta, rare,
                               bertscore=bs) | {"lambda": best_lam[m]}
        results[split] = rows

    # report
    for split, rows in results.items():
        print(f"\n===== {split} =====")
        print(f"(rare_F1 / rare_recall computed over {rows['visual_top1']['n_rare_queries']} queries "
              f"that have >=1 rare CUI)")
        cols = [c for c in next(iter(rows.values())) if c != "n_rare_queries"]
        print(f"{'method':16s}" + "".join(f"{c:>13s}" for c in cols))
        for m, r in rows.items():
            print(f"{m:16s}" + "".join(f"{r.get(c, float('nan')):13.4f}" for c in cols))
    with open(f"{OUT_DIR}/results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved {OUT_DIR}/results.json")
    return results


# %%
if __name__ == "__main__" or "ipykernel" in sys.modules:
    results = run()
