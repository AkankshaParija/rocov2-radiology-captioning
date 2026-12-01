"""Step 3: can BiomedCLIP's TEXT encoder help detect rare concepts?

The trained concept head finds common CUIs but only ~0.4% of rare ones. Here we
embed every concept NAME with BiomedCLIP's text encoder and score images against
them (zero-shot), then fuse with the trained head:
    logit_c = head_logit_c + alpha * z_c      (z_c = per-concept standardised zero-shot sim)
alpha is tuned on validation. We report rare-concept recall@10 and re-run the
predicted-concept retrieval with the fused probabilities.

Needs: knn_check/ (cached image embeddings), rocov2_concepts/cui_mapping.csv,
concept_head.pt from concept_predict_check.py. Runs on CPU.
"""
import sys, os, csv, json, importlib.util
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, fn))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
cp = _load("cp", "concept_predict_check.py")      # also configures the knn module
knn = cp.knn
TEMPLATE = "this is an image of {}"
ALPHAS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]


def concept_text_embeddings(cuis, names):
    import open_clip
    model, _ = open_clip.create_model_from_pretrained(knn.BIOMEDCLIP)
    tok = open_clip.get_tokenizer(knn.BIOMEDCLIP)
    model.eval()
    texts = [TEMPLATE.format(names.get(c, c)) for c in cuis]
    out = []
    with torch.no_grad():
        for s in range(0, len(texts), 256):
            out.append(model.encode_text(tok(texts[s:s + 256], context_length=256), normalize=True).numpy())
    return np.concatenate(out).astype(np.float32)


def rare_recall_at_k(L, meta, vocab, rare_idx, k=10):
    """Among rare CUIs only: fraction of an image's GT rare CUIs ranked in its top-k."""
    rare_list = np.array(sorted(rare_idx))
    Lr = L[:, rare_list]
    top = np.argsort(-Lr, axis=1)[:, :k]
    hits, tot = 0, 0
    for i, m in enumerate(meta):
        g = {vocab[c] for c in m["cui"] if c in vocab and vocab[c] in rare_idx}
        if not g:
            continue
        pred = set(rare_list[top[i]].tolist())
        hits += len(g & pred); tot += len(g)
    return hits / max(tot, 1)


def main():
    tr_emb, tr_meta = knn.load_split("train")
    idf, rare = knn.concept_stats(tr_meta)
    vocab = {c: i for i, c in enumerate(sorted(idf))}
    inv = {i: c for c, i in vocab.items()}
    rare_idx = {vocab[c] for c in rare}
    db_cuis = [m["cui"] for m in tr_meta]
    va_emb, va_meta = knn.load_split("validation")
    te_emb, te_meta = knn.load_split("test")

    head = torch.nn.Sequential(torch.nn.Linear(512, 1024), torch.nn.GELU(), torch.nn.Dropout(0.3),
                               torch.nn.Linear(1024, len(vocab)))
    head.load_state_dict(torch.load(os.path.join(knn.OUT_DIR, "concept_head.pt")))
    head.eval()

    with open(os.path.join(knn.CONCEPTS_DIR, "cui_mapping.csv")) as fh:
        names = {r["CUI"]: r["Canonical name"] for r in csv.DictReader(fh)}
    print(f"concept names found: {sum(c in names for c in vocab)}/{len(vocab)}")
    T = concept_text_embeddings([inv[i] for i in range(len(vocab))], names)

    def logits(X):
        with torch.no_grad():
            H = head(torch.from_numpy(X)).numpy()
        Z = X @ T.T
        return H, Z
    # standardise zero-shot sims per concept using train statistics
    Htr, Ztr = logits(tr_emb[:20000])
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6

    Hva, Zva = logits(va_emb); Zva = (Zva - mu) / sd
    print("\nrare recall@10 on validation:")
    print(f"  trained head only : {rare_recall_at_k(Hva, va_meta, vocab, rare_idx):.4f}")
    print(f"  zero-shot only    : {rare_recall_at_k(Zva, va_meta, vocab, rare_idx):.4f}")
    curve = {a: rare_recall_at_k(Hva + a * Zva, va_meta, vocab, rare_idx) for a in ALPHAS}
    print("  fused, by alpha   :", {a: round(v, 4) for a, v in curve.items()})
    alpha = max(curve, key=curve.get)
    print(f"  -> alpha {alpha}")

    results = {}
    best_lam = None
    for split, meta, emb in [("validation", va_meta, va_emb), ("test", te_meta, te_emb)]:
        H, Z = logits(emb); Z = (Z - mu) / sd
        L = H + alpha * Z
        P = 1 / (1 + np.exp(-L))
        rr = {"head": rare_recall_at_k(H, meta, vocab, rare_idx),
              "zeroshot": rare_recall_at_k(Z, meta, vocab, rare_idx),
              "fused": rare_recall_at_k(L, meta, vocab, rare_idx)}
        sims, idxs = knn.topk_visual(emb, tr_emb, knn.TOP_K)
        sq = cp.soft_queries(P, inv)
        sc = cp.pred_scores(sims, idxs, db_cuis, idf, sq, True)
        if split == "validation":
            c = {l: knn.evaluate(knn.pick(sims, sc, l), idxs, tr_meta, meta, rare,
                                 with_captions=False)["rare_F1"] for l in knn.LAMBDAS}
            best_lam = max(c, key=c.get)
            print("[val] fused_pred_idf rare_F1 by lambda:", {l: round(v, 4) for l, v in c.items()}, "-> best", best_lam)
        rows = {"visual_top1": knn.evaluate(np.zeros(len(idxs), dtype=int), idxs, tr_meta, meta, rare),
                "fused_pred_idf": knn.evaluate(knn.pick(sims, sc, best_lam), idxs, tr_meta, meta, rare) | {"lambda": best_lam}}
        results[split] = {"rare_recall_at_10": rr, "retrieval": rows, "alpha": alpha}
        print(f"\n===== {split} =====  rare recall@10: " + ", ".join(f"{k} {v:.4f}" for k, v in rr.items()))
        for m, r in rows.items():
            print(f"  {m:16s} " + "  ".join(f"{k} {r[k]:.4f}" for k in
                                           ["concept_F1", "rare_F1", "rare_recall", "ROUGE_L", "CIDEr"]))
    with open(os.path.join(knn.OUT_DIR, "results_zeroshot.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print("\nSaved results_zeroshot.json")


if __name__ == "__main__":
    main()
