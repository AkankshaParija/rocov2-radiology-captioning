"""Step 2 of the retrieval check: can PREDICTED concepts replace the ground-truth ones?

The k-NN check showed IDF-weighted re-ranking works with the query's true CUIs
(oracle_idf) but not without them. At test time we have no CUIs, so R-CPT needs
a concept-detection head. This script:
  1. trains that head (MLP on frozen BiomedCLIP embeddings, BCE, 1,948 CUIs),
  2. reports its concept-detection F1 (threshold tuned on validation),
  3. re-ranks retrieval with the predicted concept probabilities (pred_unif / pred_idf)
     and compares against visual_top1 and the oracles.

Runs on CPU in a few minutes, using the cached embeddings in knn_check/.
Usage: python concept_predict_check.py <knn_check dir> <rocov2_concepts dir>
"""
import sys, os, json, importlib.util
import numpy as np
import torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("knn", os.path.join(HERE, "knn_retrieval_check.py"))
knn = importlib.util.module_from_spec(spec); spec.loader.exec_module(knn)
knn.OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "knn_check")
knn.CONCEPTS_DIR = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "rocov2_concepts")
knn.USE_OFFICIAL_CONCEPTS = True
torch.manual_seed(0); np.random.seed(0)
PRED_TOP = 30   # keep the 30 most probable CUIs per query as the soft concept query


def multi_hot(meta, vocab):
    Y = np.zeros((len(meta), len(vocab)), dtype=np.float32)
    for i, m in enumerate(meta):
        for c in m["cui"]:
            if c in vocab:
                Y[i, vocab[c]] = 1
    return Y


def train_head(Xtr, Ytr, Xva, Yva, epochs=40):
    model = nn.Sequential(nn.Linear(Xtr.shape[1], 1024), nn.GELU(), nn.Dropout(0.3),
                          nn.Linear(1024, Ytr.shape[1]))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Xtr_t, Ytr_t = torch.from_numpy(Xtr), torch.from_numpy(Ytr)
    Xva_t, Yva_t = torch.from_numpy(Xva), torch.from_numpy(Yva)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for s in range(0, len(perm), 256):
            b = perm[s:s + 256]
            opt.zero_grad(); lossf(model(Xtr_t[b]), Ytr_t[b]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(Xva_t), Yva_t).item()
        print(f"  epoch {ep+1:2d}  val BCE {vl:.5f}")
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    model.load_state_dict(best_state)
    return model


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X))).numpy()


def sets_from_probs(P, inv, thr):
    out = []
    for p in P:
        idx = np.where(p >= thr)[0]
        if len(idx) == 0:
            idx = [int(p.argmax())]          # always predict at least one CUI
        out.append([inv[i] for i in idx])
    return out


def soft_queries(P, inv, top=PRED_TOP):
    q = []
    for p in P:
        idx = np.argsort(-p)[:top]
        q.append({inv[i]: float(p[i]) for i in idx})
    return q


def pred_scores(sims, idxs, db_cuis, idf, soft_q, use_idf):
    out = np.zeros_like(sims)
    for qi in range(len(idxs)):
        gt = soft_q[qi]
        cand = [set(db_cuis[j]) for j in idxs[qi]]
        w = idf if use_idf else {c: 1.0 for cs in cand for c in cs} | {c: 1.0 for c in gt}
        for r, cs in enumerate(cand):
            out[qi, r] = knn.weighted_f1(cs, gt, w)
    return out


def main():
    tr_emb, tr_meta = knn.load_split("train")
    idf, rare = knn.concept_stats(tr_meta)
    vocab = {c: i for i, c in enumerate(sorted(idf))}
    inv = {i: c for c, i in vocab.items()}
    db_cuis = [m["cui"] for m in tr_meta]

    va_emb, va_meta = knn.load_split("validation")
    te_emb, te_meta = knn.load_split("test")
    print("\nTraining concept-detection head ...")
    head = train_head(tr_emb, multi_hot(tr_meta, vocab), va_emb, multi_hot(va_meta, vocab))
    P = {"validation": predict(head, va_emb), "test": predict(head, te_emb)}

    # concept-detection quality, threshold tuned on validation
    gt_va = [m["cui"] for m in va_meta]
    thr_scores = {t: knn.concept_prf(sets_from_probs(P["validation"], inv, t), gt_va)[2]
                  for t in [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]}
    thr = max(thr_scores, key=thr_scores.get)
    print("val concept F1 by threshold:", {k: round(v, 4) for k, v in thr_scores.items()}, "-> best", thr)

    results = {}
    best_lam = {}
    for split, meta, emb in [("validation", va_meta, va_emb), ("test", te_meta, te_emb)]:
        gt = [m["cui"] for m in meta]
        pred_sets = sets_from_probs(P[split], inv, thr)
        det_all = knn.concept_prf(pred_sets, gt)
        det_rare = knn.concept_prf(pred_sets, gt, restrict=rare)
        print(f"\n[{split}] concept head: F1 {det_all[2]:.4f} (P {det_all[0]:.3f}, R {det_all[1]:.3f}); "
              f"rare F1 {det_rare[2]:.4f}, rare recall {det_rare[1]:.4f}")

        sims, idxs = knn.topk_visual(emb, tr_emb, knn.TOP_K)
        sq = soft_queries(P[split], inv)
        cs = {"pred_unif": pred_scores(sims, idxs, db_cuis, idf, sq, False),
              "pred_idf": pred_scores(sims, idxs, db_cuis, idf, sq, True),
              "oracle_idf": knn.rerank_scores(sims, idxs, db_cuis, idf, "oracle_idf", gt)}
        if split == "validation":
            for m, sc in cs.items():
                curve = {l: knn.evaluate(knn.pick(sims, sc, l), idxs, tr_meta, meta, rare,
                                         with_captions=False)["rare_F1"] for l in knn.LAMBDAS}
                best_lam[m] = max(curve, key=curve.get)
                print(f"[val] {m:10s} rare_F1 by lambda: "
                      + ", ".join(f"{l}:{v:.3f}" for l, v in curve.items()) + f" -> best {best_lam[m]}")
        rows = {"visual_top1": knn.evaluate(np.zeros(len(idxs), dtype=int), idxs, tr_meta, meta, rare)}
        for m, sc in cs.items():
            rows[m] = knn.evaluate(knn.pick(sims, sc, best_lam[m]), idxs, tr_meta, meta, rare) | {"lambda": best_lam[m]}
        rows["concept_head_direct"] = {"concept_F1": det_all[2], "rare_F1": det_rare[2], "rare_recall": det_rare[1]}
        results[split] = rows

        print(f"\n===== {split} =====")
        cols = ["concept_F1", "rare_F1", "rare_recall", "BLEU4", "ROUGE_L", "CIDEr", "lambda"]
        print(f"{'method':20s}" + "".join(f"{c:>12s}" for c in cols))
        for m, r in rows.items():
            print(f"{m:20s}" + "".join(f"{r.get(c, float('nan')):12.4f}" for c in cols))

    with open(os.path.join(knn.OUT_DIR, "results_predicted_concepts.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    torch.save(head.state_dict(), os.path.join(knn.OUT_DIR, "concept_head.pt"))
    print("\nSaved results_predicted_concepts.json and concept_head.pt")


if __name__ == "__main__":
    main()
