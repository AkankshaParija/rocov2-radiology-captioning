"""Score a predictions CSV (image_id, ground_truth, generated) the way ImageCLEFmedical
Caption 2023 did, which is the setup the ROCOv2 paper's baseline numbers come from:

  * preprocessing of every caption: lower-case, remove links, replace numbers with the
    token "number", remove punctuation
  * BERTScore (primary): microsoft/deberta-xlarge-mnli, F1 per caption, averaged
  * ROUGE (secondary): ROUGE-1 F-measure, averaged  (ROUGE-L also reported)
  * BLEU-1 and BLEU-4, METEOR, CIDEr (pycocoevalcap / nltk)

The official evaluation script was only shared with participants, so these settings follow
the published task description; small differences to the official numbers are possible.
Works for any model's predictions, so ClipCap and the replicated baseline are scored
identically.

Usage: python evaluate.py preds.csv [more.csv ...] [--bertscore_model ...] [--no_bertscore]
"""
import argparse, csv, json, re, string, sys
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("csvs", nargs="+")
p.add_argument("--bertscore_model", default="microsoft/deberta-xlarge-mnli")
p.add_argument("--no_bertscore", action="store_true")
p.add_argument("--batch_size", type=int, default=32)
args = p.parse_args()

_link = re.compile(r"(https?://\S+|www\.\S+)")
_num = re.compile(r"\d+(?:[.,]\d+)*")
_punct = str.maketrans({c: " " for c in string.punctuation})


def clean(t):
    t = _link.sub(" ", t.lower())
    t = _num.sub(" number ", t)
    t = t.translate(_punct)
    return " ".join(t.split())


def score(preds, refs):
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
    try:
        import nltk
        from nltk.translate.meteor_score import meteor_score
        for pkg in ["wordnet", "omw-1.4"]:
            nltk.download(pkg, quiet=True)
        out["METEOR"] = float(np.mean([meteor_score([ref.split()], pr.split()) for pr, ref in zip(P, R)]))
    except Exception as e:
        print("METEOR skipped:", e)
    if not args.no_bertscore:
        import torch
        from bert_score import score as bs
        _bsm = sys.modules["bert_score.score"]
        _orig = _bsm.get_tokenizer
        def _tok512(*a, **k):
            t = _orig(*a, **k); t.model_max_length = 512; return t   # new transformers reports a huge limit
        _bsm.get_tokenizer = _tok512
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        F = bs([x or "empty" for x in P], [x or "empty" for x in R], model_type=args.bertscore_model,
               batch_size=args.batch_size, device=dev, verbose=False)[2]
        out["BERTScore_F1"] = float(F.mean())
        out["BERTScore_model"] = args.bertscore_model
    out["n"] = len(P)
    out["avg_words_generated"] = float(np.mean([len(x.split()) for x in preds]))
    out["avg_words_reference"] = float(np.mean([len(x.split()) for x in refs]))
    return out


PAPER = {"BERTScore_F1": 0.6264, "ROUGE1_F": 0.2352, "BLEU1": 0.1772, "METEOR": 0.0821, "CIDEr": 0.2026}
results = {}
for path in args.csvs:
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    results[path] = score([r["generated"] for r in rows], [r["ground_truth"] for r in rows])
    print(f"\n== {path} ==")
    for k, v in results[path].items():
        ref = f"   (paper baseline: {PAPER[k]})" if k in PAPER else ""
        print(f"  {k:20s} {v:.4f}{ref}" if isinstance(v, float) else f"  {k:20s} {v}")
out = args.csvs[0].rsplit(".", 1)[0] + "_scores.json"
with open(out, "w") as fh:
    json.dump(results, fh, indent=2)
print("\nsaved", out)
