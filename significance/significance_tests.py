# %% [markdown]
# # Are the differences between our models real? (paired significance tests)
#
# Every model is scored on the **same 9,927 test images**, so we can compare them image by image.
# For each pair (e.g. Exp 1b cap_prompt vs the control) and each metric we report:
#
# * the difference and its **95% confidence interval** (paired bootstrap, 10,000 resamples of the test set);
# * a **p-value** from a paired randomization test (10,000 random swaps of the two systems' outputs per image).
#   p < 0.05 = the difference is very unlikely to be luck.
#
# Metrics: BERTScore F1 (deberta-xlarge-mnli), ROUGE-1 F, CIDEr (mean of per-caption scores = the corpus
# value), BLEU-1 (exact corpus BLEU-1 rebuilt from per-caption counts). Same ImageCLEF-style cleaning as
# every other row. The script first checks that it reproduces each model's reported scores.
#
# Inputs: any attached dataset that contains `<model>/test_predictions.csv` files (our exp2c-inputs dataset
# has control, img_avg and cap_prompt; add the exp2c outputs later and re-run). GPU T4, Internet ON.
# Runtime: about 5 minutes per model.

# %%
import os, subprocess, sys
if os.path.isdir("/kaggle/working") or os.path.isdir("/content"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycocoevalcap", "bert-score", "rouge-score"],
                   check=False)

# %%
import glob, csv, json, re, string, math
from collections import Counter
import numpy as np
import torch

B = 10000
SEED = 0
BERTSCORE_MODEL = "microsoft/deberta-xlarge-mnli"
EXTRA_SEARCH = [p for p in os.environ.get("EXP_DATA", "").split(":") if p]
WORK = os.environ.get("EXP_WORK") or ("/kaggle/working" if os.path.isdir("/kaggle/working")
                                      else ("/content" if os.path.isdir("/content") else "."))
OUT = f"{WORK}/" + os.environ.get("SIG_NAME", "significance")
ONLY = [m for m in os.environ.get("ONLY", "").split(",") if m]          # optional: score only these models
os.makedirs(OUT, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ORDER = ["control", "img_avg", "cap_prompt", "exp2", "exp2_top3", "exp3", "exp3_true", "2c_nocon", "2c_full",
         "unfreeze1", "unfreeze2", "unfreeze4", "exp2_ft1", "exp2_ft2", "exp2_ft4", "exp2_cap", "exp2_capb1"]
PAIRS = [("img_avg", "control"), ("cap_prompt", "control"),
         # professor's Exp 2 / Exp 3 (built on B1)
         ("exp2", "control"), ("exp2", "img_avg"), ("exp3", "exp2"), ("exp3", "control"),
         ("exp3_true", "exp2"), ("exp3_true", "exp3"), ("exp2", "cap_prompt"),
         ("exp2_top3", "img_avg"), ("exp2_top3", "control"), ("exp2", "exp2_top3"),
         # our extension (built on cap_prompt)
         ("2c_nocon", "cap_prompt"), ("2c_full", "cap_prompt"), ("2c_full", "2c_nocon"),
         # Exp 4: last GPT-2 blocks trained on top of 1b
         ("unfreeze1", "cap_prompt"), ("unfreeze2", "cap_prompt"), ("unfreeze4", "cap_prompt"),
         ("unfreeze2", "unfreeze1"), ("unfreeze4", "unfreeze2"),
         ("exp2_ft1", "exp2"), ("exp2_ft2", "exp2"), ("exp2_ft4", "exp2"),
         ("exp2_ft2", "exp2_ft1"), ("exp2_ft4", "exp2_ft2"),
         # Exp 5: 1b + Exp 2 combined
         ("exp2_cap", "cap_prompt"), ("exp2_cap", "exp2"),
         ("exp2_capb1", "cap_prompt"), ("exp2_capb1", "exp2")]

# %%
files = {}
for root in ["/kaggle/input", "/content"] + EXTRA_SEARCH:
    if not os.path.isdir(root):
        continue
    for f in sorted(glob.glob(f"{root}/**/test_predictions.csv", recursive=True)):
        name = os.path.basename(os.path.dirname(f))
        parent = os.path.basename(os.path.dirname(os.path.dirname(f)))
        if parent.startswith("prof_exp23_"):
            name += parent[len("prof_exp23"):]                # prof_exp23_true/exp3 -> exp3_true, _top3/exp2 -> exp2_top3
        if "smoke" not in f and name not in files:
            files[name] = f
print("found:", json.dumps(files, indent=1))
MODELS = [m for m in ORDER if m in files] + [m for m in files if m not in ORDER]
if ONLY:
    MODELS = [m for m in MODELS if m in ONLY]
    print("scoring only:", MODELS, "| missing:", [m for m in ONLY if m not in files])

DATA = {}
for m in MODELS:
    with open(files[m]) as fh:
        DATA[m] = {r["image_id"]: (r["ground_truth"], r["generated"]) for r in csv.DictReader(fh)}
IDS = sorted(set.intersection(*(set(d) for d in DATA.values())))
print(f"{len(IDS)} test images shared by all {len(MODELS)} models")
REFS = [DATA[MODELS[0]][i][0] for i in IDS]

_link = re.compile(r"(https?://\S+|www\.\S+)")
_num = re.compile(r"\d+(?:[.,]\d+)*")
_punct = str.maketrans({c: " " for c in string.punctuation})


def clean(t):
    t = _num.sub(" number ", _link.sub(" ", t.lower()))
    return " ".join(t.translate(_punct).split())


R = [clean(x) or "empty" for x in REFS]

from rouge_score import rouge_scorer
from pycocoevalcap.cider.cider import Cider
from bert_score import score as bscore
_bsm = sys.modules["bert_score.score"]; _orig = _bsm.get_tokenizer
def _tok512(*a, **k):
    t = _orig(*a, **k); t.model_max_length = 512; return t
_bsm.get_tokenizer = _tok512
_rs = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=False)


def per_caption(preds):
    P = [clean(x) or "empty" for x in preds]
    rouge = np.array([_rs.score(r, p)["rouge1"].fmeasure for p, r in zip(P, R)])
    _, cider = Cider().compute_score({i: [r] for i, r in enumerate(R)}, {i: [p] for i, p in enumerate(P)})
    bert = bscore(P, R, model_type=BERTSCORE_MODEL, batch_size=32, device=DEVICE, verbose=False)[2].numpy()
    # BLEU-1 counts: clipped unigram matches, prediction length, reference length
    bleu = np.zeros((len(P), 3))
    for i, (p, r) in enumerate(zip(P, R)):
        pc, rc = Counter(p.split()), Counter(r.split())
        bleu[i] = [sum(min(v, rc[w]) for w, v in pc.items()), len(p.split()), len(r.split())]
    return {"BERTScore": bert[:, None].astype(np.float64), "ROUGE-1": rouge[:, None], "CIDEr": np.asarray(cider)[:, None],
            "BLEU-1": bleu}


def corpus(metric, s, n):
    """Corpus value from summed per-caption statistics."""
    if metric != "BLEU-1":
        return s[..., 0] / n
    m, pl, rl = s[..., 0], s[..., 1], s[..., 2]
    bp = np.where(pl > rl, 1.0, np.exp(1 - rl / np.maximum(pl, 1e-9)))
    return bp * m / np.maximum(pl, 1e-9)


SC = {}
for m in MODELS:
    print(f"scoring {m} ...")
    SC[m] = per_caption([DATA[m][i][1] for i in IDS])
    rep = {k: float(corpus(k, v.sum(0), len(IDS))) for k, v in SC[m].items()}
    print("   ", {k: round(v, 4) for k, v in rep.items()})
    tm = os.path.join(os.path.dirname(files[m]), "test_metrics.json")
    if os.path.exists(tm):
        with open(tm) as fh:
            t = json.load(fh)
        print("    reported:", {"BERTScore": round(t.get("BERTScore_F1", float("nan")), 4), "ROUGE-1": round(t["ROUGE1_F"], 4),
                                 "CIDEr": round(t["CIDEr"], 4), "BLEU-1": round(t["BLEU1"], 4)})

# %%
rng = np.random.default_rng(SEED)
n = len(IDS)
RESULTS = []
for a, b in PAIRS:
    if a not in SC or b not in SC:
        continue
    for metric in ["BERTScore", "ROUGE-1", "CIDEr", "BLEU-1"]:
        A, Bm = SC[a][metric], SC[b][metric]
        diff = float(corpus(metric, A.sum(0), n) - corpus(metric, Bm.sum(0), n))
        boots, perm_hits, done = [], 0, 0
        while done < B:
            c = min(500, B - done)
            idx = rng.integers(0, n, (c, n))
            boots.append(corpus(metric, A[idx].sum(1), n) - corpus(metric, Bm[idx].sum(1), n))
            swap = rng.random((c, n)) < 0.5                      # randomization: swap outputs per image
            D = Bm - A
            sa = A.sum(0) + swap.astype(np.float64) @ D
            sb = Bm.sum(0) - swap.astype(np.float64) @ D
            perm_hits += int((np.abs(corpus(metric, sa, n) - corpus(metric, sb, n)) >= abs(diff) - 1e-12).sum())
            done += c
        boots = np.concatenate(boots)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = (perm_hits + 1) / (B + 1)
        better = float((A[:, 0] > Bm[:, 0]).mean()) if metric != "BLEU-1" else float("nan")
        RESULTS.append({"model": a, "vs": b, "metric": metric, "diff": diff, "ci95": [float(lo), float(hi)],
                        "p": p, "share_images_better": better})

print(f"\n{'comparison':28s} {'metric':10s} {'diff':>8s} {'95% CI':>20s} {'p':>8s}  verdict")
for r in RESULTS:
    v = "SIGNIFICANT" if r["p"] < 0.05 else "not significant"
    print(f"{r['model'] + ' vs ' + r['vs']:28s} {r['metric']:10s} {r['diff']:+8.4f} "
          f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] {r['p']:8.4f}  {v}")

with open(f"{OUT}/significance.json", "w") as fh:
    json.dump({"n_images": n, "resamples": B, "models": files, "results": RESULTS}, fh, indent=1)
with open(f"{OUT}/per_caption_scores.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    cols = [(m, k) for m in MODELS for k in ["BERTScore", "ROUGE-1", "CIDEr"]]
    w.writerow(["image_id"] + [f"{m}:{k}" for m, k in cols])
    for q, i in enumerate(IDS):
        w.writerow([i] + [round(float(SC[m][k][q, 0]), 5) for m, k in cols])
print(f"\nDONE - download the 'significance' folder from the Output panel")
