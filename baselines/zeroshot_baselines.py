# %% [markdown]
# # Zero-shot results for ClipCap's and B1's encoders on ROCOv2 (no training)
#
# "Zero-shot" = nothing is trained on ROCOv2. We use each frozen encoder exactly as released:
#
# * **CLIP ViT-B/32** (the encoder inside ClipCap)
# * **BiomedCLIP** (the encoder inside our B1)
#
# These models have an image tower AND a text tower that put images and text in one shared
# space. Zero-shot captioning by retrieval: embed all 59,962 ROCOv2 *training captions* with the
# text tower, embed each *test image* with the image tower, and output the training caption
# whose embedding is most similar to the image (cosine similarity). No mapper, no GPT-2, no
# gradient step.
#
# Compared with the trained ClipCap / B1 rows, this shows how much our trained mapper adds.
# Scoring is identical to all our other results (ImageCLEF-style cleaning; BERTScore with
# microsoft/deberta-xlarge-mnli F1; ROUGE-1; BLEU; CIDEr) on the official test split (9,927).
#
# Kaggle: GPU T4 x1, Internet ON. Runtime about 30-45 min (most of it BERTScore).

# %%
import os, subprocess, sys
if os.path.isdir("/kaggle/working") or os.path.isdir("/content"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "open_clip_torch", "datasets>=2.18", "pycocoevalcap", "bert-score", "rouge-score"], check=False)

# %%
import json, re, string, time, csv
import numpy as np
import torch

# ---------------- config ----------------
RUN_ENCODERS = ["clip_vitb32", "biomedclip"]
RUN_BERTSCORE = True
BERTSCORE_MODEL = "microsoft/deberta-xlarge-mnli"
SMOKE = False                 # True = tiny check (200 train captions, 16 test images)

HF_DATASET = "eltorio/ROCOv2-radiology"
ENCODERS = {"clip_vitb32": ("ViT-B-32", "openai"),
            "biomedclip": ("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224", None)}
NAMES = {"clip_vitb32": "Zero-shot CLIP ViT-B/32 (ClipCap's encoder)",
         "biomedclip": "Zero-shot BiomedCLIP (B1's encoder)"}
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else ("/content" if os.path.isdir("/content") else ".")
OUT = f"{WORK}/zeroshot"
os.makedirs(OUT, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, "| out:", OUT, "| smoke:", SMOKE)

# %% [markdown]
# ## 1. Data: training captions (text only) and test images

# %%
from datasets import load_dataset


def train_captions():
    """Only the caption column is needed; try to read it without downloading the images."""
    n = 200 if SMOKE else None
    try:
        ds = load_dataset(HF_DATASET, split="train", streaming=True, columns=["image_id", "caption"])
    except Exception as e:
        print("column-only read not supported here, streaming full rows instead:", type(e).__name__)
        ds = load_dataset(HF_DATASET, split="train", streaming=True).select_columns(["image_id", "caption"])
    if n:
        ds = ds.take(n)
    t0, ids, caps = time.time(), [], []
    for r in ds:
        ids.append(r["image_id"]); caps.append(r["caption"])
    print(f"train captions: {len(caps)} in {time.time()-t0:.0f}s")
    return ids, caps


TRAIN_IDS, TRAIN_CAPS = train_captions()

# %% [markdown]
# ## 2. Zero-shot retrieval with each frozen encoder

# %%
import open_clip
from torch.utils.data import DataLoader


def load_encoder(key):
    name, pretrained = ENCODERS[key]
    if pretrained:
        model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained)
    else:
        model, preprocess = open_clip.create_model_from_pretrained(name)
    return model.to(DEVICE).eval(), preprocess, open_clip.get_tokenizer(name)


@torch.no_grad()
def embed_texts(model, tokenizer, texts, bs=256):
    out = []
    for s in range(0, len(texts), bs):
        tok = tokenizer(texts[s:s + bs]).to(DEVICE)      # tokenizer truncates to the model's context length
        with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
            f = model.encode_text(tok)
        out.append(torch.nn.functional.normalize(f.float(), dim=-1))
    return torch.cat(out)


@torch.no_grad()
def retrieve_for_test(model, preprocess, text_emb):
    ds = load_dataset(HF_DATASET, split="test", streaming=True)
    if SMOKE:
        ds = ds.take(16)

    def collate(rows):
        return (torch.stack([preprocess(r["image"].convert("RGB")) for r in rows]),
                [(r["image_id"], r["caption"]) for r in rows])

    loader = DataLoader(ds, batch_size=128, num_workers=0 if SMOKE else 2, collate_fn=collate)
    rows, t0 = [], time.time()
    for i, (imgs, meta) in enumerate(loader):
        with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
            f = model.encode_image(imgs.to(DEVICE))
        f = torch.nn.functional.normalize(f.float(), dim=-1)
        best = (f @ text_emb.T).argmax(dim=1).tolist()   # most similar training caption
        rows += [(iid, gt, TRAIN_CAPS[b], TRAIN_IDS[b]) for (iid, gt), b in zip(meta, best)]
        if i % 20 == 0:
            print(f"  {len(rows)} test images, {(time.time()-t0)/60:.1f} min")
    return rows


PRED_FILES = {}
for key in RUN_ENCODERS:
    print(f"\n=== {NAMES[key]} ===")
    model, preprocess, tokenizer = load_encoder(key)
    t0 = time.time()
    text_emb = embed_texts(model, tokenizer, TRAIN_CAPS)
    print(f"embedded {len(TRAIN_CAPS)} training captions in {time.time()-t0:.0f}s")
    rows = retrieve_for_test(model, preprocess, text_emb)
    path = f"{OUT}/preds_zeroshot_{key}.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image_id", "ground_truth", "generated", "retrieved_train_id"]); w.writerows(rows)
    PRED_FILES[key] = path
    print("saved", path, len(rows), "rows")
    del model, text_emb
    torch.cuda.empty_cache() if DEVICE == "cuda" else None

# %% [markdown]
# ## 3. Score ImageCLEF-style (same as all our other results)

# %%
_link = re.compile(r"(https?://\S+|www\.\S+)")
_num = re.compile(r"\d+(?:[.,]\d+)*")
_punct = str.maketrans({c: " " for c in string.punctuation})


def clean(t):
    t = _link.sub(" ", t.lower())
    t = _num.sub(" number ", t)
    return " ".join(t.translate(_punct).split())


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
    if RUN_BERTSCORE:
        from bert_score import score as bs
        _bsm = sys.modules["bert_score.score"]
        _orig = _bsm.get_tokenizer
        def _tok512(*a, **k):
            t = _orig(*a, **k); t.model_max_length = 512; return t   # new transformers reports a huge limit
        _bsm.get_tokenizer = _tok512
        F = bs([x or "empty" for x in P], [x or "empty" for x in R], model_type=BERTSCORE_MODEL,
               batch_size=32, device=DEVICE, verbose=False)[2]
        out["BERTScore_F1"] = float(F.mean())
    out["n"] = len(P)
    out["avg_words_generated"] = float(np.mean([len(x.split()) for x in preds]))
    return out


RESULTS = {}
for key, path in PRED_FILES.items():
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    t0 = time.time()
    RESULTS[key] = score([r["generated"] for r in rows], [r["ground_truth"] for r in rows])
    print(f"\n{NAMES[key]}  (scored in {(time.time()-t0)/60:.1f} min)")
    for k, v in RESULTS[key].items():
        print(f"  {k:20s} {v:.4f}" if isinstance(v, float) else f"  {k:20s} {v}")
with open(f"{OUT}/zeroshot_scores.json", "w") as fh:
    json.dump({NAMES[k]: v for k, v in RESULTS.items()}, fh, indent=2)

# %% [markdown]
# ## 4. Comparison with the trained models

# %%
TRAINED = {  # our earlier ImageCLEF-style results on the same test split
    "ClipCap (CLIP + trained mapper, frozen GPT-2)": (0.603, 0.228, 0.177, 0.146),
    "B1 (BiomedCLIP + trained mapper, frozen GPT-2)": (0.618, 0.253, 0.236, 0.147),
    "Official baseline, paper": (0.626, 0.235, 0.203, 0.177),
}
print(f"\n{'Model':52s} {'BERTScore':>9s} {'ROUGE-1':>8s} {'CIDEr':>7s} {'BLEU-1':>7s}")
for key, r in RESULTS.items():
    print(f"{NAMES[key]:52s} {r.get('BERTScore_F1', float('nan')):9.3f} {r['ROUGE1_F']:8.3f} {r['CIDEr']:7.3f} {r['BLEU1']:7.3f}")
for name, (b, ro, c, bl) in TRAINED.items():
    print(f"{name:52s} {b:9.3f} {ro:8.3f} {c:7.3f} {bl:7.3f}")
print("\nDONE - download the 'zeroshot' folder from the Output panel")
