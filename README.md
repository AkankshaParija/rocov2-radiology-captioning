# Retrieval-Augmented Radiology Image Captioning on ROCOv2

Deep Learning course project. **Input:** a radiology image (3×224×224). **Output:** a one-sentence caption
(scan type, body region, finding) of at most 64 GPT-2 tokens.

> **Headline:** our final model beats the official ROCOv2 baseline (ViT + BioMedLM, ~2.8B trained parameters)
> on all four metrics while training only **~70M parameters (~40× fewer)**.

![Model comparison](results/figures/model_comparison.png)

---

## 1. How the model works

Both big models stay (mostly) frozen. We train a small **mapper** that turns the image into a "prefix" GPT-2 can read,
and we help GPT-2 with **retrieval**: the captions of the most similar training images are given to it as a text prompt.

```mermaid
flowchart LR
    IMG["🩻 Radiology image<br/>3×224×224"] --> ENC["BiomedCLIP image encoder<br/><i>frozen</i>"]
    ENC -->|"512-dim vector"| MAP["Transformer mapper<br/>8 layers · 8 heads<br/><b>trained (42M)</b>"]
    MAP -->|"10 prefix tokens"| GPT["GPT-2 (124M, 12 blocks)<br/>frozen · <b>last 4 blocks trained</b> in final model"]
    ENC -->|"search 59,958<br/>training images"| RET["Top-3 most similar<br/>training captions"]
    RET -->|"text prompt:<br/>Similar images show: c1 / c2 / c3.<br/>This image shows:"| GPT
    GPT -->|"beam search, width 3"| CAP["📝 Caption"]

    classDef frozen fill:#f2f2f2,stroke:#999,color:#191919;
    classDef trained fill:#dbeafe,stroke:#257de0,color:#191919;
    class ENC frozen;
    class MAP,GPT trained;
```

Every experiment changes one part of this same chain:

![Architecture: where each experiment plugs in](results/architecture_diagram.png)

| Step | What we changed | Idea |
|---|---|---|
| **B1** | CLIP → **BiomedCLIP** in ClipCap | a medical image encoder understands scans better |
| **Exp 1a** | add the average of the 3 most similar training images' embeddings | "similar scans look alike" |
| **Exp 1b** | give GPT-2 the 3 most similar training **captions** as a prompt | similar scans are described with similar words |
| **Exp 2** | 20 neighbours, a small network scores how relevant each is, a gate mixes them in | learn *which* neighbours to trust |
| **Exp 3** | Exp 2 + two concept losses (KL + ASL) | make retrieval medically relevant |
| **Exp 4 / Final** | train the last 1, 2 or 4 GPT-2 blocks on top of 1b | let GPT-2 learn radiology wording |
| Exp 2c, Exp 5 | cross-attention over captions; 1b prompt + Exp 2 fusion | negative results (kept for honesty) |

**Losses.** All captioning models use next-token cross-entropy on the caption:
`L = −(1/T) Σₜ log p(wₜ | prefix, prompt, w₁…wₜ₋₁)`.
Exp 3 adds `0.5 · L_KL` (cross-image concept consistency) and `0.1 · L_ASL` (asymmetric loss on a concept head).
Exp 2's fusion: `x' = x + tanh(g) · (r − x)`, where `r` is the relevance-weighted neighbour embedding and the gate `g` starts at 0.

---

## 2. Results

All rows: ROCOv2 test split (9,927 images), beam search width 3, no repeated 3-grams, max 64 tokens.

| Model | Trained params | BERTScore | ROUGE-1 | CIDEr | BLEU-1 |
|---|---|---|---|---|---|
| Official ROCOv2 baseline (reported) | ~2.8B | 0.626 | 0.235 | 0.203 | 0.177 |
| Official baseline, our re-run (beam 3) | 3.52B | 0.615 | 0.229 | 0.204 | 0.163 |
| Zero-shot BiomedCLIP (nearest training caption) | 0 | 0.602 | 0.198 | 0.136 | – |
| ClipCap (general CLIP ViT-B/32) | 42M | 0.603 | 0.228 | 0.177 | 0.146 |
| **B1**: BiomedCLIP + ClipCap mapper + frozen GPT-2 | 42M | 0.618 | 0.253 | 0.236 | 0.147 |
| Control (B1 + same extra epochs) | 42M | 0.618 | 0.251 | 0.244 | 0.144 |
| Exp 1a: averaged top-3 retrieved image embeddings | 42M | 0.620 | 0.250 | 0.234 | 0.147 |
| Exp 1b: top-3 retrieved captions as GPT-2 prompt | 42M | 0.627 | 0.250 | 0.245 | 0.169 |
| Exp 2: top-20 neighbours, relevance MLP + gated fusion | 42M | 0.622 | 0.257 | 0.254 | 0.152 |
| Exp 3: Exp 2 + cross-image KL + concept ASL loss (fixed) | 45M | 0.622 | 0.257 | 0.254 | 0.156 |
| Exp 2c: gated cross-attention over captions + concepts | – | = 1b | | | |
| Exp 4: 1b + last 1 GPT-2 block trained | +7.1M | 0.623 | 0.253 | 0.253 | 0.180 |
| Exp 4: 1b + last 2 GPT-2 blocks | +14.2M | 0.623 | 0.249 | 0.248 | 0.160 |
| **Final: 1b + last 4 GPT-2 blocks** | ~70M | **0.627** | **0.258** | **0.260** | **0.191** |
| Exp 5b: 1b prompt + Exp 2 fusion, trained from B1 | – | 0.622 | 0.248 | 0.244 | 0.144 |

**Significance** (paired bootstrap + randomization test, 10,000 each): final vs 1b is significant on ROUGE-1,
CIDEr and BLEU-1 (p ≤ 0.0005); BERTScore is unchanged. Exp 2 beats the control on all four metrics (p ≤ 0.011).
Details: [`results/novelty_results.md`](results/novelty_results.md).

### Small model, same quality

![Trained parameters vs BERTScore](results/figures/params_vs_bertscore.png)

### BiomedCLIP learns faster than general CLIP (B1 vs ClipCap)

![Validation loss curves](results/val_loss_curves.png)

### How many neighbours to retrieve (Exp 2)

![k sweep](results/k_sweep.png)

---

## 3. Dataset

[ROCOv2](https://doi.org/10.1038/s41597-024-03496-6) (Rückert et al., 2024; ImageCLEFmedical Caption):
59,958 train / 9,904 validation / 9,927 test images from PubMed Central with author-written captions
(avg. 22 words) and UMLS concepts (1,947 concepts, ~3.4 per image). Images come from the Hugging Face copy
(`eltorio/ROCOv2-radiology`); **concept labels come from the official Zenodo CSVs**
(the HF copy only has ~20 concept tags). The dataset and model weights are **not** in this repo.

**Concepts are long-tailed.** We call a concept *rare* if it appears in ≤ 50 training images (our choice):
78% of concepts are rare, but together they are only 14% of all labels. 37% of test images contain at least one.

![Concept long tail](results/figures/concept_long_tail.png)

**Captions are shorter than the references.** The author-written captions include details that are not visible
in the image (exact sizes, patient history, abbreviation keys), so the model leaves them out.

![Caption length](results/figures/caption_length.png)

## 4. Scoring

ImageCLEF-style preprocessing (lower-case, remove links, numbers → "number", remove punctuation).
BERTScore F1 with `microsoft/deberta-xlarge-mnli` (main metric), ROUGE-1 F, CIDEr (pycocoevalcap),
BLEU-1. The official scorer is participant-only, so ours is rebuilt from its published description.

---

## 5. Repository layout

| Folder | Contents |
|---|---|
| `baselines/` | `clipcap_baseline.py` — ClipCap / B1 training + scoring (also extracts the frozen CLIP/BiomedCLIP embeddings). `zeroshot_baselines.py` — zero-shot nearest-caption baselines. `score_kaggle_preds_colab.ipynb` — scores a predictions CSV. |
| `official_baseline_replication/` | Slurm scripts to re-run the official ViT + BioMedLM baseline (own README; run 00 → 04). |
| `exp1_retrieval/` | `exp1_retrieval.py` — Exp 1a (image-embedding average), Exp 1b (caption prompt) and the control; notebooks are the Kaggle launchers for each mode. |
| `exp2_concepts/` | Concept predictors: `exp2_concepts.py` (v1, BCE) and `exp2a_v2_rare.py` (v2, ASL + zero-shot text match, 5-fold out-of-fold train predictions). |
| `exp2_3_prof_hpc/` | `prof_exp23.py` + `prof_exp23.sbatch` — Exp 2 (relevance-weighted gated fusion) and Exp 3 (+ KL and concept losses). Env vars: `UNFREEZE_LAYERS` (Exp 4 on Exp 2), `CAP_PROMPT` / `CAP_START` (Exp 5). |
| `exp2c_attention/` | `exp2c_attention.py` — gated cross-attention variant (negative result). |
| `exp4_gpt2_finetune/` | `gpt2_finetune.py` — trains the last k GPT-2 blocks on top of 1b (final model = k=4). |
| `exp5_prompt_plus_fusion/` | Exp 5a/5b notebooks (1b prompt + Exp 2 fusion; negative result). |
| `significance/` | `significance_tests.py` — paired bootstrap + randomization tests (env `ONLY`, `SIG_NAME`). |
| `checks/` | Early sanity checks: kNN retrieval quality, concept predictability. |
| `results/` | Results tables, figures (`make_figures.py` redraws the charts), and `metrics/` (all `test_metrics.json`, training histories, significance JSONs). |

## 6. How to reproduce

Hardware: a single 16 GB GPU (Kaggle T4) is enough for everything except the official baseline,
which needs ~48 GB (we used a university Slurm cluster).

```bash
pip install torch transformers open_clip_torch datasets pandas numpy scikit-learn bert-score rouge-score pycocoevalcap
```

1. **B1 / ClipCap:** `python baselines/clipcap_baseline.py` — downloads ROCOv2 from HF, caches frozen embeddings, trains the mapper (10 epochs, AdamW 2e-5, batch 40, as in ClipCap), writes `test_predictions.csv` + `test_metrics.json`.
2. **Zero-shot:** `python baselines/zeroshot_baselines.py` (needs the cached embeddings from step 1).
3. **Exp 1:** `python exp1_retrieval/exp1_retrieval.py` with `RUN_VARIANT` set to `control`, `img_avg`, `cap_prompt` or `all`; starts from the B1 checkpoint.
4. **Concepts (Exp 2a):** `python exp2_concepts/exp2a_v2_rare.py` (needs the Zenodo concept CSVs).
5. **Exp 2 / 3:** `sbatch exp2_3_prof_hpc/prof_exp23.sbatch` (or run `prof_exp23.py` directly; edit the paths at the top).
6. **Exp 4 / final model:** `python exp4_gpt2_finetune/gpt2_finetune.py` with env `UNFREEZE_LAYERS` = 1, 2 or 4; starts from the Exp 1b checkpoint.
7. **Significance:** `python significance/significance_tests.py` pointed at the predictions CSVs.

Paths at the top of each script point at Kaggle input datasets or the cluster scratch folder;
change them to your own locations.

## 7. Limitations

- One training seed per model.
- Generated captions are short (median 14 words vs 18 in the references).
- Specific and rare findings are often wrong; the model can copy a wrong finding from a retrieved caption.
- No per-image significance test against the official model (only its aggregate scores are published).

## References

- Rückert et al., *ROCOv2: Radiology Objects in COntext Version 2*, Scientific Data 11:688, 2024.
- Mokady et al., *ClipCap: CLIP Prefix for Image Captioning*, arXiv:2111.09734, 2021.
- Ramos et al., *SmallCap: Lightweight Image Captioning Prompted with Retrieval Augmentation*, CVPR 2023.
- Zhang et al., *BiomedCLIP*, arXiv:2303.00915, 2023.
- Ridnik et al., *Asymmetric Loss for Multi-Label Classification*, ICCV 2021.
