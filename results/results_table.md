# Baseline results on the ROCOv2 test split (9,927 images)

Scored ImageCLEF-style (lower-case, links removed, numbers -> "number", punctuation removed;
BERTScore = microsoft/deberta-xlarge-mnli F1). The official ImageCLEF script is participant-only,
so ours follows the published description; small differences are possible.

| Model | Trainable params | BERTScore | ROUGE-1 | CIDEr | BLEU-1 | BLEU-4 |
|---|---|---|---|---|---|---|
| Copy most similar training case (no training) | 0 | - | - | 0.115* | - | 0.023* |
| Zero-shot: frozen CLIP ViT-B/32 picks most similar training caption | 0 | 0.578 | 0.151 | 0.047 | - | - |
| Zero-shot: frozen BiomedCLIP picks most similar training caption | 0 | 0.602 | 0.198 | 0.136 | - | - |
| ClipCap (Mokady et al. 2021), CLIP ViT-B/32, frozen GPT-2 | 42M | 0.603 | 0.228 | 0.177 | 0.146 | 0.026 |
| **B1: ClipCap + BiomedCLIP, frozen GPT-2** | 42M | **0.618** | **0.253** | **0.236** | 0.147 | 0.030 |
| Official ROCOv2 baseline (Rückert et al. 2024): ViT + BioMedLM, fully fine-tuned (reported) | ~2.8B | 0.626 | 0.235 | 0.203 | 0.177 | - |
| Official ROCOv2 baseline, **our replication**, greedy decoding (2 epochs, 4.3 h on one 48 GB GPU slice) | 3.52B | 0.619 | 0.215 | 0.172 | 0.154 | 0.029 |
| Official ROCOv2 baseline, **our replication**, beam search (4 beams, no repeated 3-grams) | 3.52B | 0.615 | 0.229 | **0.204** | 0.163 | 0.035 |

\* k-NN copy baseline scored with our earlier (non-ImageCLEF) cleaning; indicative only.

Notes
- Same frozen GPT-2 + Transformer mapper (K=10, 8 layers), 10 epochs, batch 40, AdamW 2e-5;
  only the frozen image encoder differs between ClipCap and B1.
- B1 vs ClipCap: BiomedCLIP improves every metric (CIDEr +33%, ROUGE-1 +11%, BERTScore +0.015).
- B1 vs official baseline: ~65x fewer trainable parameters; BERTScore within 0.008, higher ROUGE-1
  and CIDEr, lower BLEU-1 (our captions are shorter: 11.8 vs 22.0 words, BLEU penalises brevity).
- METEOR omitted from the comparison: we use NLTK's METEOR, the paper used the official tool.
- Replication vs reported: BERTScore 0.619 vs 0.626 (within 0.008; the paper's own text and table
  differ by 0.002), ROUGE-1 -0.020, CIDEr -0.031, BLEU-1 -0.023. Likely causes: the paper does not
  give the learning rate or decoding settings (we used 5e-5 and greedy), and our captions are short
  (14.2 vs 22.0 reference words), which costs BLEU/ROUGE recall. Val loss: 3.00 after epoch 1, 2.76 after epoch 2 (raw files in hpc_results/).
- B1 (42M trainable, frozen GPT-2) matches the replicated 3.5B fully fine-tuned baseline on
  BERTScore (0.618 vs 0.619) and beats it on ROUGE-1 (0.253 vs 0.215) and CIDEr (0.236 vs 0.172),
  with ~80x fewer trainable parameters.
- Decoding test (same trained replication model): beam search instead of greedy raises CIDEr
  0.172 -> 0.204 (paper 0.203), ROUGE-1 0.215 -> 0.229 (paper 0.235), BLEU-1 0.154 -> 0.163,
  BLEU-4 0.029 -> 0.035; BERTScore 0.619 -> 0.615. Caption length did NOT change (14.2 -> 13.9 words),
  so the gain comes from better word choice, not longer captions. The paper does not state its
  decoding; with beam search our replication matches it on CIDEr and is within ~0.01 on the rest.
  The remaining BLEU-1 gap is consistent with our captions being shorter than the references.

Novelty experiments built on B1 (Exp 1, 2, 3) are in `novelty_results.md`.
