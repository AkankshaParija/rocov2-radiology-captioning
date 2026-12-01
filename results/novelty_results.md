# Novelty experiments (all built on B1)

Every run here starts from **B1** (BiomedCLIP + trained Transformer mapper + frozen GPT-2, 42M trainable)
and is evaluated on the same ROCOv2 test split (9,927 images), scored ImageCLEF-style exactly like
`results_table.md` (BERTScore = deberta-xlarge-mnli F1, ROUGE = ROUGE-1 F1).
Baselines (ClipCap, B1, zero-shot, official ROCOv2 baseline) stay in `results_table.md`.

## A. Caption quality

The fair comparison for each experiment is the **control** row (B1 trained for the same extra epochs,
no retrieval), not the original 10-epoch B1.

| Run | What is added to B1 | Epochs | Best val loss | BERTScore | ROUGE-1 | CIDEr | BLEU-1 |
|---|---|---|---|---|---|---|---|
| B1 (reference, from results_table.md) | - | 10 | | 0.618 | 0.253 | 0.236 | 0.147 |
| Exp 1 control | nothing (just more training) | 16 (best at 16; stopped at 19) | 3.294 (B1: 3.323) | 0.618 | 0.251 | 0.244 | 0.144 |
| Exp 1a img_avg | top-3 retrieved images, similarity-weighted average, concatenated to the query embedding | 17 (stopped at 20) | 3.293 | 0.620 | 0.250 | 0.234 | 0.147 |
| **Exp 1b cap_prompt** | top-3 retrieved captions as a GPT-2 prompt (SmallCap-style) | 18 (stopped at 21) | **3.266** | **0.627** | 0.250 | 0.245 | **0.169** |
| **Prof Exp 2** (3.1) | top-20 visual neighbours, relevance network (visual + predicted-concept similarity), attention-weighted fusion with the input | 16 (stopped at 19) | 3.285 | 0.622 | **0.257** | **0.254** | 0.152 |
| Prof Exp 2, top-3 neighbours | as Prof Exp 2 but only 3 neighbours (same number as Exp 1): separates learned weighting from more neighbours | 16 (stopped at 19) | 3.288 | 0.622 | 0.256 | 0.251 | 0.152 |
| Prof Exp 3 (3.1 + 3.2 + 3.3) | Exp 2 + cross-image (target: predicted concepts) + prediction-level concept-consistency losses | 16 (stopped at 19) | 3.290 | 0.622 | 0.256 | 0.253 | 0.150 |
| Prof Exp 3, true-concept target | as above, cross-image target = annotated concepts (training only) | 16 (stopped at 19) | **3.285** | 0.622 | **0.257** | **0.254** | 0.156 |
| Extension 2c_nocon | on top of 1b: attention over 10 retrieved captions | best = start (1b) | 3.266 | 0.627 | 0.250 | 0.246 | 0.169 |
| Extension 2c_full_fix | as 2c_full, but 1b's mapper frozen and fusion gates start at 0.1 (so the fusion is on from step 1) | best at extra epoch 3 | 3.265 | 0.625 | 0.251 | 0.249 | 0.162 |
| Extension 2c_full | on top of 1b: attention over 10 retrieved captions + 10 predicted concepts | best = start (1b) | 3.266 | 0.627 | 0.250 | 0.246 | 0.169 |

Control: extra training barely moves anything (val loss -0.03, CIDEr +0.008, ROUGE-1 -0.002, BERTScore same),
so B1 was already close to converged and any gain in 1a/1b comes from retrieval. Avg caption 11.6 words vs 22.0 in the references.

img_avg vs control: no useful gain. The differences are tiny and point in opposite directions
(BERTScore +0.002 and BLEU-1 +0.003 are statistically real, CIDEr -0.010 is real too, ROUGE-1 no change; see B).
The neighbours' image embeddings are, by construction, very close to the query's, so averaging them adds
almost no new information to the mapper.

cap_prompt vs control: BERTScore +0.009 (0.618 -> 0.627, now level with the official 2.8B baseline's 0.626),
BLEU-1 +0.025, BLEU-4 0.031 -> 0.034, val loss -0.028; ROUGE-1 and CIDEr unchanged. Captions get longer (11.6 -> 13.4 words)
and more varied (8,765 vs 6,888 distinct captions on test). It is not just copying: only 2.2% of outputs are an exact
copy of a retrieved caption. Val loss bottomed out at extra epoch 8 and rose for 3 epochs, so it had converged
(more epochs would not help). Retrieved captions = new information; retrieved image embeddings (1a) = not.
-> Exp 2c attends over retrieved captions (+ predicted concepts).

Prof Exp 2 vs control: better on all four metrics (BERTScore +0.004, ROUGE-1 +0.006, CIDEr +0.010, BLEU-1 +0.008)
and vs Exp 1a img_avg; best ROUGE-1 and CIDEr of all our models. The fusion gate rose to 0.21, so the model mixes ~21% of
the relevance-weighted neighbours into the input. Learned weights fall with visual rank (0.18 on the nearest neighbour,
0.01 on the 20th). Complementary to 1b: captions (1b) improve meaning/wording (BERTScore, BLEU-1), relevance-weighted
images (Exp 2) improve word overlap (ROUGE-1, CIDEr). Significance test pending.

Prof Exp 3 (as written in the plan) = Exp 2 on captions (all differences <= 0.0015). Retrieval relevance DID improve:
concept F1 of the relevance-weighted neighbours (vs the image's true concepts) 0.272 -> 0.323 (+19%), top-1 neighbour
0.275 (visual) -> 0.330. But the cross-image loss collapsed to exactly 0 by epoch 3: its target (agreement with PREDICTED
concepts) is also an input of the relevance network, so the network just copied it, ignoring visual similarity (weights
flat over ranks). Concept head (3.2.2): F1@3 0.505, rare recall@3 1.4% (weaker than Exp 2a v2's 6%).
-> re-run with the annotated concepts as the cross-image target (only used in training; cannot be copied from inputs).

Prof Exp 3 with the annotated-concept target: the cross-image loss no longer collapses (1.11 -> 1.06, then flat: the
relevance network cannot predict true concept agreement much better from its inputs). Captions = Exp 2 (BERTScore 0.622,
ROUGE-1 0.257, CIDEr 0.254; BLEU-1 0.156 vs 0.152), best val loss of the professor's runs (3.2845 vs 3.2851) by a hair.
Retrieval: the top-weighted neighbour's concept F1 0.330 (Exp 2: 0.280, visual top-1: 0.275), while the weights stay
spread (weighted F1 0.284) and the gate reaches 0.20 (pred-target Exp 3: 0.156). Concept head rare recall@3 1.5%.
=> The two consistency losses make retrieval more medically relevant (+20% concept agreement of the top neighbour) but do
not move caption metrics beyond Exp 2: for caption quality they look redundant (the professor's "if redundant" case).
Significance test pending.

Extension 2c (full and nocon): no effect. Val loss never went below the starting point (3.266 -> 3.285, 3.275, 3.288;
early stop after 3 epochs), so the kept model is the epoch-0 one = Exp 1b; 9,868 of 9,927 test captions are identical to
1b's (the other 59 differ only by fp16 rounding). The fusion gates stayed at ~0 (|g| <= 0.002) and the attention stayed
uniform (0.10 on every candidate), i.e. the fusion never switched on. Likely causes: (1) gate-at-zero chicken-and-egg:
the attention layers get no gradient while the gate is 0, and the randomly initialised memory gives the gate no consistent
signal (unlike prof Exp 2, whose retrieved image embeddings are directly usable, so its gate grew to 0.21); (2) restarting
the already-converged 1b mapper at full learning rate made it overfit immediately (train 3.05 -> 3.01, val up).
1b already shows the top-3 captions as text, so the extra 7 candidates + concepts may add little on top.
Fix run (mapper frozen, gates start at 0.1): the model actively turned the fusion DOWN (gates 0.10 -> 0.05 -> 0.02),
val loss only 3.266 -> 3.265, attention stayed near uniform and picked slightly worse captions than uniform (concept F1
0.258 vs 0.268). Test: BERTScore 0.625 and BLEU-1 0.162 (below 1b), CIDEr 0.249 (+0.004). Conclusion: on top of 1b,
extra retrieved captions and predicted concepts carry no usable information; a clean negative result.

Retrieval never returns the image's own training pair. Epochs = B1's 10 + up to 15 more, with early stopping (patience 3).

## A2. How many retrieved images? (professor's Exp 2, k-sweep; figure: `k_sweep.png`)

Same model and training for every k; only the number of top-k visual neighbours changes. k is chosen on
VALIDATION loss; test scores are reported for all k. "k80/k95" = how many top-ranked neighbours receive 80% / 95%
of the learned relevance weight on average. "Neighbour concept F1" = concept agreement (vs the image's true UMLS
concepts) of the relevance-weighted neighbours / of the single most-weighted one.

| k | Best val loss | BERTScore | ROUGE-1 | CIDEr | BLEU-1 | Gate | k80 / k95 | Weight on #1 | Neighbour concept F1 (weighted / top-1) |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 3.2877 | 0.6225 | 0.2556 | 0.2509 | 0.1521 | 0.20 | 3 / 3 | 0.46 | 0.274 / 0.277 |
| 5 | 3.2865 | 0.6220 | 0.2552 | 0.2510 | 0.1513 | 0.20 | 4 / 5 | 0.36 | 0.271 / 0.273 |
| 10 | 3.2856 | 0.6224 | 0.2563 | 0.2525 | 0.1517 | 0.21 | 6 / 9 | 0.23 | 0.272 / 0.276 |
| **20 (plan)** | 3.2851 | 0.6225 | 0.2566 | 0.2539 | 0.1520 | 0.21 | 10 / 16 | 0.18 | 0.272 / 0.280 |
| 50 | **3.2843** | 0.6223 | 0.2561 | **0.2557** | 0.1519 | 0.21 | 19 / 35 | 0.12 | 0.273 / 0.280 |

Reading: more neighbours help only a little and with diminishing returns: val loss improves by 0.0034 from k=3 to
k=50 (vs 0.005 from Exp 1 to k=3), CIDEr rises slowly (0.251 -> 0.256), BERTScore/ROUGE-1/BLEU-1 are flat; 3 vs 20
is not significant. Validation would pick k=50, but its edge over k=20 is negligible (0.0008), so k=20 (the plan's
value) is a reasonable choice. The relevance weights do NOT concentrate on a few neighbours (at k=50, 95% of the
weight spreads over 35), and the weighted neighbours are no more medically relevant than plain visual ranking
(concept F1 ~0.27 at every k). So in Exp 2 (caption loss only) the relevance network acts as a learned, smooth
similarity weighting; it does not learn to pick medically better neighbours. That only happens with the consistency
losses of Exp 3 (top-1 concept F1 0.28 -> 0.33), which in turn do not change caption scores.

## A3. Exp 4: train the last GPT-2 layers of 1b (professor's viva suggestion, Kaggle)

Start = trained Exp 1b cap_prompt (start val 3.2659 = 1b, check passed); last k GPT-2 blocks + final norm trained
(LR 1e-5), mapper LR 2e-5, embeddings frozen; everything else = 1b (same prompt, beam 3, early stopping patience 3).

| Run | GPT-2 params trained | Best val loss | BERTScore | ROUGE-1 | CIDEr | BLEU-1 | BLEU-4 | Words | Best epoch (extra, after 1b) |
|---|---|---|---|---|---|---|---|---|---|
| 1b cap_prompt (GPT-2 frozen) | 0 | 3.266 | **0.627** | 0.250 | 0.245 | 0.169 | 0.034 | 13.4 | - |
| + last 1 block | 7.1M | 3.120 | 0.623 | **0.253** | **0.253** | **0.180** | **0.036** | 13.9 | 5 (stopped 8) |
| + last 2 blocks | 14.2M | **3.065** | 0.623 | 0.249 | 0.248 | 0.160 | 0.032 | 12.7 | 5 (stopped 8) |
| **+ last 4 blocks** | 28.4M | **2.986** | **0.627** | **0.258** | **0.260** | **0.191** | **0.039** | 14.5 | 5 (stopped 8) |

Reading (before significance tests): validation loss drops a lot (-0.15 / -0.20; 4-5x more than any earlier change,
e.g. Exp 2 gave -0.04), so the unfrozen layers clearly learn the radiology wording under teacher forcing. But the
generated captions improve only a little: 1 block gives our best BLEU-1 (0.180) and BLEU-4, CIDEr 0.253 (= Exp 2), ROUGE-1
+0.003, while BERTScore drops 0.004; 2 blocks is lower val loss but no better captions. So better likelihood does not turn
into better beam-search captions (a known mismatch between training loss and generation metrics); train loss keeps falling
(2.65 / 2.58) while val bottoms at epoch 5, i.e. the extra capacity starts to overfit. Only ~9-10% of captions are
identical to 1b's; exact copies of a retrieved caption fall from 2.2% to 1.1-1.6%. Significance tests pending (need GPU).

4 blocks (Kaggle, 2026-11-28) is our BEST MODEL: same BERTScore as 1b (0.6274 vs 0.6269) and the best ROUGE-1 (0.258),
CIDEr (0.260), BLEU-1 (0.191) and BLEU-4 (0.039) of all our runs; captions longer (14.5 words). It beats the official
2.8B ROCOv2 baseline on all four metrics (0.626 / 0.235 / 0.203 / 0.177). Not monotonic in k (1-2 blocks lowered
BERTScore to 0.623), so with one seed the 1 vs 2 vs 4 ordering should be stated with care.

### A3b. Same on the professor's Exp 2 (HPC; start = trained Exp 2, val 3.2851)

| Run | GPT-2 params trained | Best val loss | BERTScore | ROUGE-1 | CIDEr | BLEU-1 | Words |
|---|---|---|---|---|---|---|---|
| Exp 2 (GPT-2 frozen) | 0 | 3.285 | 0.622 | 0.257 | 0.254 | 0.152 | 11.8 |
| + last 1 block (HPC 18024) | 7.1M | 3.125 | 0.622 | **0.257** | **0.258** | **0.160** | 12.4 |
| + last 2 blocks (HPC 18025) | 14.2M | **3.063** | **0.625** | 0.256 | 0.258 | 0.155 | 12.0 |
| + last 4 blocks (HPC 18085; 18026 crashed on a /scratch write at epoch 4, val was 3.000) | 28.4M | ⏳ | | | | | |

Reading: same pattern as on 1b (val loss -0.16 / -0.22, captions change a little), but on Exp 2 the change is
mostly upward: CIDEr 0.254 -> 0.258 (our best CIDEr), BLEU-1 +0.008 (1 block), BERTScore +0.003 (2 blocks).
Significance pending.

## A4. Exp 5: combine 1b (caption prompt) + Exp 2 (concept-guided image fusion)

| Run | Start | Best val loss | BERTScore | ROUGE-1 | CIDEr | BLEU-1 | Gate |
|---|---|---|---|---|---|---|---|
| 1b cap_prompt | B1 | 3.266 | 0.627 | 0.250 | 0.245 | 0.169 | - |
| Exp 5a: Exp 2 fusion added on top of trained 1b | trained 1b (val 3.266) | 3.266 (= start) | 0.627 | 0.250 | 0.245 | 0.169 | 0.0015 / 0.018 / 0.044 at ep 1-3 |
| Exp 5b: prompt + fusion trained jointly from B1 | B1 (val 3.821) | 3.259 (ep 7 of 10) | 0.622 | 0.248 | 0.244 | 0.144 | 0.21 |

5a: the gate opened slowly (0.04 by epoch 3, Exp 2 from B1: 0.17) but validation never improved on the start
(3.282 / 3.292 / 3.282), so early stopping kept the starting model and the test captions are exactly 1b's (same
failure as 2c: on top of a converged 1b the extra input is not used). 5b trains both together from B1 instead.

5b (trained jointly from B1, so the fusion is used: gate 0.21, weights sharply favour the top visual neighbours,
0.19 on rank 1 vs Exp 2's spread): best val loss 3.259, slightly BELOW 1b's 3.266, but test captions get SHORTER
(11.8 words vs 13.4) and every metric is lower than 1b (BERTScore 0.622 vs 0.627, BLEU-1 0.144 vs 0.169) and also
below Exp 2 on ROUGE-1/CIDEr (0.248/0.244 vs 0.257/0.254). Same decoding as 1b (beam 3, no repeated 3-grams).
Message: the two kinds of retrieval do not add up; when both are trained together the image fusion takes over and the
model behaves like Exp 2 with shorter captions; a lower val loss does not guarantee better generated captions.
Negative result for Exp 5 (both versions). Best model stays 1b + last 4 GPT-2 layers (A3).

## B. Are the differences real? (paired significance tests, 9,927 test images)

Paired bootstrap (10,000 resamples) for the 95% CI and paired randomization test for p. The per-caption
re-scoring reproduces every reported score exactly. "Better on" = share of test images where the model's
caption scores strictly higher (ties count as not better).

| Comparison | Metric | Difference | 95% CI | p | Better on | Verdict |
|---|---|---|---|---|---|---|
| **1b cap_prompt vs control** | BERTScore | **+0.0085** | [+0.0074, +0.0097] | 0.0001 | 54% of images | **real gain** |
| | BLEU-1 | **+0.0253** | [+0.0225, +0.0280] | 0.0001 | - | **real gain** |
| | ROUGE-1 | -0.0012 | [-0.0035, +0.0011] | 0.30 | 45% | no difference |
| | CIDEr | +0.0009 | [-0.0084, +0.0101] | 0.85 | 51% | no difference |
| 1a img_avg vs control | BERTScore | +0.0019 | [+0.0010, +0.0029] | 0.0002 | 48% | real but tiny |
| | BLEU-1 | +0.0035 | [+0.0011, +0.0059] | 0.004 | - | real but tiny |
| | ROUGE-1 | -0.0013 | [-0.0031, +0.0005] | 0.16 | 40% | no difference |
| | CIDEr | -0.0102 | [-0.0173, -0.0031] | 0.006 | 42% | real drop |

| **Prof Exp 2 vs control** | BERTScore | **+0.0041** | [+0.0031, +0.0050] | 0.0001 | | **real gain** |
| | ROUGE-1 | **+0.0056** | [+0.0037, +0.0074] | 0.0001 | | **real gain** |
| | CIDEr | **+0.0095** | [+0.0023, +0.0168] | 0.011 | | **real gain** |
| | BLEU-1 | **+0.0081** | [+0.0057, +0.0106] | 0.0001 | | **real gain** |
| **Prof Exp 2 vs Exp 1a img_avg** | BERTScore | +0.0022 | [+0.0012, +0.0031] | 0.0001 | | real gain |
| | ROUGE-1 | +0.0069 | [+0.0051, +0.0087] | 0.0001 | | real gain |
| | CIDEr | +0.0197 | [+0.0125, +0.0270] | 0.0001 | | real gain |
| | BLEU-1 | +0.0046 | [+0.0022, +0.0070] | 0.0001 | | real gain |
| Prof Exp 3 (pred target) vs Exp 2 | all four | -0.0005 to -0.0016 | all CIs include 0 | 0.09-0.67 | | no difference |
| Prof Exp 3 (pred target) vs control | BERTScore / ROUGE-1 / CIDEr / BLEU-1 | +0.0036 / +0.0048 / +0.0084 / +0.0065 | all CIs above 0 | <= 0.026 | | real gain |
| Prof Exp 3 (true target) vs Exp 2 | BERTScore / ROUGE-1 / CIDEr | -0.0003 / +0.0000 / +0.0001 | include 0 | 0.39-0.97 | | no difference |
| | BLEU-1 | +0.0037 | [+0.0019, +0.0056] | 0.0001 | | real but tiny |
| Prof Exp 3 (true) vs Exp 3 (pred) | BLEU-1 | +0.0053 | [+0.0035, +0.0072] | 0.0001 | | real but tiny; others no difference |
| Exp 2 top-3 vs Exp 1a img_avg (same 3 neighbours) | BERTScore / ROUGE-1 / CIDEr / BLEU-1 | +0.0022 / +0.0059 / +0.0166 / +0.0048 | all CIs above 0 | <= 0.0002 | | **real gain on all four** |
| Exp 2 top-3 vs control | BERTScore / ROUGE-1 / BLEU-1 | +0.0041 / +0.0046 / +0.0083 | all above 0 | 0.0001 | | real gain |
| | CIDEr | +0.0064 | [-0.0011, +0.0141] | 0.10 | | not significant |
| Exp 2 (20) vs Exp 2 top-3 | all four | -0.0001 to +0.0031 | all CIs include 0 | 0.12-0.89 | | **no difference** |
| Prof Exp 2 vs Exp 1b cap_prompt | BERTScore | -0.0044 | [-0.0056, -0.0033] | 0.0001 | | 1b better |
| | ROUGE-1 | +0.0068 | [+0.0045, +0.0090] | 0.0001 | | Exp 2 better |
| | CIDEr | +0.0086 | [-0.0004, +0.0178] | 0.066 | | no difference |
| | BLEU-1 | -0.0171 | [-0.0198, -0.0144] | 0.0001 | | 1b better |

Summary (significance run 2, HPC 16382): the professor's Exp 2 (3.1) is a real improvement over both the control and Exp 1 on every metric tested.
Adding the two consistency losses (Exp 3 / 3.3) does not change caption quality vs Exp 2 (only a tiny BLEU-1 gain with the
annotated-concept target). With the SAME 3 neighbours as Exp 1, learned weighting already beats Exp 1 on all four metrics, and 20 vs 3
neighbours makes no significant difference: the gain comes from how neighbours are used, not how many.
Exp 2 and Exp 1b are complementary: 1b wins BERTScore/BLEU-1, Exp 2 wins ROUGE-1.

p = 0.0001 is the smallest value 10,000 permutations can give. All "real" results except img_avg CIDEr
also survive a Bonferroni correction for the 8 tests (threshold 0.006); img_avg CIDEr is right on it.
These tests cover test-set sampling only: each model was trained once (one seed), so training-run
variation is not measured.

## C. Concept prediction and retrieval quality (Exp 2a/2b, no captions generated)


"Rare" = UMLS concept seen in <= 50 training images. Concepts = official ROCOv2 UMLS CUIs (1,947).

**2a: concept predictor (BiomedCLIP image embedding -> concepts)**

| Predictor | Precision | Recall | F1 | Rare recall | Rare F1 | Rare recall@10 |
|---|---|---|---|---|---|---|
| v1: MLP, BCE loss, threshold 0.4 | 0.916 | 0.484 | 0.590 | 0.000 | 0.000 | 0.046 |
| v2: MLP, ASL loss + 0.5 x zero-shot text match, top-3 per image | 0.536 | 0.546 | 0.507 | 0.060 | 0.056 | **0.203** |

**2b: retrieval quality (top-20 BiomedCLIP visual candidates re-ranked by concept match)**

| Retrieval | Top-1 concept F1 | Top-1 rare F1 | Top-3 rare recall |
|---|---|---|---|
| Visual only (Exp 1 retrieval) | 0.464 | 0.031 | 0.076 |
| Visual + v1 predicted concepts (lambda tuned to 0 = no effect) | 0.464 | 0.031 | 0.076 |
| Visual + v2 predicted concepts (lambda 1.0) | 0.511 | 0.039 | 0.062 |
| Visual + TRUE concepts (upper bound, lambda 0.5) | 0.577 | 0.088 | 0.159 |

Notes
- v2 finally detects some rare concepts (rare recall 0 -> 6%; in the top-10 guesses 4.6% -> 20%),
  at the cost of precision, because it always outputs 3 concepts. ASL beat BCE; the "lift" prior term did not help (beta = 0).
- Re-ranking with v2 concepts closes ~40% of the gap to the true-concept upper bound on top-1 concept F1
  and ~14% on top-1 rare F1, but lowers top-3 rare recall (the 3 picks become more alike).
- Train predictions are 5-fold out-of-fold and match test quality (F1 0.512 vs 0.507), so Exp 2c trains on realistic inputs.

## B2. Significance for Exp 4 and Exp 5 (Kaggle, 2026-11-28; same test as B, 9,927 images, 10,000 resamples)

Files: `sig_exp45_results/significance_exp45/`. Exp 2 + 4 layers (HPC 18085) not run yet, so not included.

| Comparison | BERTScore | ROUGE-1 | CIDEr | BLEU-1 | Verdict |
|---|---|---|---|---|---|
| **1b + 4 layers vs 1b** | +0.0005 (p=0.36, ns) | **+0.0086 (p=0.0001)** | **+0.0150 (p=0.0005)** | **+0.0220 (p=0.0001)** | **real gain on 3 overlap metrics, BERTScore unchanged** |
| 1b + 1 layer vs 1b | **-0.0035 (p=0.0001)** | +0.0037 (p=0.0004) | +0.0072 (p=0.057, ns) | +0.0107 (p=0.0001) | trade-off: meaning down, overlap up |
| 1b + 2 layers vs 1b | **-0.0037 (p=0.0001)** | -0.0011 (ns) | +0.0025 (ns) | -0.0087 (p=0.0001) | worse |
| 2 layers vs 1 layer | -0.0002 (ns) | -0.0048 (p=0.0001) | -0.0047 (ns) | -0.0195 (p=0.0001) | 2 slightly worse than 1 |
| **4 layers vs 2 layers** | **+0.0041 (p=0.0001)** | **+0.0097 (p=0.0001)** | **+0.0126 (p=0.0002)** | **+0.0308 (p=0.0001)** | **4 clearly better on all 4** |
| Exp 2 + 1 layer vs Exp 2 | -0.0005 (ns) | +0.0009 (ns) | +0.0045 (ns) | +0.0082 (p=0.0001) | tiny (BLEU-1 only) |
| Exp 2 + 2 layers vs Exp 2 | +0.0024 (p=0.0001) | -0.0008 (ns) | +0.0040 (ns) | +0.0032 (p=0.011) | small gain (BERTScore, BLEU-1) |
| Exp 2 + 2 vs + 1 layer | +0.0029 (p=0.0001) | -0.0017 (ns) | -0.0005 (ns) | -0.0050 (p=0.0001) | mixed |
| Exp 2 vs 1b (reference) | -0.0044 (p=0.0001) | +0.0068 (p=0.0001) | +0.0086 (p=0.067, ns) | -0.0171 (p=0.0001) | known trade-off |
| Exp 5a vs 1b | 0 | 0 | 0 | 0 | identical captions |
| Exp 5b vs 1b | **-0.0050 (p=0.0001)** | -0.0018 (p=0.052, ns) | -0.0016 (ns) | **-0.0247 (p=0.0001)** | worse |
| Exp 5b vs Exp 2 | -0.0005 (ns) | **-0.0085 (p=0.0001)** | **-0.0101 (p=0.023)** | **-0.0075 (p=0.0001)** | worse |

Take-aways: (1) the best model (1b + 4 GPT-2 layers) is a REAL improvement over 1b on ROUGE-1, CIDEr and BLEU-1 and
keeps BERTScore (no loss); (2) the layer count matters non-monotonically on 1b: 1 and 2 layers significantly lower
BERTScore, 4 layers significantly beats 2 on every metric (one seed each, so the dip at 1-2 may partly be run luck);
(3) on Exp 2, unfreezing gives only small gains so far; (4) Exp 5 is confirmed negative (5b significantly worse than
both parents). The comparison with the official 2.8B baseline uses its published numbers, so it cannot be
significance-tested (we do not have its per-caption outputs).
