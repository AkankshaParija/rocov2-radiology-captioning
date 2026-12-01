# Professor's novelty plan (pasted by the user, 2026-11-24)

Simple retrieval + feature averaging (Baseline): [Use similar medical images to help generate a better caption.] Retrieve 3 similar medical images and combine their embeddings with the input image embedding. Keep BiomedCLIP and GPT-2 frozen. Fine-tune the existing mapper using the fused embedding. Check whether adding information from similar images improves caption generation.

Concept-aware retrieval + attention-based fusion: [Instead of retrieving images based only on appearance, also consider their medical meaning.] Retrieve images that are similar both visually and medically, then let the model learn which retrieved information is useful. Keep BiomedCLIP and GPT-2 frozen. Train the attention-based fusion module and fine-tune the mapper. Train a concept predictor separately using training-set UMLS annotations. Improve retrieval quality and learn how to use relevant medical information rather than simply averaging all retrieved embeddings.

Proposed Method: Concept-Guided Adaptive Retrieval with Dual-Level Concept Consistency for Medical Image Caption Generation

3.1 Concept-Guided Adaptive Retrieval
- Candidate retrieval: Use pretrained BiomedCLIP to retrieve the top-20 visually similar images from the ROCOv2 training dataset.
- Medical concept prediction: Train a concept prediction head using ROCOv2 UMLS annotations to predict medical concepts for the input image.
- Learned relevance scoring: Train a relevance network to assign weights to retrieved images based on visual similarity, medical concept similarity, and usefulness for caption generation.
- Feature fusion: Combine retrieved image embeddings using the learned relevance weights and fuse them with the input image embedding.
- Caption generation: Pass the fused representation through the mapper and frozen GPT-2 to generate a medical caption.
- Training: Keep BiomedCLIP and GPT-2 frozen. Train the relevance network, fusion module, and mapper using caption generation loss.

3.2 Dual-Level Concept Consistency: two additional objectives to improve medical relevance and factuality.
- 3.2.1 Cross-Image Concept Consistency (Retrieval Level): compare the predicted UMLS concepts of the input image with the UMLS annotations of retrieved images; measure concept agreement between the input and each retrieved image; encourage the relevance network to assign higher weights to retrieved images with matching concepts; add a cross-image concept consistency loss during training.
- 3.2.2 Prediction-Level Concept Consistency (Caption Level): add a concept prediction head to the fused representation used for caption generation; predict the concepts that should be represented in the caption; compare with the ground-truth UMLS annotations of the input image; apply a concept consistency loss to preserve medically relevant information and reduce unsupported findings.

3.3 Joint Training: caption generation loss + cross-image concept consistency loss + prediction-level concept consistency loss. Keep BiomedCLIP and GPT-2 frozen while training the retrieval relevance network, feature fusion module, mapper, and concept prediction heads.

"Go for 1, 2 and 3.3 (if you want to reduce losses, if they feel redundant then use 3.1 or 3.2)"

| Experiment | Retrieval | Fusion | Training losses |
|---|---|---|---|
| Existing B1 | None | None | Caption |
| 1 | Visual top-3 | Weighted average | Caption |
| 2 | Visual + medical concepts | Attention | Caption |
| 3 | Visual + medical concepts | Attention | Caption + 2 consistency losses |

## Our status vs this plan (2026-11-24)
- Exp 1 = done as specified (exp1 img_avg). Extra: control + cap_prompt (SmallCap-style), which won.
- Exp 2a (concept predictor, trained separately on train UMLS) = done (v2: ASL + zero-shot, top-3).
- exp2c_full (attention over retrieved CAPTIONS + predicted concepts, built on cap_prompt) = our EXTENSION, not the prof's Exp 2.
- Prof's Exp 2 (top-20 visual candidates, relevance network, weighted image-embedding fusion, built on B1) and Exp 3 (+3.2.1 and 3.2.2 losses): to be written.
