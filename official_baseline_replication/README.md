# Replication of the official ROCOv2 caption baseline

Paper: Rückert et al., *ROCOv2*, Scientific Data 11:688 (2024), "Caption Prediction" + Tables 2-3.
Model: ViT-base (ImageNet-21k) encoder + BioMedLM 2.7B decoder (HF VisionEncoderDecoder),
2 epochs, batch 2, grad accumulation 2, max 128 tokens, Adafactor, fp16.
Target on the ROCOv2 test split (9,927 images): BERTScore 0.6264, ROUGE 0.2352, BLEU 0.1772,
METEOR 0.0821, CIDEr 0.2026.

Not stated in the paper (our assumptions): learning rate 5e-5 (HF default, linear decay),
EOS appended to captions, greedy decoding with max 128 new tokens.
Scoring follows the ImageCLEFmedical 2023 description (lower-case, links removed, numbers ->
"number", punctuation removed; BERTScore = microsoft/deberta-xlarge-mnli F1). The official
script was participant-only, so small differences are possible.

## Run order (from inside this folder on the HPC)
1. edit `WORK=` in config.sh (scratch folder, ~150 GB free)
2. `bash 00_check.sh`                 -> GPU + internet test job
3. `bash 01_setup_env.sh`  (or `sbatch 01_setup_env.sh`)
4. `sbatch 02_download.sbatch`        -> dataset + models, once
5. `sbatch 03_train.sbatch`           -> training (resumes automatically if resubmitted)
6. `sbatch 04_predict_eval.sbatch`    -> test captions + scores

If training runs out of GPU memory: `EXTRA_ARGS="--grad_checkpointing" sbatch 03_train.sbatch`
If the loss becomes NaN in fp16:     `EXTRA_ARGS="--precision bf16" sbatch 03_train.sbatch`
Check progress: `squeue -u $USER` and `tail -f train_<jobid>.out`
