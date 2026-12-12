"""Draws the README charts in results/figures/ from our prediction CSVs and the Zenodo concept CSV."""
import csv, os
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = os.environ.get("PROJECT_DIR", "..")   # folder holding the prediction CSVs and rocov2_concepts/
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#b5b5b5", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "figure.facecolor": "white"})

# ---------- 1. model comparison, one panel per metric ----------
models = [("Official baseline (reported)", 0.626, 0.235, 0.203, 0.177),
          ("Official baseline (our re-run)", 0.615, 0.229, 0.204, 0.163),
          ("ClipCap (CLIP)", 0.603, 0.228, 0.177, 0.146),
          ("B1 (BiomedCLIP)", 0.618, 0.253, 0.236, 0.147),
          ("Exp 1b (caption prompt)", 0.627, 0.250, 0.245, 0.169),
          ("Exp 2 (gated fusion)", 0.622, 0.257, 0.254, 0.152),
          ("Final (1b + 4 GPT-2 blocks)", 0.627, 0.258, 0.260, 0.191)]
metrics = ["BERTScore", "ROUGE-1", "CIDEr", "BLEU-1"]
lims = [(0.59, 0.635), (0.20, 0.27), (0.15, 0.275), (0.13, 0.20)]
fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), sharey=True)
y = np.arange(len(models))[::-1]
for k, ax in enumerate(axes):
    vals = [m[k + 1] for m in models]
    for yi, (m, v) in zip(y, zip(models, vals)):
        c = BLUE if m[0].startswith("Final") else (INK2 if m[0].startswith("Official baseline (reported)") else GRAY)
        ax.hlines(yi, lims[k][0], v, color=GRID, lw=2, zorder=1)
        ax.scatter(v, yi, s=70, color=c, zorder=3, edgecolor="white", linewidth=2)
        ax.text(v + (lims[k][1] - lims[k][0]) * 0.03, yi, f"{v:.3f}", va="center", fontsize=9,
                color=INK if m[0].startswith("Final") else INK2,
                fontweight="bold" if m[0].startswith("Final") else "normal")
    ref = models[0][k + 1]
    ax.axvline(ref, color=INK2, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.set_xlim(*lims[k]); ax.set_title(metrics[k], color=INK, fontsize=12, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
axes[0].set_yticks(y); axes[0].set_yticklabels([m[0] for m in models])
for lab in axes[0].get_yticklabels():
    if lab.get_text().startswith("Final"): lab.set_color(BLUE); lab.set_fontweight("bold")
fig.suptitle("Final model beats the official 2.8B baseline on all four metrics", x=0.01, ha="left",
             fontsize=14, color=INK, y=1.02)
fig.text(0.01, -0.03, "ROCOv2 test set, 9,927 images. Dashed line = official baseline (reported). Higher is better.",
         color=INK2, fontsize=9)
fig.savefig(f"{OUT}/model_comparison.png"); plt.close(fig)

# ---------- 2. trained parameters vs BERTScore ----------
pts = [("Official baseline\n(reported)", 2.8e9, 0.626, INK2), ("Official re-run", 3.52e9, 0.615, GRAY),
       ("ClipCap", 42e6, 0.603, GRAY), ("B1", 42e6, 0.618, GRAY), ("Exp 1b", 42e6, 0.627, GRAY),
       ("Exp 2", 42e6, 0.622, GRAY), ("Final", 70e6, 0.627, BLUE)]
fig, ax = plt.subplots(figsize=(8, 4.5))
off = {"ClipCap": (8, -4), "B1": (8, -4), "Exp 1b": (-50, 6), "Exp 2": (8, -4), "Final": (8, 4),
       "Official re-run": (-100, -4), "Official baseline\n(reported)": (-118, -10)}
for n, x, v, c in pts:
    ax.scatter(x, v, s=80, color=c, edgecolor="white", linewidth=2, zorder=3)
    ax.annotate(n, (x, v), xytext=off[n], textcoords="offset points", fontsize=9,
                color=BLUE if n == "Final" else INK2, fontweight="bold" if n == "Final" else "normal")
ax.set_xscale("log"); ax.set_xlim(2e7, 8e9); ax.set_ylim(0.598, 0.632)
ax.set_xlabel("Trained parameters (log scale)"); ax.set_ylabel("BERTScore F1")
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("Same BERTScore with ~40× fewer trained parameters", loc="left", color=INK, fontsize=13)
fig.savefig(f"{OUT}/params_vs_bertscore.png"); plt.close(fig)

# ---------- 3. caption length: references vs ours ----------
R = list(csv.DictReader(open(f"{P}/gpt2ft_results/gpt2ft/unfreeze4/test_predictions.csv")))
ref = np.array([len(r["ground_truth"].split()) for r in R]); gen = np.array([len(r["generated"].split()) for r in R])
bins = np.arange(0, 62, 2)
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.hist(np.clip(gen, 0, 60), bins=bins, color=BLUE, alpha=0.85, label="Our final model", edgecolor="white", linewidth=2)
ax.hist(np.clip(ref, 0, 60), bins=bins, histtype="step", color=ORANGE, linewidth=2.2, label="Reference captions")
ax.set_ylim(0, 1300)
for arr, c, name, yy in [(gen, BLUE, "ours", 1230), (ref, ORANGE, "reference", 1110)]:
    md = np.median(arr); ax.vlines(md, 0, yy - 40, color=c, lw=1.5, ls=(0, (3, 2)))
    ax.text(md, yy, f"median {md:.0f} words ({name})", color=INK, fontsize=9, ha="left" if name == "reference" else "right")
ax.set_xlabel("Words per caption (values above 60 shown at 60)"); ax.set_ylabel("Test captions")
ax.legend(frameon=False, labelcolor=INK2); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("Our captions are shorter: specific details are left out", loc="left", color=INK, fontsize=13)
fig.savefig(f"{OUT}/caption_length.png"); plt.close(fig)

# ---------- 4. concept long tail ----------
rows = list(csv.reader(open(f"{P}/rocov2_concepts/train_concepts.csv")))[1:]
df = Counter(c for r in rows for c in set(x for x in r[1].split(";") if x.strip()))
freq = np.array(sorted(df.values(), reverse=True)); rank = np.arange(1, len(freq) + 1)
rare = freq <= 50; first = int(np.argmax(rare))
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.fill_between(rank[:first + 1], freq[:first + 1], 0.8, color=GRAY, alpha=0.6, linewidth=0)
ax.fill_between(rank[first:], freq[first:], 0.8, color=BLUE, alpha=0.8, linewidth=0)
ax.set_yscale("log"); ax.set_ylim(0.8, 3e4); ax.set_xlim(1, len(freq))
ax.axhline(50, color=INK2, lw=1, ls=(0, (3, 3)))
ax.text(len(freq) * 0.98, 62, "rare cut-off: ≤ 50 training images", ha="right", fontsize=9, color=INK2)
ax.text(first * 0.45, 3, f"{first} common\nconcepts\n86% of labels", ha="center", fontsize=9, color=INK)
ax.text(first + (len(freq) - first) / 2, 3, f"{rare.sum()} rare concepts (78%)\nonly 14% of labels",
        ha="center", fontsize=9, color="white", fontweight="bold")
ax.set_xlabel("Concepts, sorted by frequency"); ax.set_ylabel("Training images (log scale)")
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title("UMLS concepts are long-tailed", loc="left", color=INK, fontsize=13)
fig.savefig(f"{OUT}/concept_long_tail.png"); plt.close(fig)
print("done", os.listdir(OUT))
