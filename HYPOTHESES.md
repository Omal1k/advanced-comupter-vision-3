# Hypotheses log

Every block: the hypothesis and the predicted outcome are written and committed **before** the results; the
"Result" part is added after the block (see `git log -p HYPOTHESES.md`).

---

## Block 1 — Metrics and blind baselines (Part 1)

> Honesty note: this block was written after a local CPU dry run of notebook 01 (to debug it), so these are not
> blind predictions; they are the expectations that motivated the design of the notebook.

- **H1.1** The best constant box fitted on train gives ≈10% Acc@0.5 on val (the assignment's number): RefCOCO boxes
  are large and concentrated in the middle band of the image, so one medium-size central box catches a tenth of them.
- **H1.2** Phrases of one image are strongly correlated (≈7 phrases per image, 3–4 per object, all hit or all miss
  together for a blind box), so the bootstrap-over-images 95% interval is **1.5–2.5× wider** than the naive binomial
  interval over phrases, while a bootstrap over phrases reproduces the binomial width.
- **H1.3** A text-only baseline (one constant box per spatial keyword: left/right/middle/top/bottom/other) beats the
  single constant box by a large, McNemar-significant margin (p < 0.01): ~47% of phrases contain *left/right*,
  which alone moves the box to one half of the image.

**Result** (Kaggle run of notebook 01, `results/part1/part1_results.json`).
- H1.1 ✔ — constant box (normalised `[0.068, 0.156, 0.685, 0.968]`, a large box covering the left-centre of the
  image): train 11.1%, **val 10.0%** Acc@0.5, mean IoU 0.227.
- H1.2 ✔ — bootstrap over images is **1.71×** (constant box) and **1.80×** (keyword boxes) wider than the Wilson
  interval (design effect ≈ 3); the bootstrap over phrases reproduces the binomial width (0.0112 vs 0.0113). 78% of
  val images have all their phrases hit or all miss with the constant box — that correlation is the cause.
- H1.3 ✔ — keyword boxes: **val 20.0%** (twice the constant box) with text only; McNemar 1429 vs 345 discordant
  phrases, p ≈ 1e-156; paired bootstrap difference +10.0 points [8.8, 11.2]. So "using the image" must be shown
  against ~20%, not only ~10%: the phrase alone is worth 10 points.
- Not predicted: RefCOCO has **no COCO-small objects at all** (min box 10.8k px², ≈3% of the image) — the objects were
  filtered by size when the dataset was built; "small" can only mean small relative to the image. With uniform
  32-px corner noise Acc@0.5 is 96% for boxes > 20% of the image but 36% for boxes < 5%.

---

## Block 2 — Alignment on Flickr30k: baseline vs my version (Part 2)

Setup (identical for all versions): frozen SigLIP 2-B/16-512, SmolLM2-360M-Instruct, 64 image tokens (pixel shuffle
k = 4), the same deterministic schedule of (image, caption) examples from the Flickr30k Karpathy train split, the same
number of examples, batch 32, AdamW, warm-up + cosine; the connector learning rate is selected on val by short runs.

- **Baseline:** pixel shuffle k = 4 + one linear layer (the nanoVLM connector), connector only.
- **My version:** pixel shuffle k = 4 + LayerNorm + 2-layer MLP (GELU, hidden 2048) **and LoRA (r = 16) on all
  linear layers of the LM**.
- **Ablation:** the same MLP connector without LoRA — to split the gain between the connector and LoRA.

Why I expect my version to be better:
1. A frozen LM can only be steered through 64 soft tokens: it must turn "image tokens + *Describe this image*" into
   the short Flickr caption style ("A man in a blue shirt is ...") with its weights untouched. LoRA lets the LM
   adapt both its attention to the image tokens and its output style; this should be the largest effect.
2. A non-linear projector maps the 12,288-d shuffled patch vectors into the LM embedding space better than one
   linear map (LLaVA-1.5 found MLP > linear); LayerNorm on the input also tames the large-norm SigLIP outliers and
   makes the higher learning rate stable.
3. The number of image tokens and therefore the LM cost per example stay the same (64), so the comparison is fair
   in examples and close in GPU-minutes.

Predictions (val, same budget):
- **H2.1** My version reaches a **lower caption-token loss** than the baseline by **0.15–0.30 nats**, BLEU-4 higher by
  **+1 to +3 points** and CIDEr-D higher by **+5 to +15 points**.
- **H2.2** Most of that gain comes from **LoRA**, not from the MLP: the MLP-only ablation is within **±0.05 nats** of
  the baseline loss.
- **H2.3** Both versions use the image: the "another image" gap is clearly positive (> 0.5 nats) for both and larger
  for my version; the "no image" gap is the largest; the "permuted image tokens" gap is small (< 0.15 nats), because
  captions depend little on the exact spatial arrangement; zero image ≈ another image.
- **H2.4** Text-only drift of my version is small but non-zero: KL(original ‖ LoRA) **< 0.1 nats per token** on 200
  Alpaca prompts; the greedy answers diverge more often than the KL suggests (long answers diverge after the first
  changed token). The baseline is exactly 0 (frozen LM).
- **H2.5** Per example, my version costs **20–35% more GPU time** (LoRA weight gradients + extra matmuls).
- **H2.6** Both captioners stay below human agreement in CIDEr (human leave-one-out on Flickr30k val ≈ 0.65), with
  CIDEr-D around **0.3–0.5** after ~60k examples, and clearly above the best constant caption (CIDEr ≈ 0.04).
- **H2.7** My version is the one chosen on val (rule fixed in advance: highest val CIDEr-D; ties within 1 point →
  lower val loss).

**Result.** _(filled in after the runs)_
