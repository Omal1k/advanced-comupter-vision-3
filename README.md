# Your own VLM — from a text-only LM to finding and describing objects (AI401, Assignment 3)

Status: **Parts 1 and 2 done** (metrics & baselines, building and aligning the VLM). Parts 3–6 are not part of this
submission yet.

| | |
|---|---|
| Image encoder | `google/siglip2-base-patch16-512` (frozen, 93.5M params, 32×32 patches of width 768) |
| Language model | `HuggingFaceTB/SmolLM2-360M-Instruct` (361.8M params, width 960) |
| Connectors | new, random init — baseline: pixel shuffle k=4 + linear (11.8M); mine: pixel shuffle k=4 + LayerNorm + MLP (27.2M) + LoRA r=16 (8.7M) |
| Image tokens | 64 (8×8 after pixel shuffle) |
| Precision | encoder fp16; LM + connector weights fp32 with fp16 autocast (T4 has no bf16) |
| Compute | Kaggle, 2× T4 (one run per GPU) |

## Repository

```
src/vlm/metrics.py     IoU, box parser, Acc@0.5 / mIoU / parse failures, bootstrap over images, binomial CI,
                       McNemar exact, BLEU-4 + CIDEr-D (re-implemented, checked against pycocoevalcap)
src/vlm/baselines.py   best constant box, keyword constant boxes, best constant caption
src/vlm/data.py        Flickr30k (Karpathy split), RefCOCO (UNC, HF mirror jxu124/refcoco), image preprocessing
src/vlm/model.py       VLM: frozen SigLIP 2 -> connector -> SmolLM2 (+LoRA); loss on answer tokens only,
                       greedy decoding with KV cache, visual-gap corruptions, text-only KL
src/vlm/train.py       python -m vlm.train --config configs/<run>.yaml --out results/part2/<run> [--set k=v ...]
src/vlm/evaluate.py    python -m vlm.evaluate --run-dir results/part2/<run> --splits val test
configs/               p2_baseline.yaml, p2_mine.yaml, p2_mlp_only.yaml (ablation)
tests/                 test_metrics.py (sanity checks of the metrics), test_model.py (tiny random VLM)
notebooks/             01_metrics_and_baselines.ipynb, 02_build_and_align_vlm.ipynb (executed on Kaggle);
notebooks/src/         their percent-format sources
tools/kaggle_nb.py     build notebooks, bundle the code of the commit, run on Kaggle, pull outputs
results/part1, part2/  metrics JSON/CSV, per-example predictions (JSONL), training logs, figures
HYPOTHESES.md          hypotheses committed before every block of experiments
```

Reproduce: `pytest -q tests`; Part 1 = notebook 01 (CPU, internet for the HF RefCOCO mirror); Part 2 = notebook 02
on 2×T4, or any single run with `python -m vlm.train --config configs/p2_mine.yaml --out results/part2/p2_mine
--set train.num_examples=<budget> train.lr=<lr>` followed by `python -m vlm.evaluate --run-dir ...`. Every run saves
its resolved config, logs, trainable weights (`trainable.pt`, not in git; the chosen Part 2 model's is in the release
`part2-checkpoint`, see below), metrics and per-example predictions.
Kaggle datasets: `eeshawn/flickr30k` (images), `shtvkumar/karpathy-splits` (Karpathy json for Flickr30k and COCO),
`jeffaudi/coco-2014-dataset-for-yolov3` (COCO 2014 instances, for counting same-category objects).

---

## Part 1 — Metrics and baselines (`notebooks/01_metrics_and_baselines.ipynb`)

### Data
| split | objects | phrases | images | person share |
|---|---|---|---|---|
| train | 42,404 | 120,624 | 16,994 | 0.50 |
| val | 3,811 | 10,834 | 1,500 | 0.51 |
| testA | 1,975 | 5,657 | 750 | 0.93 |
| testB | 1,810 | 5,095 | 750 | 0.00 |

No image is shared between splits. All RefCOCO images have 5 COCO captions (Karpathy `dataset_coco.json`, matched
by `cocoid`). 66% of val phrases contain a spatial word, 47% contain *left/right*; the median val object has 4 objects
of its category in the photo. **RefCOCO has no COCO-small objects**: the smallest box is ~11k px² (≈3% of the image),
so "small" below means small relative to the image.

### Metrics
* **Find:** the answer is parsed into a box on the 0–999 grid (`parse_box`): extra text, >4 numbers (first four
  used), swapped corners (re-ordered) and out-of-grid values (clipped) are repaired and counted; <4 numbers or a
  zero-area box is a parse failure = **miss with IoU 0**. Reported: Acc@0.5, mean IoU, parse-failure rate, rate of
  each repair case.
* **Describe the object:** the generated phrase goes to a fixed finder (the best find model); hit = IoU ≥ 0.5 with the
  described object; BLEU-4 against the reference phrases as a secondary metric.
* **Describe the scene:** corpus BLEU-4 and CIDEr-D against the 5 captions (equal to `pycocoevalcap` to 1e-6).
* **Sanity checks (unit tests, 11 passed):** perfect box → IoU 1/hit; Appendix-2 boxes (shift 10 px of a 100×50
  box → 0.818 hit; of a 20×20 box → 0.333 miss); swapped corners → repaired, IoU 1; unparseable answers → miss,
  IoU 0; grid round trip; McNemar of exercise 5 (p = 0.1435); bootstrap vs binomial on synthetic clustered data.

**Why 0.5.** PASCAL-VOC convention adopted by RefCOCO; it tolerates annotation noise at the box boundary and
separates *which instance* (a box on a neighbouring instance rarely reaches 0.5) from *how precisely* (a same-size
box may be shifted by up to a third of its width: (w−d)/(w+d) ≥ 0.5 ⇔ d ≤ w/3). **Small objects:** the tolerance is
relative, so the same pixel error costs much more on small boxes — a predictor with 32-px corner noise scores 96%
on boxes > 20% of the image and 36% on boxes < 5%.

### Blind baselines (val)
| baseline | Acc@0.5 | mean IoU | 95% CI, bootstrap over images | Wilson binomial |
|---|---|---|---|---|
| best constant box (fit on train; train acc 11.1%) | **10.0%** | 0.227 | [9.07, 11.01] | [9.47, 10.60] |
| constant box per spatial keyword (text only) | **20.0%** | 0.323 | [18.68, 21.39] | [19.29, 20.79] |
| fine-tuned model with zero image | Part 4 | | | |

The bootstrap over images is **1.7–1.8× wider** than the binomial interval (design effect ≈ 3): phrases of one image
are correlated (78% of images have all phrases hit or all missed by the constant box); the bootstrap over phrases
gives back the binomial width. McNemar keyword vs constant: 1,429 vs 345 discordant phrases, p ≈ 1e-156; the phrase
alone is worth +10 points, so a model "uses the image" only if it clearly beats 20%, not just 10%.

### Caption reference points
| dataset (val) | best constant caption | BLEU-4 | CIDEr-D | human leave-one-out BLEU-4 | CIDEr-D |
|---|---|---|---|---|---|
| Flickr30k | "A man in a gray t-shirt is sitting on a rock in front of a waterfall." | 0.092 | 0.041 | 0.186 | 0.650 |
| COCO captions of RefCOCO images | "A group of people sitting on top of a wooden bench." | 0.097 | 0.094 | 0.185 | 0.827 |
| RefCOCO phrases | "guy on the left" | 0.035 | 0.223 | 0.080 | 1.073 |

BLEU-4 rewards a generic sentence much more than CIDEr-D (common n-grams get low IDF), so captioners are judged on
both and against these blind numbers.

---

## Part 2 — Build and align the VLM (`notebooks/02_build_and_align_vlm.ipynb`)

### Model and interfaces
`pixels (B,3,512,512) → SigLIP 2 (B,1024,768) → pixel shuffle k=4 (B,64,12288) → connector (B,64,960)` → the 64
vectors replace 64 placeholder positions in the LM input embeddings. Prompt (SmolLM2 chat format, no system prompt):
`<|im_start|>user\n[64 image tokens]Describe this image in one sentence.<|im_end|>\n<|im_start|>assistant\n` →
caption + `<|im_end|>`; the loss is computed **only on the caption tokens and the closing `<|im_end|>`**.

| version | connector | trained | trainable params | connector LR (val-selected) |
|---|---|---|---|---|
| baseline | PS k=4 + Linear(12288→960, no bias) | connector | 11.8M | 3e-3 |
| ablation | PS k=4 + LayerNorm + MLP(12288→2048→960, GELU) | connector | 27.2M | 1e-3 |
| **mine** | same MLP | connector + LoRA r=16, α=32 on q,k,v,o,gate,up,down | 35.8M | 1e-3 (LoRA 2e-4) |

### Training protocol (same data, same budget)
* Flickr30k Karpathy train (29,000 images × 5 captions). A deterministic schedule shared by all versions: each pass
  visits every image once in a new order with a different caption.
* **Budget: 55,000 examples** (1,719 steps × batch 32) for every version. GPU-minutes on one T4 (training only, val
  passes excluded): baseline **34.6**, ablation **35.7**, mine **44.1** (LoRA costs +27.5% per example).
* AdamW (β = 0.9/0.95), 3% warm-up, cosine decay to 10%, grad-clip 1.0, fp16 autocast + GradScaler.
* **LR selection on val:** 200-step runs with connector LR ∈ {3e-4, 1e-3, 3e-3}, lowest val caption loss wins:

  | LR | 3e-4 | 1e-3 | 3e-3 |
  |---|---|---|---|
  | baseline val loss | 2.605 | 2.560 | **2.552** |
  | mine val loss | 2.538 | **2.537** | 2.586 |

![training curves](results/part2/figures/training_curves.png)

### Results
Caption-token loss (teacher forcing, all 5 captions), greedy captions (≤ 40 tokens) vs 5 references, visual gaps =
loss(condition) − loss(true image), text KL = KL(original LM ‖ trained LM) per token on 200 Alpaca prompts.

| split | version | loss | BLEU-4 | CIDEr-D | gap other img | gap permuted tokens | gap zero img | gap no img | text KL |
|---|---|---|---|---|---|---|---|---|---|
| val | baseline | 2.201 | 0.281 | 0.683 | 1.331 | 0.008 | 0.876 | 1.438 | 0 |
| val | ablation | 2.194 | 0.289 | 0.704 | 1.271 | 0.006 | 0.848 | 1.445 | 0 |
| val | **mine** | **2.099** | **0.297** | **0.731** | 1.317 | 0.002 | 0.897 | 0.732 | 0.273 |
| test | baseline | 2.188 | 0.284 | 0.701 | 1.364 | 0.008 | 0.896 | 1.453 | 0 |
| test | ablation | 2.179 | 0.281 | 0.694 | 1.299 | 0.006 | 0.874 | 1.462 | 0 |
| test | **mine** | **2.081** | **0.292** | **0.744** | 1.344 | 0.002 | 0.920 | 0.754 | 0.273 |

Reference points (Part 1, Flickr30k val): best constant caption BLEU-4 0.092 / CIDEr-D 0.041; human
leave-one-out 0.186 / 0.650.

**Paired comparison on the same val images** (bootstrap over images, 95% CI):

| A − B | Δ CIDEr-D | Δ loss | images with lower loss (A) |
|---|---|---|---|
| mine − baseline | **+0.048** [0.019, 0.077] | **−0.103** [−0.108, −0.098] | 89% |
| ablation − baseline (connector effect) | +0.021 [−0.005, 0.046] | −0.008 [−0.012, −0.004] | 52% |
| mine − ablation (LoRA effect) | +0.027 [0.001, 0.053] | −0.095 [−0.100, −0.091] | 91% |

![visual gaps](results/part2/figures/visual_gaps.png)

### What the numbers say
* **Connector vs training the LM.** Of the −0.103-nat loss gain of my version, **~7% comes from the MLP connector and
  ~93% from LoRA**; the connector alone gives a small, non-significant CIDEr gain (+2.1). With the same 64 tokens, a
  better projection of the same features adds little — what a frozen LM lacks is the ability to adapt to the task.
* **All versions use the image.** "Another image" raises the loss by ~1.3 nats/token for all three, and BLEU-4 with
  another image drops to ~0.06. That gap is *not* larger with LoRA, so LoRA does not make the model read the image
  better: it mostly improves the language side.
* **LoRA learned the caption prior.** Without an image the frozen LM writes "The image depicts a serene, natural
  landscape…" for every photo (BLEU-4 0), while the LoRA model writes a generic Flickr caption ("A man in a black
  shirt and jeans is standing in front of a white wall.", BLEU-4 0.106 ≈ the constant-caption baseline). That is why
  its "no image" gap halves — that gap measures the language prior as much as image use, so "another image" is the main test.
* **The order of the image tokens barely matters** (permutation gap ≤ 0.008): for captions the LM treats the 64
  tokens almost as a bag. Spatial tasks (Part 4) will need exactly the information this test shows is unused now.
* **Price of LoRA: forgetting.** KL 0.27 nats/token on text-only prompts, top-1 agreement 79%, identical greedy
  answers for 1% of prompts; answers become shorter and caption-like.
* **Above "human" CIDEr.** All versions exceed the leave-one-out human score: greedy captions are consensus sentences,
  and the human reference uses only 4 references.

### Choice on val
Rule fixed before the runs: highest val CIDEr-D (ties < 1 point → lower val loss). **Chosen: mine (PS + MLP + LoRA)**,
val CIDEr-D 0.731 vs 0.683 (test, used once: 0.744 vs 0.701). Its trainable weights (connector + LoRA, 144 MB) are
attached to the GitHub release [`part2-checkpoint`](https://github.com/Omal1k/advanced-comupter-vision-3/releases/tag/part2-checkpoint)
for the fine-tuning in Part 4:

```bash
wget -q -O results/part2/p2_mine/trainable.pt https://github.com/Omal1k/advanced-comupter-vision-3/releases/download/part2-checkpoint/p2_mine_trainable.pt
```

![examples](results/part2/figures/examples_val.png)

---

## AI tools disclosure

The code, notebooks and this report were produced with the help of an AI coding assistant (Claude Code), as required
to be disclosed by the course policy; the full transcript of the session should be attached to the submission.
