"""Evaluate an aligned VLM on Flickr30k captions.

    python -m vlm.evaluate --run-dir results/part2/p2_baseline --splits val test

For every split: caption-token loss with the true image and under the visual-gap conditions (another image,
permuted image tokens, zero image, no image), greedy captions -> BLEU-4 / CIDEr-D (true image, another image,
no image). Text-only drift (KL) of the LM when it was trained. Writes metrics_<split>.json and preds_<split>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import load_config, resolve_data_paths
from .data import load_flickr30k_karpathy
from .metrics import caption_metrics
from .model import VLM
from .train import make_loader

LOSS_CONDITIONS = ["true", "other", "permute", "zeros", "none"]
GEN_CONDITIONS = ["true", "other", "none"]

FALLBACK_PROMPTS = [
    "What is the capital of France?", "Write a haiku about autumn.", "Explain what a neural network is.",
    "Give three tips for staying healthy.", "Translate 'good morning' into Spanish.",
    "What is 17 times 23?", "Summarize the plot of Romeo and Juliet in two sentences.",
    "Write a Python function that reverses a string.", "Why is the sky blue?", "Name five fruits.",
    "How do I boil an egg?", "What is photosynthesis?", "Suggest a name for a pet cat.",
    "Describe the water cycle.", "What are the benefits of reading books?", "Who wrote Hamlet?",
]


def text_prompts(n: int = 200) -> list[str]:
    """Instruction prompts without input from Alpaca (fallback: a small fixed list)."""
    try:
        from datasets import load_dataset

        ds = load_dataset("tatsu-lab/alpaca", split="train")
        ps = [r["instruction"] for r in ds if not r["input"]]
        rng = np.random.default_rng(0)
        return [ps[i] for i in rng.choice(len(ps), size=n, replace=False)]
    except Exception as e:  # no internet
        print("alpaca unavailable, using fallback prompts:", e)
        return FALLBACK_PROMPTS


def load_model(run_dir, device=None) -> tuple[VLM, dict]:
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.yaml")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = VLM(cfg["model"]).setup_device(device)
    model.load_trainable(torch.load(run_dir / "trainable.pt", map_location="cpu"))
    model.eval()
    return model, cfg


@torch.no_grad()
def evaluate_batch(model, pv, idx, items: list[dict], prompt: str, zero_feats, sums: dict,
                   max_new_tokens: int = 40, gen_conditions=GEN_CONDITIONS) -> tuple[list[dict], int]:
    """One batch of images: per-example losses under every visual-gap condition and greedy captions.
    Adds the summed token losses to `sums` in place; returns the per-example records and the token count."""
    assert len(idx) > 1, "'another image' needs at least 2 images per batch"
    feats = model.encode_images(pv)
    zf = zero_feats.expand(len(idx), -1, -1)
    ex_loss = {c: np.zeros(len(idx)) for c in LOSS_CONDITIONS}
    ex_tok = np.zeros(len(idx))
    cnt = 0
    for c in range(5):
        caps = [items[i]["captions"][c] for i, _ in idx]
        b = model.collate([model.encode_example(prompt, t) for t in caps])
        b0 = model.collate([model.encode_example(prompt, t, with_image=False) for t in caps])
        for cond in LOSS_CONDITIONS:
            if cond == "none":
                s, k = model(b0, reduction="per_example")
            elif cond == "zeros":
                s, k = model(b, feats=zf, reduction="per_example")
            else:
                s, k = model(b, feats=feats, corruption=None if cond == "true" else cond,
                             reduction="per_example")
            ex_loss[cond] += s.cpu().numpy()
            sums[cond] += s.sum().item()
        ex_tok += k.cpu().numpy()
        cnt += int(k.sum())
    gen = {}
    g = model.collate([model.encode_example(prompt, None) for _ in idx], side="left")
    g0 = model.collate([model.encode_example(prompt, None, with_image=False) for _ in idx], side="left")
    for cond in gen_conditions:
        if cond == "none":
            gen[cond] = model.generate(g0, max_new_tokens=max_new_tokens)
        else:
            gen[cond] = model.generate(g, feats=feats, corruption=None if cond == "true" else cond,
                                       max_new_tokens=max_new_tokens)
    preds = []
    for j, (i, _) in enumerate(idx):
        rec = {"image_id": items[i]["image_id"], "refs": items[i]["captions"]}
        rec.update({f"pred_{c}": gen[c][j] for c in gen_conditions})
        rec.update({f"loss_{c}": float(ex_loss[c][j] / ex_tok[j]) for c in LOSS_CONDITIONS})
        preds.append(rec)
    return preds, cnt


def summarize(preds: list[dict], sums: dict, cnt: int, gen_conditions=GEN_CONDITIONS) -> dict:
    """Split-level metrics: caption-token loss per condition, visual gaps, BLEU/CIDEr-D of the generated captions
    (also adds the per-example CIDEr-D to every record)."""
    refs = [p["refs"] for p in preds]
    m = {"n_images": len(preds), "n_caption_tokens": cnt}
    for cond in LOSS_CONDITIONS:
        m[f"loss_{cond}"] = sums[cond] / cnt
    for cond in LOSS_CONDITIONS[1:]:
        m[f"gap_{cond}"] = m[f"loss_{cond}"] - m["loss_true"]
    for cond in gen_conditions:
        cm = caption_metrics([p[f"pred_{cond}"] for p in preds], refs)
        per = cm.pop("cider_per_example")
        for j, p in enumerate(preds):
            p[f"cider_{cond}"] = float(per[j])
        m.update({f"{k}_{cond}": v for k, v in cm.items()})
    return m


@torch.no_grad()
def evaluate_split(model: VLM, items: list[dict], prompt: str, batch_size: int = 32, num_workers: int = 2,
                   max_new_tokens: int = 40, gen_conditions=GEN_CONDITIONS) -> tuple[dict, list[dict]]:
    rows = np.array([(i, 0) for i in range(len(items))])
    loader = make_loader(items, rows, model.image_size, batch_size, num_workers)
    zero_feats = model.encode_images(torch.zeros(1, 3, model.image_size, model.image_size))
    sums = {c: 0.0 for c in LOSS_CONDITIONS}
    cnt = 0
    preds = []
    for pv, idx in loader:
        p, k = evaluate_batch(model, pv, idx, items, prompt, zero_feats, sums, max_new_tokens, gen_conditions)
        preds += p
        cnt += k
    return summarize(preds, sums, cnt, gen_conditions), preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-text-prompts", type=int, default=200)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    model, cfg = load_model(run_dir)
    cfg = resolve_data_paths(cfg)
    data = load_flickr30k_karpathy(cfg["data"]["flickr_json"], cfg["data"]["images_dir"])
    for split in args.splits:
        items = data[split][: args.max_images] if args.max_images else data[split]
        t0 = time.time()
        m, preds = evaluate_split(model, items, cfg["data"]["prompt"], batch_size=args.batch_size,
                                  num_workers=cfg["train"].get("num_workers", 2))
        m["eval_minutes"] = (time.time() - t0) / 60
        with open(run_dir / f"metrics_{split}.json", "w") as f:
            json.dump(m, f, indent=2)
        with open(run_dir / f"preds_{split}.jsonl", "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
        print(split, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}), flush=True)
    kl = model.text_kl(text_prompts(args.n_text_prompts))
    with open(run_dir / "text_kl.json", "w") as f:
        json.dump(kl, f, indent=2)
    print("text_kl", json.dumps({k: v for k, v in kl.items() if k != "examples"}), flush=True)


if __name__ == "__main__":
    main()
