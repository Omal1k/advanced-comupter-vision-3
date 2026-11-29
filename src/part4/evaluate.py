from __future__ import annotations

import contextlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from vlm.data import load_flickr30k_karpathy
from vlm.evaluate import evaluate_split
from vlm.metrics import (bleu4, bootstrap_ci_by_group, caption_metrics, grid_to_box, grounding_metrics, parse_box,
                         parse_stats)

from .data import SCENE_PROMPT, eval_loader, find_prompt

GREEN, RED = (0, 220, 0), (255, 40, 40)


def amp(model):
    device = next(model.parameters()).device
    if device.type != "cuda":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.autocast("cuda", dtype=dtype)


@torch.no_grad()
def generate_batch(model, pv, prompts: list[str], max_new_tokens: int) -> list[str]:
    feats = model.encode_images(pv)
    b = model.collate([model.encode_example(p, None) for p in prompts], side="left")
    return model.generate(b, feats=feats, max_new_tokens=max_new_tokens)


def generate_all(model, examples: list, max_new_tokens: int, batch_size: int, num_workers: int) -> list[str]:
    out = [None] * len(examples)
    with amp(model):
        for pv, idx in eval_loader(model, examples, batch_size, num_workers):
            texts = generate_batch(model, pv, [examples[j]["prompt"] for j in idx], max_new_tokens)
            for j, t in zip(idx, texts):
                out[j] = t
    return out


def score_find(examples: list, texts: list[str]) -> tuple[dict, list[dict]]:
    parsed = [parse_box(t) for t in texts]
    pred = [grid_to_box(p.box, e["width"], e["height"]) if p.ok else None for p, e in zip(parsed, examples)]
    g = grounding_metrics(pred, [e["box"] for e in examples], valid=[p.ok for p in parsed])
    ci = bootstrap_ci_by_group(g["hit"].astype(float), [e["image_id"] for e in examples])
    metrics = {"acc50": g["acc@0.5"], "acc50_lo": ci["lo"], "acc50_hi": ci["hi"], "miou": g["mean_iou"],
               **parse_stats(parsed)}
    records = [{"image_id": e["image_id"], "ann_id": e["ann_id"], "phrase": e.get("phrase"), "text": t,
                "box_gt": e["box"], "box_pred": b, "iou": float(i), "hit": bool(h), "reason": p.reason,
                "swapped": p.swapped, "extra_text": p.extra_text, "path": e["path"]}
               for e, t, b, i, h, p in zip(examples, texts, pred, g["iou"], g["hit"], parsed)]
    return metrics, records


def score_describe(examples: list, texts: list[str]) -> tuple[dict, list[dict]]:
    records = [{"image_id": e["image_id"], "ann_id": e["ann_id"], "box_gt": e["box"], "width": e["width"],
                "height": e["height"], "refs": e["answers"], "text": t, "path": e["path"]}
               for e, t in zip(examples, texts)]
    return {"bleu4": bleu4(texts, [e["answers"] for e in examples]), "n": len(texts)}, records


def score_scene(examples: list, texts: list[str]) -> tuple[dict, list[dict]]:
    cm = caption_metrics(texts, [e["answers"] for e in examples])
    per = cm.pop("cider_per_example")
    records = [{"image_id": e["image_id"], "refs": e["answers"], "text": t, "cider": float(c), "path": e["path"]}
               for e, t, c in zip(examples, texts, per)]
    return cm, records


def finder_examples(describe_records: list[dict]) -> list[dict]:
    return [{"path": r["path"], "image_id": r["image_id"], "ann_id": r["ann_id"], "box": r["box_gt"],
             "width": r["width"], "height": r["height"], "phrase": r["text"], "prompt": find_prompt(r["text"])}
            for r in describe_records]


def draw(path: str, boxes) -> Image.Image:
    img = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(img)
    for box, color in boxes:
        if box is not None:
            d.rectangle([float(v) for v in box], outline=color, width=max(2, img.width // 150))
    img.thumbnail((512, 512))
    return img


def log_examples(logger, prefix: str, find_recs, describe_recs, scene_recs, n: int, step=None):
    if not hasattr(logger, "log_image"):
        return
    logger.log_image(f"{prefix}/find", step=step,
                     images=[draw(r["path"], [(r["box_gt"], GREEN), (r["box_pred"], RED)]) for r in find_recs[:n]],
                     caption=[f'"{r["phrase"]}" -> {r["text"]} (IoU {r["iou"]:.2f})' for r in find_recs[:n]])
    logger.log_image(f"{prefix}/describe", step=step,
                     images=[draw(r["path"], [(r["box_gt"], GREEN)]) for r in describe_recs[:n]],
                     caption=[f'pred: {r["text"]} | ref: {r["refs"][0]}' for r in describe_recs[:n]])
    logger.log_image(f"{prefix}/scene", step=step, images=[draw(r["path"], []) for r in scene_recs[:n]],
                     caption=[f'pred: {r["text"]} | ref: {r["refs"][0]}' for r in scene_recs[:n]])


def write_jsonl(path: Path, records: list[dict]):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps({k: v for k, v in r.items() if k != "path"}) + "\n")


def evaluate_run(model, split: dict, cfg: dict, out: Path, split_name: str = "val") -> tuple[dict, dict]:
    ec = cfg["eval"]
    bs, nw, mx = ec["batch_size"], cfg["train"]["num_workers"], ec["max_new_tokens"]
    lim = ec.get("max_examples") or None
    model.eval()
    metrics, records = {}, {}
    for task, score in (("find", score_find), ("describe", score_describe), ("scene", score_scene)):
        examples = split[task][:lim]
        texts = generate_all(model, examples, mx[task], bs, nw)
        metrics[task], records[task] = score(examples, texts)
        write_jsonl(out / f"preds_{task}_{split_name}.jsonl", records[task])
        print(task, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics[task].items()}),
              flush=True)
    if ec.get("forgetting_splits"):
        flickr = load_flickr30k_karpathy(cfg["data"]["flickr_json"], cfg["data"]["images_dir"])
        metrics["flickr"] = {}
        for s in ec["forgetting_splits"]:
            with amp(model):
                m, preds = evaluate_split(model, flickr[s][:lim], SCENE_PROMPT, batch_size=32, num_workers=nw)
            metrics["flickr"][s] = m
            write_jsonl(out / f"preds_flickr_{s}.jsonl", preds)
            print("flickr", s, json.dumps({k: round(v, 4) for k, v in m.items() if isinstance(v, float)}), flush=True)
    return metrics, records
