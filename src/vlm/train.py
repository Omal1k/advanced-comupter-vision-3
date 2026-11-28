"""Align a VLM on Flickr30k captions: train the connector (and optionally LoRA on the LM) from a config.

    python -m vlm.train --config configs/p2_baseline.yaml --out results/part2/p2_baseline [--set train.lr=1e-3]

Writes to --out: config.yaml (resolved), train_log.csv, val_log.csv, trainable.pt, summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import load_config, resolve_data_paths, save_config
from .data import caption_example_schedule, load_flickr30k_karpathy, load_image, to_pixel_values
from .model import VLM

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class ImageSchedule(Dataset):
    """Yields (pixel_values, row) for a list of (image index, caption index) rows; text is tokenised in the main
    process so that workers only decode images."""

    def __init__(self, items, rows, image_size):
        self.items, self.rows, self.size = items, rows, image_size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img_idx, cap_idx = (int(v) for v in self.rows[i])
        return to_pixel_values(load_image(self.items[img_idx]["path"], self.size)), img_idx, cap_idx


def collate_images(batch):
    return torch.stack([b[0] for b in batch]), [(b[1], b[2]) for b in batch]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(items, rows, image_size, batch_size, num_workers, shuffle=False):
    return DataLoader(ImageSchedule(items, rows, image_size), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, collate_fn=collate_images, pin_memory=torch.cuda.is_available(),
                      persistent_workers=num_workers > 0, prefetch_factor=4 if num_workers > 0 else None)


@torch.no_grad()
def caption_loss(model, loader, items, prompt) -> float:
    """Mean cross-entropy per caption token (teacher forcing, true image)."""
    model.eval()
    tot, n = 0.0, 0
    for pv, rows in loader:
        b = model.collate([model.encode_example(prompt, items[i]["captions"][c]) for i, c in rows])
        s, k = model(b, pixel_values=pv, reduction="per_example")
        tot += s.sum().item()
        n += int(k.sum())
    model.train()
    return tot / max(n, 1)


def lr_lambda(warmup, total, min_ratio):
    def f(step):
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        t = (step - warmup) / max(total - warmup, 1)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
    return f


def train(cfg: dict, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = resolve_data_paths(cfg)
    save_config(cfg, out / "config.yaml")
    tc, dc = cfg["train"], cfg["data"]
    seed_all(cfg.get("seed", 0))
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = cfg.get("device", device)

    data = load_flickr30k_karpathy(dc["flickr_json"], dc["images_dir"])
    train_items, val_items = data["train"], data["val"]
    if dc.get("max_train_images"):
        train_items = train_items[: dc["max_train_images"]]
    rows = caption_example_schedule(len(train_items), tc["num_examples"], seed=cfg.get("data_seed", 0))
    val_rows = np.array([(i, 0) for i in range(min(len(val_items), tc.get("val_images", 1014)))])

    model = VLM(cfg["model"]).setup_device(device)
    prompt = dc["prompt"]
    report = model.param_report()
    print(json.dumps(report), flush=True)

    groups = [{"params": [p for n, p in model.trainable_parameters() if "lora_" not in n],
               "lr": tc["lr"], "weight_decay": tc.get("weight_decay", 0.0)}]
    lora_params = [p for n, p in model.trainable_parameters() if "lora_" in n]
    if lora_params:
        groups.append({"params": lora_params, "lr": tc.get("lr_lora", 2e-4), "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)
    bs = tc["batch_size"]
    total_steps = math.ceil(len(rows) / bs)
    warmup = int(tc.get("warmup_ratio", 0.03) * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(warmup, total_steps, tc.get("min_lr_ratio", 0.1)))
    use_scaler = model.amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    loader = make_loader(train_items, rows, model.image_size, bs, tc.get("num_workers", 2))
    val_loader = make_loader(val_items, val_rows, model.image_size, tc.get("eval_batch_size", 64),
                             tc.get("num_workers", 2))
    eval_every = tc.get("eval_every", 0)
    log_every = tc.get("log_every", 20)

    f_train = open(out / "train_log.csv", "w", newline="")
    w_train = csv.writer(f_train)
    w_train.writerow(["step", "examples", "loss", "lr", "elapsed_min"])
    f_val = open(out / "val_log.csv", "w", newline="")
    w_val = csv.writer(f_val)
    w_val.writerow(["step", "examples", "val_loss", "elapsed_min"])

    model.train()
    t0 = time.time()
    seen, run_loss, n_loss = 0, 0.0, 0
    v0 = caption_loss(model, val_loader, val_items, prompt) if tc.get("eval_at_start", True) else float("nan")
    w_val.writerow([0, 0, v0, 0.0])
    f_val.flush()
    print(f"step 0 val_loss {v0:.4f}", flush=True)
    t_train = time.time()  # GPU-minutes of training exclude the evaluation passes
    eval_time = 0.0
    for step, (pv, idx) in enumerate(loader, start=1):
        batch = model.collate([model.encode_example(prompt, train_items[i]["captions"][c]) for i, c in idx])
        loss = model(batch, pixel_values=pv.to(model.device_, non_blocking=True))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], tc.get("grad_clip", 1.0))
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        seen += len(idx)
        run_loss += loss.item()
        n_loss += 1
        if step % log_every == 0 or step == total_steps:
            el = (time.time() - t0) / 60
            w_train.writerow([step, seen, run_loss / n_loss, sched.get_last_lr()[0], el])
            f_train.flush()
            print(f"step {step}/{total_steps} ex {seen} loss {run_loss / n_loss:.4f} "
                  f"lr {sched.get_last_lr()[0]:.2e} {el:.1f} min", flush=True)
            run_loss, n_loss = 0.0, 0
        if (eval_every and step % eval_every == 0) or step == total_steps:
            te = time.time()
            v = caption_loss(model, val_loader, val_items, prompt)
            eval_time += time.time() - te
            w_val.writerow([step, seen, v, (time.time() - t0) / 60])
            f_val.flush()
            print(f"step {step} val_loss {v:.4f}", flush=True)
    train_min = (time.time() - t_train - eval_time) / 60
    torch.save(model.trainable_state_dict(), out / "trainable.pt")
    f_train.close()
    f_val.close()
    summary = {"run": out.name, "num_examples": int(seen), "steps": total_steps, "batch_size": bs,
               "train_gpu_minutes": train_min, "wall_minutes": (time.time() - t0) / 60,
               "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
               "amp_dtype": str(model.amp_dtype), "final_val_loss": v, "params": report}
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.lr=1e-3")
    args = ap.parse_args()
    print(json.dumps(train(load_config(args.config, args.set), args.out), indent=2))


if __name__ == "__main__":
    main()
