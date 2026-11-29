from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import torch
from lightning.pytorch.loggers import WandbLogger

from vlm.config import load_config, resolve_data_paths, save_config
from vlm.data import load_flickr30k_karpathy
from vlm.evaluate import text_prompts
from vlm.train import make_loader

from .clipscore import RefCLIPScorer
from .compare import build_tables, load_preds, refclip_table
from .ready_model import ReadyVLM


def make_logger(cfg: dict, out: Path, enabled: bool):
    if not enabled:
        return False
    if "WANDB_API_KEY" not in os.environ:
        try:
            from kaggle_secrets import UserSecretsClient

            os.environ["WANDB_API_KEY"] = UserSecretsClient().get_secret("WANDB_API_KEY")
        except Exception as e:
            print(f"WANDB_API_KEY not found ({e}): wandb runs OFFLINE", flush=True)
    return WandbLogger(project=cfg["wandb"]["project"], name=cfg["wandb"]["name"], save_dir=str(out),
                       offline=not os.environ.get("WANDB_API_KEY"), config=cfg)


def precision() -> str:
    if not torch.cuda.is_available():
        return "32-true"
    return "bf16-mixed" if torch.cuda.get_device_capability()[0] >= 8 else "16-mixed"


def scalars(d: dict, prefix: str) -> dict:
    return {f"{prefix}/{k}": v for k, v in d.items() if isinstance(v, (int, float))}


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    cfg = resolve_data_paths(load_config(args.config, args.set))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")
    mc, ec = cfg["model"], cfg["eval"]

    logger = make_logger(cfg, out, enabled=not args.no_wandb)
    trainer = L.Trainer(accelerator="auto", devices=1, precision=precision(), logger=logger,
                        enable_checkpointing=False)
    model = ReadyVLM(mc["repo_id"], mc["nanovlm_dir"], cfg["data"]["prompt"], ec["max_new_tokens"])
    data = load_flickr30k_karpathy(cfg["data"]["flickr_json"], cfg["data"]["images_dir"])

    info = {"params": model.param_report(), "preprocessing": model.check_preprocessing(data["val"][0]["path"])}
    write_json(out / "model_info.json", info)
    print(json.dumps(info), flush=True)
    pre = info["preprocessing"]
    assert pre["views"] == 1 and pre["image_tokens"] == model.n_image_tokens, pre
    if logger:
        logger.experiment.summary.update(scalars(info["params"], "params") |
                                         scalars(info["preprocessing"], "preprocessing"))

    for split in args.splits:
        items = data[split][: args.max_images] if args.max_images else data[split]
        loader = make_loader(items, np.array([(i, 0) for i in range(len(items))]), model.image_size,
                             ec["batch_size"], ec["num_workers"])
        model.split, model.items = split, items
        t0 = time.time()
        trainer.test(model, dataloaders=loader, verbose=False)
        m, preds = model.split_metrics, model.split_preds
        m["eval_minutes"] = (time.time() - t0) / 60
        write_json(out / f"metrics_{split}.json", m)
        with open(out / f"preds_{split}.jsonl", "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
        print(split, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}), flush=True)
        if logger:
            logger.experiment.summary.update(scalars(m, split))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    kl = model.text_kl(text_prompts(ec["n_text_prompts"]), mc["lm"], max_new_tokens=ec["text_max_new_tokens"])
    write_json(out / "text_kl.json", kl)
    print("text_kl", json.dumps({k: v for k, v in kl.items() if k != "examples"}), flush=True)
    if logger:
        logger.log_metrics(scalars(kl, "text_kl"))
        logger.experiment.summary.update(scalars(kl, "text_kl"))

    model.cpu()
    scorer = RefCLIPScorer(cfg["clipscore"]["model"], device, cfg["clipscore"]["batch_size"])
    refclip = pd.concat([refclip_table(scorer, load_preds(cfg["compare"]["part2_dir"], out, split),
                                       {it["image_id"]: it["path"] for it in data[split]}, split)
                         for split in args.splits], ignore_index=True)
    refclip.to_csv(out / "refclip_per_example.csv", index=False)
    means = refclip.groupby(["split", "version", "condition"])[["clip_s", "refclip_s"]].mean().reset_index()
    print(means.to_string(), flush=True)
    if logger:
        logger.experiment.summary.update({f"{r.split}/{r.version}/{m}_{r.condition}": getattr(r, m)
                                          for r in means.itertuples() for m in ("clip_s", "refclip_s")})
        logger.log_table("refclip", dataframe=means)

    if not args.max_images:
        main_table, paired = build_tables(cfg["compare"]["part2_dir"], out, args.splits, info["params"], refclip)
        main_table.to_csv(out.parent / "main_table.csv", index=False)
        paired.to_csv(out.parent / "paired.csv", index=False)
        print(main_table.to_string(), paired.to_string(), sep="\n\n", flush=True)
        if logger:
            logger.log_table("main_table", dataframe=main_table.astype(str))
            logger.log_table("paired", dataframe=paired)
    if logger:
        logger.experiment.finish()


if __name__ == "__main__":
    main()
