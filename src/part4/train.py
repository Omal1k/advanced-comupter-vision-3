from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.loggers import CSVLogger

from part3.evaluate import make_logger, precision, scalars
from vlm.config import load_config, resolve_data_paths, save_config

from .backbones import build, load_trainable, param_report
from .data import load_tasks, schedule, train_loader, val_subset
from .evaluate import evaluate_run, log_examples
from .module import TaskModule

SMOKE = ["train.num_examples=256", "train.n_evals=2", "eval.val_images=4", "eval.val_objects=8",
         "eval.max_examples=64"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="cache/part4_tasks.json")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, (SMOKE if args.smoke else []) + args.set)
    if cfg["eval"].get("forgetting_splits"):
        cfg = resolve_data_paths(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")
    L.seed_everything(cfg["seed"])
    tc, ec = cfg["train"], cfg["eval"]

    tasks = load_tasks(args.tasks)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = build(cfg["model"]).setup_device(device)
    rows = schedule({t: len(v) for t, v in tasks["train"].items()}, tc["tasks"], tc["batch_size"],
                    tc["num_examples"], tc["n_evals"], cfg["data_seed"])
    n_steps = len(rows) // tc["batch_size"]
    val_sets = val_subset(tasks["val"], ec["val_images"], ec["val_objects"])
    print(json.dumps({"params": param_report(backbone), "examples": len(rows), "steps": n_steps,
                      "val_subset": {t: len(v) for t, v in val_sets.items()}}), flush=True)

    loggers = [CSVLogger(str(out), name="", version="")]
    wandb = make_logger(cfg, out, enabled=not args.no_wandb)
    if wandb:
        loggers.append(wandb)
    module = TaskModule(backbone, cfg, val_sets, out)
    trainer = L.Trainer(accelerator="gpu" if device == "cuda" else "cpu", devices=1, precision=precision(), max_epochs=1, logger=loggers,
                        gradient_clip_val=tc["grad_clip"], val_check_interval=n_steps // tc["n_evals"],
                        num_sanity_val_steps=0, enable_checkpointing=False, log_every_n_steps=10,
                        enable_progress_bar=sys.stdout.isatty())
    t0 = time.time()
    trainer.fit(module, train_dataloaders=train_loader(tasks["train"], rows, backbone.image_size,
                                                       tc["batch_size"], tc["num_workers"]))
    summary = {"examples": len(rows), "steps": n_steps, "batch_size": tc["batch_size"],
               "train_gpu_minutes": (time.time() - t0 - module.val_seconds) / 60,
               "wall_minutes": (time.time() - t0) / 60, "best_step": module.best_step,
               "best_val_subset_acc50": module.best_acc, "params": param_report(backbone),
               "device": torch.cuda.get_device_name(0) if device == "cuda" else device}
    print(json.dumps(summary), flush=True)

    load_trainable(backbone, torch.load(out / "trainable.pt", map_location="cpu"))
    backbone.setup_device(device)
    metrics, records = evaluate_run(backbone, tasks["val"], cfg, out)
    metrics["train"] = summary
    (out / "metrics_val.json").write_text(json.dumps(metrics, indent=2))
    if wandb:
        flat = scalars(summary, "train") | {k: v for t in ("find", "describe", "scene")
                                            for k, v in scalars(metrics[t], f"final_val/{t}").items()}
        for s, m in metrics.get("flickr", {}).items():
            flat |= scalars(m, f"final_flickr_{s}")
        wandb.experiment.summary.update(flat)
        log_examples(wandb, "final_val", records["find"], records["describe"], records["scene"],
                     ec["n_log_images"])
        wandb.experiment.finish()


if __name__ == "__main__":
    main()
