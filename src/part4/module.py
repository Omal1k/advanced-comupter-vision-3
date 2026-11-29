from __future__ import annotations

import time
from pathlib import Path

import lightning as L
import torch

from vlm.train import lr_lambda

from .backbones import trainable_state
from .data import eval_loader
from .evaluate import generate_batch, log_examples, score_describe, score_find, score_scene

VAL_TASKS = ("find", "describe", "scene")
SCORERS = {"find": score_find, "describe": score_describe, "scene": score_scene}


class TaskModule(L.LightningModule):
    def __init__(self, backbone, cfg: dict, val_sets: dict, out: Path):
        super().__init__()
        self.backbone = backbone
        self.tc, self.ec = cfg["train"], cfg["eval"]
        self.val_sets, self.out = val_sets, Path(out)
        self.best_acc, self.best_step, self.val_seconds = -1.0, -1, 0.0

    def training_step(self, batch, batch_idx):
        pv, tasks, prompts, answers = batch
        bb = self.backbone
        feats = bb.encode_images(pv)
        b = bb.collate([bb.encode_example(p, a) for p, a in zip(prompts, answers)])
        sums, counts = bb(b, feats=feats, reduction="per_example")
        per_example = sums / counts.clamp(min=1)
        loss = per_example.mean()
        logs = {"train/loss": loss, "train/examples": float((self.global_step + 1) * len(tasks))}
        for t in sorted(set(tasks)):
            mask = torch.tensor([x == t for x in tasks], device=per_example.device)
            logs[f"train/loss_{t}"] = per_example[mask].mean()
        self.log_dict(logs)
        if self.global_step % 50 == 0:
            if self.global_step == 0:
                self.t_train = time.time()
            rate = self.global_step * len(tasks) / max(time.time() - self.t_train - self.val_seconds, 1e-6)
            self.print(f"step {self.global_step}/{self.trainer.estimated_stepping_batches} "
                       + " ".join(f"{k.split('/')[1]} {float(v):.3f}" for k, v in logs.items())
                       + f" | {rate:.1f} ex/s", flush=True)
        return loss

    def configure_optimizers(self):
        named = [(n, p) for n, p in self.backbone.named_parameters() if p.requires_grad]
        groups = [{"params": [p for n, p in named if "lora_" not in n], "lr": self.tc["lr_connector"]},
                  {"params": [p for n, p in named if "lora_" in n], "lr": self.tc["lr_lora"]}]
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)
        total = self.trainer.estimated_stepping_batches
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lr_lambda(int(self.tc["warmup_ratio"] * total), total, self.tc["min_lr_ratio"]))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}

    def val_dataloader(self):
        return [eval_loader(self.backbone, self.val_sets[t], self.ec["batch_size"], self.tc["num_workers"])
                for t in VAL_TASKS]

    def on_validation_epoch_start(self):
        self.t_val = time.time()
        self.val_texts = {t: {} for t in VAL_TASKS}

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        pv, idx = batch
        task = VAL_TASKS[dataloader_idx]
        prompts = [self.val_sets[task][j]["prompt"] for j in idx]
        for j, t in zip(idx, generate_batch(self.backbone, pv, prompts, self.ec["max_new_tokens"][task])):
            self.val_texts[task][j] = t

    def on_validation_epoch_end(self):
        metrics, records = {}, {}
        for t in VAL_TASKS:
            texts = [self.val_texts[t][j] for j in range(len(self.val_sets[t]))]
            metrics[t], records[t] = SCORERS[t](self.val_sets[t], texts)
        acc = metrics["find"]["acc50"]
        self.log_dict({"val/find_acc50": acc, "val/find_miou": metrics["find"]["miou"],
                       "val/find_parse_fail": metrics["find"]["parse_fail_rate"],
                       "val/describe_bleu4": metrics["describe"]["bleu4"],
                       "val/scene_bleu4": metrics["scene"]["bleu4"], "val/scene_cider": metrics["scene"]["cider"]})
        if acc > self.best_acc:
            self.best_acc, self.best_step = acc, self.global_step
            torch.save(trainable_state(self.backbone), self.out / "trainable.pt")
        for lg in self.loggers:
            log_examples(lg, "val", records["find"], records["describe"], records["scene"],
                         self.ec["n_log_images"], step=self.global_step)
        self.val_seconds += time.time() - self.t_val
