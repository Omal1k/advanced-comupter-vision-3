from __future__ import annotations

import glob
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, inject_adapter_in_model

from vlm.config import load_config
from vlm.model import VLM

from .data import SCENE_PROMPT

MINE_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
READY_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj", "gate_proj", "up_proj", "down_proj"]


def lora_config(lc: dict, targets: list[str]) -> LoraConfig:
    return LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], target_modules=targets,
                      bias="none")


def find_weights(run_dir: str, weights: str = "auto") -> Path:
    if weights != "auto":
        return Path(weights)
    local = Path(run_dir) / "trainable.pt"
    if local.exists():
        return local
    hits = sorted(glob.glob(f"/kaggle/input/**/{Path(run_dir).name}/trainable.pt", recursive=True))
    assert hits, f"trainable.pt of {run_dir} not found (attach the Part 2 output as a Kaggle input)"
    return Path(hits[0])


def build_mine(mc: dict) -> VLM:
    model = VLM(load_config(Path(mc["init_run"]) / "config.yaml")["model"])
    model.load_trainable(torch.load(find_weights(mc["init_run"], mc.get("weights", "auto")), map_location="cpu"))
    base = model.lm.merge_and_unload()
    model.lm = get_peft_model(base, lora_config(mc["lora"], MINE_TARGETS))
    for p in model.connector.parameters():
        p.requires_grad_(True)
    return model


def build_ready(mc: dict):
    from part3.ready_model import ReadyVLM

    model = ReadyVLM(mc["repo_id"], mc["nanovlm_dir"], SCENE_PROMPT)
    for p in model.parameters():
        p.requires_grad_(False)
    inject_adapter_in_model(lora_config(mc["lora"], READY_TARGETS), model.m.decoder)
    for n, p in model.m.decoder.named_parameters():
        p.requires_grad_("lora_" in n)
    for p in model.m.MP.parameters():
        p.requires_grad_(True)
    return model


def build(mc: dict):
    return build_mine(mc) if mc["kind"] == "mine" else build_ready(mc)


def trainable_state(model) -> dict:
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable(model, sd: dict):
    need = {n for n, p in model.named_parameters() if p.requires_grad}
    assert need == set(sd), f"trainable weights mismatch: {sorted(need ^ set(sd))[:5]}"
    model.load_state_dict(sd, strict=False)


def param_report(model) -> dict:
    named = list(model.named_parameters())
    return {"total": sum(p.numel() for _, p in named),
            "trainable": sum(p.numel() for _, p in named if p.requires_grad),
            "lora": sum(p.numel() for n, p in named if "lora_" in n),
            "connector": sum(p.numel() for n, p in named if p.requires_grad and "lora_" not in n)}
