"""YAML configs with dotted command-line overrides, and resolution of 'auto' data paths on Kaggle."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .data import find_dir_with, find_file


def set_dotted(cfg: dict, key: str, value):
    d = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        d = d.setdefault(p, {})
    d[parts[-1]] = value


def load_config(path, overrides: list[str] | None = None) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        set_dotted(cfg, k, yaml.safe_load(v))
    return cfg


def resolve_data_paths(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    d = cfg["data"]
    if d.get("flickr_json", "auto") == "auto":
        p = find_file("dataset_flickr30k.json")
        assert p is not None, "dataset_flickr30k.json not found (attach shtvkumar/karpathy-splits)"
        d["flickr_json"] = str(p)
    if d.get("images_dir", "auto") == "auto":
        p = find_dir_with("1000092795.jpg")
        assert p is not None, "Flickr30k images not found (attach eeshawn/flickr30k)"
        d["images_dir"] = str(p)
    return cfg


def save_config(cfg: dict, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
