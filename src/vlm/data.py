"""Data loading: Flickr30k (Karpathy split) captions, RefCOCO (UNC) referring expressions, image preprocessing."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_SIZE = 512
IMAGE_MEAN = 0.5  # SigLIP 2 normalisation: (x / 255 - 0.5) / 0.5
IMAGE_STD = 0.5


# --------------------------------------------------------------------------------------
# Locating files on Kaggle (dataset mount paths changed several times, so search instead of hard-coding)
# --------------------------------------------------------------------------------------


_IMAGE_DIR_NAMES = ("images", "flickr30k_images", "train2014", "val2014", "test2014", "masks", "lmdb")


def _roots(roots):
    return roots or tuple(os.environ.get("DATA_ROOTS", "/kaggle/input").split(":"))


def find_file(name: str, roots=None, max_depth: int = 6) -> Path | None:
    """First file called `name` under the roots (default: $DATA_ROOTS or /kaggle/input; skips image folders)."""
    for root in _roots(roots):
        root = Path(root)
        if not root.exists():
            continue
        base_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            if name in filenames:
                return Path(dirpath) / name
            if len(Path(dirpath).parts) - base_depth >= max_depth:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if d not in _IMAGE_DIR_NAMES]
    return None


def find_dir_with(file_name: str, roots=None, max_depth: int = 6) -> Path | None:
    """Directory that contains `file_name` (used to find the image folder by one known image)."""
    for root in _roots(roots):
        root = Path(root)
        if not root.exists():
            continue
        base_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            if (Path(dirpath) / file_name).exists():
                return Path(dirpath)
            if len(Path(dirpath).parts) - base_depth >= max_depth:
                dirnames[:] = []
    return None


# --------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------


def load_image(path, size: int = IMAGE_SIZE) -> np.ndarray:
    """RGB image resized to size x size (no crop, as SigLIP 2 fixed-resolution), uint8 HWC."""
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.BICUBIC)
        return np.asarray(im, dtype=np.uint8)


def to_pixel_values(img_u8: np.ndarray):
    import torch

    x = torch.from_numpy(img_u8).permute(2, 0, 1).float().div_(255.0)
    return x.sub_(IMAGE_MEAN).div_(IMAGE_STD)


# --------------------------------------------------------------------------------------
# Flickr30k, Karpathy split
# --------------------------------------------------------------------------------------


def load_flickr30k_karpathy(json_path, images_dir) -> dict[str, list[dict]]:
    """Returns {"train": [...], "val": [...], "test": [...]}, each item {"image_id", "path", "captions"}.

    The Karpathy json (dataset_flickr30k.json) has 29,000 / 1,014 / 1,000 images with 5 captions each."""
    with open(json_path) as f:
        data = json.load(f)
    images_dir = Path(images_dir)
    out: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for img in data["images"]:
        split = "train" if img["split"] == "restval" else img["split"]
        caps = [s["raw"].strip() for s in img["sentences"]][:5]
        out[split].append({"image_id": img["filename"].rsplit(".", 1)[0], "path": str(images_dir / img["filename"]),
                           "captions": caps})
    for split in out:
        out[split].sort(key=lambda r: r["image_id"])
    return out


def caption_example_schedule(n_images: int, num_examples: int, seed: int = 0, n_caps: int = 5) -> np.ndarray:
    """Deterministic training order of (image index, caption index) pairs.

    Every pass ("epoch") visits every image once in a new random order; pass e uses caption (e + offset_i) % 5 of
    image i, so consecutive passes see different captions of the same image. Both versions of the model get
    exactly the same schedule, i.e. the same data.
    """
    rng = np.random.default_rng(seed)
    offset = rng.integers(0, n_caps, size=n_images)
    n_epochs = math.ceil(num_examples / n_images)
    rows = []
    for e in range(n_epochs):
        perm = rng.permutation(n_images)
        rows.append(np.stack([perm, (e + offset[perm]) % n_caps], axis=1))
    return np.concatenate(rows, axis=0)[:num_examples]


# --------------------------------------------------------------------------------------
# RefCOCO (UNC splits) from the HF mirror jxu124/refcoco
# --------------------------------------------------------------------------------------

REFCOCO_SPLITS = {"train": "train", "val": "validation", "testA": "test", "testB": "testB"}


def load_refcoco(split: str, cache_dir=None):
    """RefCOCO UNC split as a pandas DataFrame with one row per *phrase*.

    Columns: ref_id, ann_id, image_id, category_id, phrase, x1, y1, x2, y2 (pixels), width, height, split.
    HF mirror: jxu124/refcoco (train 42,404 refs, val 3,811, testA 1,975, testB 1,810).
    """
    import pandas as pd
    from datasets import load_dataset

    ds = load_dataset("jxu124/refcoco", split=REFCOCO_SPLITS[split], cache_dir=cache_dir)
    ds = ds.remove_columns([c for c in ds.column_names if c in ("raw_anns", "raw_sentences", "captions")])
    rows = []
    for r in ds:
        info = json.loads(r["raw_image_info"])
        x1, y1, x2, y2 = r["bbox"]
        for s in r["sentences"]:
            rows.append({
                "ref_id": r["ref_id"], "ann_id": r["ann_id"], "image_id": r["image_id"],
                "category_id": r["category_id"], "phrase": s["sent"], "sent_id": s["sent_id"],
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "width": info["width"], "height": info["height"], "split": split,
                "file_name": info["file_name"],
            })
    return pd.DataFrame(rows)


def normalised_boxes(df) -> np.ndarray:
    """(N, 4) boxes divided by image width/height (IoU is invariant to this per-axis scaling)."""
    w = df["width"].to_numpy(float)
    h = df["height"].to_numpy(float)
    return np.stack([df["x1"] / w, df["y1"] / h, df["x2"] / w, df["y2"] / h], axis=1)
