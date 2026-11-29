from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from vlm.data import find_dir_with, find_file, load_image, load_refcoco, to_pixel_values
from vlm.metrics import box_to_grid

SCENE_PROMPT = "Describe this image in one sentence."
TASKS = ("find", "describe", "scene")
SPLITS = ("train", "val", "testA", "testB")


def box_text(g) -> str:
    return "[" + ",".join(f"{int(v):03d}" for v in g) + "]"


def find_prompt(phrase: str) -> str:
    return f"Find the box of: {phrase}"


def describe_prompt(g) -> str:
    return f"Describe the object in {box_text(g)}."


def coco_paths(df) -> dict[int, str]:
    d = find_dir_with(df.file_name.iloc[0])
    if d is not None:
        return {int(i): str(d / f) for i, f in zip(df.image_id, df.file_name)}
    train17, val17 = find_dir_with("000000000009.jpg"), find_dir_with("000000000139.jpg")
    assert train17 is not None, "COCO images not found (attach a COCO 2014 or 2017 image dataset)"
    out = {}
    for i in df.image_id.unique():
        p = train17 / f"{int(i):012d}.jpg"
        out[int(i)] = str(p if p.exists() or val17 is None else val17 / f"{int(i):012d}.jpg")
    return out


def coco_captions(json_path, image_ids) -> dict[int, list[str]]:
    need = set(int(i) for i in image_ids)
    with open(json_path) as f:
        images = json.load(f)["images"]
    return {im["cocoid"]: [s["raw"].strip() for s in im["sentences"]][:5] for im in images if im["cocoid"] in need}


def build_split(df, paths: dict, captions: dict) -> dict[str, list[dict]]:
    find, objects = [], {}
    for r in df.itertuples():
        box = (float(r.x1), float(r.y1), float(r.x2), float(r.y2))
        g = box_to_grid(box, r.width, r.height)
        base = {"path": paths[int(r.image_id)], "image_id": int(r.image_id), "ann_id": int(r.ann_id),
                "category_id": int(r.category_id), "box": box, "grid": list(g), "width": int(r.width),
                "height": int(r.height)}
        find.append({**base, "task": "find", "phrase": r.phrase, "prompt": find_prompt(r.phrase),
                     "answers": [box_text(g)]})
        o = objects.setdefault(int(r.ann_id), {**base, "task": "describe", "prompt": describe_prompt(g),
                                               "answers": []})
        o["answers"].append(r.phrase)
    images = sorted({e["image_id"]: e["path"] for e in find}.items())
    scene = [{"task": "scene", "path": p, "image_id": i, "prompt": SCENE_PROMPT, "answers": captions[i]}
             for i, p in images]
    return {"find": find, "describe": [objects[k] for k in sorted(objects)], "scene": scene}


def prepare(coco_json, out_path):
    dfs = {s: load_refcoco(s) for s in SPLITS}
    ids = set().union(*[set(d.image_id) for d in dfs.values()])
    captions = coco_captions(coco_json, ids)
    tasks = {}
    for s, df in dfs.items():
        tasks[s] = build_split(df, coco_paths(df), captions)
        print(s, {t: len(v) for t, v in tasks[s].items()}, flush=True)
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                shared = {e["image_id"] for e in tasks[a]["scene"]} & {e["image_id"] for e in tasks[b]["scene"]}
                assert not shared, f"{a} and {b} share images"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(tasks, f)
    return tasks


def load_tasks(path) -> dict:
    with open(path) as f:
        return json.load(f)


def schedule(sizes: dict, mix: dict, batch_size: int, num_examples: int, n_evals: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    per_batch = {t: round(mix.get(t, 0) * batch_size) for t in TASKS if mix.get(t, 0) > 0}
    assert sum(per_batch.values()) == batch_size, per_batch
    n_batches = math.ceil(math.ceil(num_examples / batch_size) / n_evals) * n_evals
    streams = {}
    for t, k in per_batch.items():
        need, n = n_batches * k, sizes[t]
        perms = [rng.permutation(n) for _ in range(math.ceil(need / n))]
        passes = np.concatenate([np.full(n, e) for e in range(len(perms))])
        streams[t] = (np.concatenate(perms)[:need], passes[:need])
    rows = []
    for b in range(n_batches):
        for t, k in per_batch.items():
            idx, passes = streams[t]
            rows += [(t, int(i), int(p)) for i, p in zip(idx[b * k:(b + 1) * k], passes[b * k:(b + 1) * k])]
    return rows


class TrainSet(Dataset):
    def __init__(self, tasks: dict, rows: list, image_size: int):
        self.tasks, self.rows, self.size = tasks, rows, image_size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, j):
        t, i, p = self.rows[j]
        ex = self.tasks[t][i]
        answer = ex["answers"][(i + p) % len(ex["answers"])]
        return to_pixel_values(load_image(ex["path"], self.size)), t, ex["prompt"], answer


def collate_train(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch], [b[2] for b in batch], [b[3] for b in batch]


class ImageSet(Dataset):
    def __init__(self, examples: list, image_size: int):
        self.examples, self.size = examples, image_size

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, j):
        return to_pixel_values(load_image(self.examples[j]["path"], self.size)), j


def collate_eval(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def length_batches(model, examples: list, batch_size: int) -> list[list[int]]:
    by_len = defaultdict(list)
    for j, ex in enumerate(examples):
        by_len[len(model.encode_example(ex["prompt"], None)[0])].append(j)
    return [g[i:i + batch_size] for _, g in sorted(by_len.items()) for i in range(0, len(g), batch_size)]


def train_loader(tasks, rows, image_size, batch_size, num_workers):
    return DataLoader(TrainSet(tasks, rows, image_size), batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, collate_fn=collate_train, pin_memory=torch.cuda.is_available(),
                      persistent_workers=num_workers > 0, prefetch_factor=4 if num_workers > 0 else None)


def eval_loader(model, examples, batch_size, num_workers):
    return DataLoader(ImageSet(examples, model.image_size), batch_sampler=length_batches(model, examples, batch_size),
                      num_workers=num_workers, collate_fn=collate_eval, pin_memory=torch.cuda.is_available())


def val_subset(split: dict, n_images: int, max_objects: int) -> dict:
    keep = {e["image_id"] for e in split["scene"][:n_images]}
    return {"find": [e for e in split["find"] if e["image_id"] in keep],
            "describe": [e for e in split["describe"] if e["image_id"] in keep][:max_objects],
            "scene": [e for e in split["scene"] if e["image_id"] in keep]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cache/part4_tasks.json")
    ap.add_argument("--coco-json", default="auto")
    args = ap.parse_args()
    coco_json = find_file("dataset_coco.json") if args.coco_json == "auto" else args.coco_json
    assert coco_json is not None, "dataset_coco.json not found (attach shtvkumar/karpathy-splits)"
    prepare(coco_json, args.out)


if __name__ == "__main__":
    main()
