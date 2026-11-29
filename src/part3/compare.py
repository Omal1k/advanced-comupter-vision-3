from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from vlm.metrics import paired_bootstrap_diff_by_group

PART2 = {"baseline": "p2_baseline", "ablation": "p2_mlp_only", "mine": "p2_mine"}
PAIRS = [
    ("connector: ablation - baseline", "ablation", "baseline"),
    ("LoRA: mine - ablation", "mine", "ablation"),
    ("mine - baseline", "mine", "baseline"),
    ("data + recipe: ready - baseline", "ready", "baseline"),
    ("ready - mine", "ready", "mine"),
]
GEN_CONDITIONS = ("true", "other", "none")


def read_preds(path) -> pd.DataFrame:
    with open(path) as f:
        return pd.DataFrame([json.loads(line) for line in f]).set_index("image_id")


def load_preds(part2_dir, ready_dir, split) -> dict[str, pd.DataFrame]:
    preds = {k: read_preds(Path(part2_dir) / v / f"preds_{split}.jsonl") for k, v in PART2.items()}
    preds["ready"] = read_preds(Path(ready_dir) / f"preds_{split}.jsonl")
    ids = preds["ready"].index
    return {k: p.loc[ids] for k, p in preds.items()}


def refclip_table(scorer, preds: dict[str, pd.DataFrame], paths: dict[str, str], split: str) -> pd.DataFrame:
    rows = []
    for version, p in preds.items():
        for cond in GEN_CONDITIONS:
            clip_s, refclip_s = scorer.score([paths[i] for i in p.index], p[f"pred_{cond}"].tolist(),
                                             p["refs"].tolist())
            rows.append(pd.DataFrame({"split": split, "version": version, "condition": cond, "image_id": p.index,
                                      "clip_s": clip_s, "refclip_s": refclip_s}))
    return pd.concat(rows, ignore_index=True)


def ready_rows(ready_dir: Path, splits, param_report: dict) -> list[dict]:
    kl = json.loads((ready_dir / "text_kl.json").read_text())["kl_per_token"]
    rows = []
    for split in splits:
        m = json.loads((ready_dir / f"metrics_{split}.json").read_text())
        rows.append({"split": split, "version": "ready (nanoVLM-460M-8k)", "loss": m["loss_true"],
                     "BLEU-4": m["bleu4_true"], "CIDEr": m["cider_true"], "gap other": m["gap_other"],
                     "gap permute": m["gap_permute"], "gap zeros": m["gap_zeros"], "gap none": m["gap_none"],
                     "BLEU-4 other img": m["bleu4_other"], "BLEU-4 no img": m["bleu4_none"],
                     "len": m["mean_len_true"], "text KL": kl, "examples": "pretrained", "GPU-min": 0.0,
                     "trainable": f"0 here ({param_report['total'] / 1e6:.1f}M total)"})
    return rows


def build_tables(part2_dir, ready_dir, splits, param_report: dict,
                 refclip: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    part2_dir, ready_dir = Path(part2_dir), Path(ready_dir)
    main = pd.read_csv(part2_dir / "main_table.csv")
    main = main[main["split"].isin(splits)]
    main = pd.concat([main, pd.DataFrame(ready_rows(ready_dir, splits, param_report))], ignore_index=True)
    means = refclip.groupby(["split", "version", "condition"])[["clip_s", "refclip_s"]].mean()
    key = main["version"].str.split().str[0]
    columns = {"CLIP-S": ("true", "clip_s"), "RefCLIP-S": ("true", "refclip_s"),
               "RefCLIP-S other img": ("other", "refclip_s"), "RefCLIP-S no img": ("none", "refclip_s")}
    for col, (cond, metric) in columns.items():
        main[col] = [means.loc[(s, k, cond), metric] for s, k in zip(main["split"], key)]
    main = main.sort_values(["split", "version"], ignore_index=True)

    paired = []
    for split in splits:
        preds = load_preds(part2_dir, ready_dir, split)
        ids = preds["ready"].index
        r = refclip[(refclip["split"] == split) & (refclip["condition"] == "true")]
        values = {v: {"cider_true": p["cider_true"], "loss_true": p["loss_true"],
                      "refclip_s": r[r["version"] == v].set_index("image_id").loc[ids, "refclip_s"]}
                  for v, p in preds.items()}
        groups = np.arange(len(ids))
        for name, a, b in PAIRS:
            row = {"split": split, "comparison": name}
            for metric in ("cider_true", "refclip_s", "loss_true"):
                d = paired_bootstrap_diff_by_group(values[a][metric], values[b][metric], groups)
                row.update({f"d_{metric}": d["diff"], f"d_{metric}_lo": d["lo"], f"d_{metric}_hi": d["hi"]})
            row["share_images_lower_loss"] = float((preds[a]["loss_true"] < preds[b]["loss_true"]).mean())
            paired.append(row)
    return main, pd.DataFrame(paired)
