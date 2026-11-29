from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from part3.evaluate import make_logger
from vlm.config import load_config
from vlm.metrics import mcnemar_exact, paired_bootstrap_diff_by_group

from .backbones import build, load_trainable
from .data import load_tasks
from .evaluate import finder_examples, generate_all, score_find, write_jsonl

RUNS = ["results/part4/mine_3task", "results/part4/ready_3task", "results/part4/mine_find"]
PAIRS = [("find", "mine_3task", "ready_3task"), ("find", "mine_3task", "mine_find"),
         ("describe", "mine_3task", "ready_3task")]


def read_jsonl(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def describe_with_finder(runs, cfgs, metrics, tasks, device) -> tuple[str, dict, dict]:
    mine = [n for n in runs if cfgs[n]["model"]["kind"] == "mine"]
    finder = max(mine, key=lambda n: metrics[n]["find"]["acc50"])
    model = build(cfgs[finder]["model"])
    load_trainable(model, torch.load(runs[finder] / "trainable.pt", map_location="cpu"))
    model.setup_device(device)
    model.eval()
    ec, nw = cfgs[finder]["eval"], cfgs[finder]["train"]["num_workers"]
    paths = {e["ann_id"]: e["path"] for e in tasks["val"]["describe"]}
    out, hits = {}, {}
    for n, d in runs.items():
        if not (d / "preds_describe_val.jsonl").exists() or cfgs[n]["train"]["tasks"].get("describe", 0) == 0:
            continue
        recs = [{**r, "path": paths[r["ann_id"]]} for r in read_jsonl(d / "preds_describe_val.jsonl")]
        fexs = finder_examples(recs)
        m, frecs = score_find(fexs, generate_all(model, fexs, ec["max_new_tokens"]["find"], ec["batch_size"], nw))
        write_jsonl(d / "preds_describe_finder_val.jsonl", frecs)
        out[n] = {"finder": finder, "hit_rate": m["acc50"], "hit_lo": m["acc50_lo"], "hit_hi": m["acc50_hi"],
                  "finder_on_human_phrases": metrics[finder]["find"]["acc50"],
                  "bleu4": metrics[n]["describe"]["bleu4"]}
        (d / "metrics_describe_val.json").write_text(json.dumps(out[n], indent=2))
        hits[n] = np.array([r["hit"] for r in frecs])
    return finder, out, hits


def forgetting(n, d, cfg, metrics) -> dict:
    before_path = Path(cfg["eval"].get("before_metrics", ""))
    after = metrics.get("flickr", {}).get("val")
    if after is None or not before_path.is_file():
        return {"run": n}
    before = json.loads(before_path.read_text())
    row = {"run": n, "cider_before": before["cider_true"], "cider_after": after["cider_true"],
           "bleu4_before": before["bleu4_true"], "bleu4_after": after["bleu4_true"],
           "loss_before": before["loss_true"], "loss_after": after["loss_true"]}
    pb, pa = before_path.parent / "preds_val.jsonl", d / "preds_flickr_val.jsonl"
    if pb.exists() and pa.exists():
        b = pd.DataFrame(read_jsonl(pb)).set_index("image_id")
        a = pd.DataFrame(read_jsonl(pa)).set_index("image_id")
        ids = a.index
        diff = paired_bootstrap_diff_by_group(a["cider_true"], b.loc[ids, "cider_true"], np.arange(len(ids)))
        row |= {"d_cider": diff["diff"], "d_cider_lo": diff["lo"], "d_cider_hi": diff["hi"]}
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--tasks", default="cache/part4_tasks.json")
    ap.add_argument("--out", default="results/part4")
    ap.add_argument("--no-wandb", action="store_true")
    args = ap.parse_args()

    runs = {Path(r).name: Path(r) for r in args.runs if (Path(r) / "metrics_val.json").exists()}
    cfgs = {n: load_config(d / "config.yaml") for n, d in runs.items()}
    metrics = {n: json.loads((d / "metrics_val.json").read_text()) for n, d in runs.items()}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    finder, describe, describe_hits = describe_with_finder(runs, cfgs, metrics, load_tasks(args.tasks), device)

    rows = []
    for n in runs:
        m = metrics[n]
        rows.append({"run": n, "find_acc50": m["find"]["acc50"], "find_lo": m["find"]["acc50_lo"],
                     "find_hi": m["find"]["acc50_hi"], "find_miou": m["find"]["miou"],
                     "parse_fail": m["find"]["parse_fail_rate"], "swapped": m["find"]["swapped_rate"],
                     "extra_text": m["find"]["extra_text_rate"],
                     "describe_hit": describe.get(n, {}).get("hit_rate"), "describe_bleu4": m["describe"]["bleu4"],
                     "scene_bleu4": m["scene"]["bleu4"], "scene_cider": m["scene"]["cider"],
                     "examples": m["train"]["examples"], "train_gpu_min": m["train"]["train_gpu_minutes"]})
    table = pd.DataFrame(rows)

    find_hits = {n: np.array([r["hit"] for r in read_jsonl(d / "preds_find_val.jsonl")]) for n, d in runs.items()}
    tests = []
    for task, a, b in PAIRS:
        hits = find_hits if task == "find" else describe_hits
        if a in hits and b in hits:
            tests.append({"task": task, "a": a, "b": b, **mcnemar_exact(hits[a], hits[b])})
    tests = pd.DataFrame(tests)
    forget = pd.DataFrame([forgetting(n, d, cfgs[n], metrics[n]) for n, d in runs.items()])

    out = Path(args.out)
    table.to_csv(out / "summary_val.csv", index=False)
    tests.to_csv(out / "mcnemar_val.csv", index=False)
    forget.to_csv(out / "forgetting_val.csv", index=False)
    print(f"finder: {finder}", table.to_string(), tests.to_string(), forget.to_string(), sep="\n\n", flush=True)

    cfg = {**cfgs[finder], "wandb": {**cfgs[finder]["wandb"], "name": "p4_summary"}}
    logger = make_logger(cfg, out, enabled=not args.no_wandb)
    if logger:
        for key, df in (("summary_val", table), ("mcnemar_val", tests), ("forgetting_val", forget)):
            if len(df):
                logger.log_table(key, dataframe=df.astype(str))
        logger.experiment.summary["finder"] = finder
        logger.experiment.finish()


if __name__ == "__main__":
    main()
