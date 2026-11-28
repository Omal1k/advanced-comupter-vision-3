# %% [markdown]
# # Part 2 — Build and align your VLM
#
# A VLM from parts that have never seen each other: the frozen **SigLIP 2-B/16-512** image encoder, a **new,
# randomly initialised connector** and the text-only **SmolLM2-360M-Instruct**, aligned on Flickr30k captions
# (Karpathy split). Two versions get the same data and the same budget:
#
# | version | connector | trained | image tokens |
# |---|---|---|---|
# | **baseline** | pixel shuffle k=4 + linear (the nanoVLM connector) | connector | 64 |
# | **mine** | pixel shuffle k=4 + LayerNorm + MLP (GELU, 2048) | connector + LoRA r=16 on the LM | 64 |
# | ablation | same MLP | connector only | 64 |
#
# The ablation separates the effect of the connector from the effect of training the LM. Hypotheses and
# predictions were committed before these runs (`HYPOTHESES.md`, block 2).
#
# Runs on Kaggle with 2×T4: the versions train in parallel, one per GPU, as separate processes
# (`python -m vlm.train --config configs/<run>.yaml`), and every run saves its config, logs, weights, metrics and
# per-example predictions to `results/part2/<run>/`.

# %%
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ON_KAGGLE = Path("/kaggle/input").exists()
ROOT = Path("/kaggle/working/acv3") if ON_KAGGLE else Path.cwd().resolve().parent
sys.path.insert(0, str(ROOT / "src"))
RES = (Path("/kaggle/working/results") if ON_KAGGLE else ROOT / "results") / "part2"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from vlm import metrics as M
from vlm.config import load_config, resolve_data_paths
from vlm.data import load_flickr30k_karpathy, load_image

pd.set_option("display.width", 180)
pd.set_option("display.max_colwidth", 120)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
N_GPU = torch.cuda.device_count()
print(torch.__version__, "GPUs:", [torch.cuda.get_device_name(i) for i in range(N_GPU)])

MAX_BUDGET = 58_000     # training examples per version (= 2 passes over the 29k train images) ...
TARGET_TRAIN_MIN = 45   # ... unless the slowest version would need more than this many GPU-minutes (see 3.2)
SWEEP_EXAMPLES = 6_400  # short runs for the learning-rate choice (200 steps)
SWEEP_LRS = [3e-4, 1e-3, 3e-3]
RUNS = ["p2_baseline", "p2_mine", "p2_mlp_only"]

# %% [markdown]
# ## 1. The model: parts, shapes, parameters

# %%
from vlm.model import VLM, pixel_shuffle

cfgs = {r: resolve_data_paths(load_config(ROOT / "configs" / f"{r}.yaml")) for r in RUNS}
m = VLM(cfgs["p2_mine"]["model"]).setup_device("cuda" if N_GPU else "cpu")
pv = torch.zeros(2, 3, 512, 512)
with torch.no_grad(), m.autocast():
    feats = m.encode_images(pv)
    shuffled = pixel_shuffle(feats, 4)
    img = m.image_embeddings(feats)
print("pixels           ", tuple(pv.shape))
print("SigLIP 2 output  ", tuple(feats.shape), "(32x32 patches of width 768)")
print("pixel shuffle k=4", tuple(shuffled.shape), "(8x8 tokens, 16 patches concatenated)")
print("connector output ", tuple(img.shape), "-> spliced into the LM input embeddings (width 960)")
print("precision: encoder", next(m.encoder.parameters()).dtype, "| LM + connector weights fp32, autocast",
      m.amp_dtype)
ids, labels, _ = m.encode_example(cfgs["p2_mine"]["data"]["prompt"], "A dog runs on the beach.")
print("\nsequence:", m.tok.decode(ids).replace("<|im_end|>" * 64, "<|im_end|>×64 (image positions)"))
print("loss tokens:", repr(m.tok.decode([l for l in labels if l != -100])))
params = {}
for r in RUNS:
    mm = m if r == "p2_mine" else VLM(cfgs[r]["model"])
    params[r] = mm.param_report()
    if mm is not m:
        del mm
ptab = pd.DataFrame(params).T
display(pd.concat([(ptab.drop(columns="image_tokens") / 1e6).round(2).add_suffix(" (M)"), ptab[["image_tokens"]]], axis=1))
del m
torch.cuda.empty_cache()

# %% [markdown]
# ## 2. Data: Flickr30k, Karpathy split

# %%
data = load_flickr30k_karpathy(cfgs["p2_baseline"]["data"]["flickr_json"], cfgs["p2_baseline"]["data"]["images_dir"])
print({k: len(v) for k, v in data.items()}, "images; captions per image:",
      {len(r["captions"]) for s in data.values() for r in s})
caps = [c for r in data["train"] for c in r["captions"]]
lens = [len(c.split()) for c in caps]
print(f"train captions: {len(caps)}, words per caption: median {np.median(lens):.0f}, 95% {np.percentile(lens, 95):.0f}")
fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
for a, r in zip(ax, data["val"][:4]):
    a.imshow(load_image(r["path"], 256))
    a.set_title("\n".join(c[:55] for c in r["captions"][:2]), fontsize=7)
    a.axis("off")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Running the experiments
# A small helper runs one queue of commands per GPU (queues in parallel, commands in a queue sequentially) and
# prints the last log line of every running job.

# %%
def run_queues(queues: dict, poll: int = 120):
    """queues: {gpu_id: [(name, [cmd...], log_path), ...]}"""
    status = {}

    def worker(gpu, jobs):
        for name, cmd, log in jobs:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(ROOT / "src"),
                       TOKENIZERS_PARALLELISM="false")
            Path(log).parent.mkdir(parents=True, exist_ok=True)
            status[name] = "running"
            with open(log, "w") as f:
                rc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT).returncode
            status[name] = "done" if rc == 0 else f"FAILED ({rc})"

    threads = [threading.Thread(target=worker, args=(g, j)) for g, j in queues.items()]
    for t in threads:
        t.start()
    logs = {n: l for jobs in queues.values() for n, _, l in jobs}
    t0 = time.time()
    while any(t.is_alive() for t in threads):
        time.sleep(poll)
        line = []
        for n, s in status.items():
            if s == "running":
                tail = Path(logs[n]).read_text().strip().splitlines()[-1:] if Path(logs[n]).exists() else [""]
                line.append(f"{n}: {tail[0][:90]}")
        print(f"[{(time.time() - t0) / 60:5.1f} min] " + " | ".join(line), flush=True)
    for t in threads:
        t.join()
    print(status)
    bad = {n: s for n, s in status.items() if s != "done"}
    if bad:
        for n in bad:
            print(f"----- {n} log tail -----\n" + "\n".join(Path(logs[n]).read_text().splitlines()[-40:]))
        raise RuntimeError(bad)


EXTRA = os.environ.get("VLM_EXTRA_OVERRIDES", "").split()  # empty on Kaggle; used only for local dry runs


def train_cmd(run, out, *overrides):
    return [sys.executable, "-m", "vlm.train", "--config", str(ROOT / "configs" / f"{run}.yaml"), "--out", str(out),
            "--set", *overrides, *EXTRA]


def gpu_of(i):
    return i % max(N_GPU, 1)

# %% [markdown]
# ### 3.1 Learning rate of the connector, chosen on val
# Short runs (200 steps, 6.4k examples, the same warm-up + cosine schedule compressed) for each version with
# connector LR ∈ {3e-4, 1e-3, 3e-3}; LoRA LR is fixed at 2e-4. The LR with the lowest val caption loss is used for
# the full run. (Short runs favour larger LRs; the cosine decay of the long run compensates.)

# %%
sweep_q = {g: [] for g in range(max(N_GPU, 1))}
for i, r in enumerate(["p2_baseline", "p2_mine"]):
    for lr in SWEEP_LRS:
        out = RES / "lr_sweep" / f"{r}_lr{lr:g}"
        sweep_q[gpu_of(i)].append((f"{r}_lr{lr:g}", train_cmd(r, out, f"train.num_examples={SWEEP_EXAMPLES}",
                                                             f"train.lr={lr}", "train.eval_every=0",
                                                             "train.eval_at_start=false"), out / "stdout.log"))
run_queues(sweep_q, poll=180)

# %%
sweep = []
for r in ["p2_baseline", "p2_mine"]:
    for lr in SWEEP_LRS:
        s = json.load(open(RES / "lr_sweep" / f"{r}_lr{lr:g}" / "summary.json"))
        sweep.append({"run": r, "lr": lr, "val_loss": s["final_val_loss"],
                      "ex/s": s["num_examples"] / (s["train_gpu_minutes"] * 60)})
sweep = pd.DataFrame(sweep)
display(sweep.pivot(index="lr", columns="run", values="val_loss").round(4))
BEST_LR = {r: float(sweep[sweep.run == r].sort_values("val_loss").lr.iloc[0]) for r in ["p2_baseline", "p2_mine"]}
BEST_LR["p2_mlp_only"] = BEST_LR["p2_mine"]  # the ablation keeps the connector recipe of my version
print("chosen connector LR:", BEST_LR)
json.dump({"sweep": sweep.to_dict("records"), "best_lr": BEST_LR}, open(RES / "lr_sweep" / "choice.json", "w"),
          indent=2)

# %% [markdown]
# ### 3.2 Full runs: same examples, same budget
# All versions see exactly the same (image, caption) examples in the same order (every pass visits each of the 29k
# train images once, with a different caption each pass). The budget is the same number of examples for every
# version: 58,000 (two passes), reduced only if the slowest version, at the throughput measured in the sweep, would
# exceed the GPU-time target. Training time excludes the periodic val passes and is reported as GPU-minutes on one
# T4.

# %%
slowest = sweep.groupby("run")["ex/s"].mean().min()
BUDGET = int(min(MAX_BUDGET, TARGET_TRAIN_MIN * 60 * slowest // 1000 * 1000))
print(f"throughput (ex/s): {sweep.groupby('run')['ex/s'].mean().round(1).to_dict()} -> budget {BUDGET} examples")
json.dump({"budget_examples": BUDGET, "throughput": sweep.groupby("run")["ex/s"].mean().to_dict()},
          open(RES / "budget.json", "w"), indent=2)

queues = {g: [] for g in range(max(N_GPU, 1))}
order = ["p2_baseline", "p2_mine", "p2_mlp_only"]  # GPU0: baseline then ablation, GPU1: mine
for r, g in zip(order, [0, 1 % max(N_GPU, 1), 0]):
    out = RES / r
    queues[g].append((r, train_cmd(r, out, f"train.num_examples={BUDGET}", f"train.lr={BEST_LR[r]}"),
                      out / "stdout.log"))
    queues[g].append((f"eval_{r}", [sys.executable, "-m", "vlm.evaluate", "--run-dir", str(out), "--splits", "val",
                                    "test"], out / "eval.log"))
run_queues(queues, poll=300)

# %% [markdown]
# ## 4. Results
# ### 4.1 Training curves

# %%
NAMES = {"p2_baseline": "baseline (PS+linear, conn. only)", "p2_mine": "mine (PS+MLP + LoRA)",
         "p2_mlp_only": "ablation (PS+MLP, conn. only)"}
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for r in RUNS:
    tl = pd.read_csv(RES / r / "train_log.csv")
    vl = pd.read_csv(RES / r / "val_log.csv")
    ax[0].plot(tl.examples, tl.loss.rolling(10, min_periods=1).mean(), label=NAMES[r])
    ax[1].plot(vl.examples, vl.val_loss, marker="o", ms=3, label=NAMES[r])
ax[0].set(xlabel="training examples", ylabel="caption-token loss", title="train loss (smoothed)", ylim=(None, 4))
ax[1].set(xlabel="training examples", ylabel="caption-token loss", title="val loss (1 caption / val image)",
          ylim=(None, 4))
ax[0].legend()
plt.tight_layout()
plt.savefig(FIG / "training_curves.png")
plt.show()

# %% [markdown]
# ### 4.2 Main table (val and test)
# * **loss** — cross-entropy per caption token, teacher forcing, all 5 captions of every image;
# * **BLEU-4 / CIDEr-D** — greedy captions (≤ 40 tokens) against the 5 references;
# * **visual gaps** — loss(condition) − loss(true image): another image (the next image of the batch), permuted
#   image tokens (fixed random permutation of the 64 tokens), zero image, no image tokens at all;
# * **text KL** — KL(original LM ‖ trained LM) per token on 200 text-only Alpaca prompts (original greedy answers).

# %%
rows = []
for r in RUNS:
    s = json.load(open(RES / r / "summary.json"))
    kl = json.load(open(RES / r / "text_kl.json"))
    for split in ("val", "test"):
        mt = json.load(open(RES / r / f"metrics_{split}.json"))
        rows.append({"version": NAMES[r], "split": split, "loss": mt["loss_true"], "BLEU-4": mt["bleu4_true"],
                     "CIDEr": mt["cider_true"], "gap other": mt["gap_other"], "gap permute": mt["gap_permute"],
                     "gap zeros": mt["gap_zeros"], "gap none": mt["gap_none"],
                     "BLEU-4 other img": mt["bleu4_other"], "BLEU-4 no img": mt["bleu4_none"],
                     "len": mt["mean_len_true"], "text KL": kl["kl_per_token"],
                     "examples": s["num_examples"], "GPU-min": s["train_gpu_minutes"],
                     "trainable": f"{s['params']['trainable'] / 1e6:.1f}M"})
table = pd.DataFrame(rows).set_index(["split", "version"]).sort_index()
display(table.round(4))
table.round(5).to_csv(RES / "main_table.csv")

p1 = Path(RES.parent / "part1" / "part1_results.json")
if p1.exists():
    ref = [x for x in json.load(open(p1))["caption_reference_points"] if x["dataset"].startswith("Flickr")]
    print("reference points on Flickr30k val (Part 1):", ref)

# %% [markdown]
# ### 4.3 Visual gaps

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
gaps = table.xs("val")[["gap other", "gap permute", "gap zeros", "gap none"]]
gaps.plot.bar(ax=ax[0], rot=0)
ax[0].set(title="val: loss increase when the image is corrupted (nats / token)", ylabel="Δ loss")
ax[0].set_xticklabels([t.get_text().split(" (")[0] for t in ax[0].get_xticklabels()])
table.xs("val")[["BLEU-4", "BLEU-4 other img", "BLEU-4 no img"]].plot.bar(ax=ax[1], rot=0)
ax[1].set(title="val BLEU-4 of greedy captions: true / other / no image")
ax[1].set_xticklabels([t.get_text().split(" (")[0] for t in ax[1].get_xticklabels()])
plt.tight_layout()
plt.savefig(FIG / "visual_gaps.png")
plt.show()

# %% [markdown]
# ### 4.4 Paired comparison on the same images
# Per-image CIDEr-D and per-image caption loss of two versions on the same val images; 95% interval of the mean
# difference by bootstrap over images.

# %%
def load_preds(r, split):
    return pd.read_json(RES / r / f"preds_{split}.jsonl", lines=True, dtype={"image_id": str}).set_index("image_id")


pairs = [("p2_mine", "p2_baseline"), ("p2_mlp_only", "p2_baseline"), ("p2_mine", "p2_mlp_only")]
prow = []
for a, b in pairs:
    pa, pb = load_preds(a, "val"), load_preds(b, "val").loc[load_preds(a, "val").index]
    g = np.arange(len(pa))
    dc = M.paired_bootstrap_diff_by_group(pa.cider_true.to_numpy(), pb.cider_true.to_numpy(), g)
    dl = M.paired_bootstrap_diff_by_group(pa.loss_true.to_numpy(), pb.loss_true.to_numpy(), g)
    prow.append({"A − B": f"{NAMES[a]} − {NAMES[b]}", "Δ CIDEr": dc["diff"], "CIDEr 95% CI": f"[{dc['lo']:.3f}, {dc['hi']:.3f}]",
                 "Δ loss": dl["diff"], "loss 95% CI": f"[{dl['lo']:.3f}, {dl['hi']:.3f}]",
                 "share of images with lower loss (A)": float((pa.loss_true < pb.loss_true).mean())})
paired = pd.DataFrame(prow).set_index("A − B")
display(paired.round(4))
paired.to_csv(RES / "paired_val.csv")

# %% [markdown]
# ### 4.5 Text-only behaviour of the LM (LoRA)

# %%
for r in RUNS:
    kl = json.load(open(RES / r / "text_kl.json"))
    print(NAMES[r], {k: v for k, v in kl.items() if k != "examples"})
    for e in kl.get("examples", [])[:3]:
        print(f"  PROMPT: {e['prompt'][:90]}\n    original: {e['orig'][:140]}\n    trained : {e['new'][:140]}")

# %% [markdown]
# ### 4.6 Examples (val)

# %%
P = {r: load_preds(r, "val") for r in RUNS}
ids = P["p2_baseline"].index[[i % len(P["p2_baseline"]) for i in (3, 50, 120, 333, 512, 777)]]
fig, axs = plt.subplots(2, 3, figsize=(16, 9.5))
for a, iid in zip(axs.flat, ids):
    rec = next(x for x in data["val"] if x["image_id"] == iid)
    a.imshow(load_image(rec["path"], 320))
    a.axis("off")
    txt = [f"REF: {rec['captions'][0][:70]}"] + [f"{r.split('_', 1)[1]}: {P[r].loc[iid, 'pred_true'][:70]}" for r in RUNS]
    txt.append(f"mine, no image: {P['p2_mine'].loc[iid, 'pred_none'][:60]}")
    a.set_title("\n".join(txt), fontsize=7.5, loc="left")
plt.tight_layout()
plt.savefig(FIG / "examples_val.png")
plt.show()

# %% [markdown]
# ## 5. Choice on val
# Rule fixed in `HYPOTHESES.md` before the runs: highest val CIDEr-D; if within 1 CIDEr point, the lower val loss.

# %%
val_tab = table.xs("val").copy()
val_tab["run"] = [k for n in val_tab.index for k, v in NAMES.items() if v == n]
cand = val_tab[val_tab.run.isin(["p2_baseline", "p2_mine"])].sort_values("CIDEr", ascending=False)
best = cand.iloc[0]
if len(cand) > 1 and (cand.CIDEr.iloc[0] - cand.CIDEr.iloc[1]) < 0.01:
    best = cand.sort_values("loss").iloc[0]
CHOSEN = best.run
print("chosen for fine-tuning (Part 4):", CHOSEN, "|", NAMES[CHOSEN])
json.dump({"chosen": CHOSEN, "rule": "max val CIDEr-D, tie (<1 pt) -> min val loss",
           "val": val_tab.drop(columns="run").round(5).reset_index().to_dict("records")},
          open(RES / "choice.json", "w"), indent=2)
