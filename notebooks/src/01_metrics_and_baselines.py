# %% [markdown]
# # Part 1 — Metrics and baselines
#
# This notebook fixes **how every later number is measured** before any model is trained:
#
# 1. the data of the three tasks (RefCOCO UNC splits + COCO captions of the same photos) and a few checks;
# 2. the metrics — IoU / Acc@0.5 / mean IoU / parse-failure rate for *find*, re-grounding + BLEU-4 for
#    *describe the object*, BLEU-4 + CIDEr-D for *describe the scene* — and their unit tests;
# 3. why the threshold is 0.5 and what it does to small objects;
# 4. the blind baselines (best constant box fitted on train, plus a text-only keyword box);
# 5. confidence intervals: bootstrap over images vs the naive binomial interval, and McNemar's exact test;
# 6. reference points for the caption metrics (human agreement, best constant caption).
#
# All choices are made on **train/val only**; testA/testB are used here only for counting.
# Code: `src/vlm/metrics.py`, `src/vlm/baselines.py`, tests in `tests/test_metrics.py`.

# %%
import json
import subprocess
import sys
from pathlib import Path

ON_KAGGLE = Path("/kaggle/input").exists()
ROOT = Path("/kaggle/working/acv3") if ON_KAGGLE else Path.cwd().resolve().parent
sys.path.insert(0, str(ROOT / "src"))
OUT = (Path("/kaggle/working/results") if ON_KAGGLE else ROOT / "results") / "part1"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from vlm import baselines as BL
from vlm import metrics as M
from vlm.data import find_file, load_flickr30k_karpathy, load_refcoco, normalised_boxes

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
RESULTS = {}


def save_results():
    with open(OUT / "part1_results.json", "w") as f:
        json.dump(RESULTS, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))

# %% [markdown]
# ## 1. Data
#
# RefCOCO with the UNC splits (HF mirror `jxu124/refcoco`; boxes already converted to `x1, y1, x2, y2` in pixels).
# One row below = one referring phrase. Splits are by image, so the first check is that no image is shared.

# %%
dfs = {s: load_refcoco(s) for s in ["train", "val", "testA", "testB"]}
rows = []
for s, d in dfs.items():
    rows.append({"split": s, "objects (refs)": d.ref_id.nunique(), "phrases": len(d), "images": d.image_id.nunique(),
                 "phrases / image": len(d) / d.image_id.nunique(),
                 "person share": (d.category_id == 1).mean(),
                 "words / phrase": d.phrase.str.split().str.len().mean()})
split_table = pd.DataFrame(rows).set_index("split")
display(split_table.round(3))
RESULTS["splits"] = split_table.reset_index().to_dict("records")

imgs = {s: set(d.image_id) for s, d in dfs.items()}
overlap = {f"{a}&{b}": len(imgs[a] & imgs[b]) for i, a in enumerate(imgs) for b in list(imgs)[i + 1:]}
print("shared images between splits:", overlap)
assert all(v == 0 for v in overlap.values())

# %% [markdown]
# **Observations.** The split sizes match the assignment (val 1,500 images, testA 750 people images, testB 750
# images of other objects; ~42k objects / ~120k phrases in train). testA is people only, testB is everything but
# people, so the two test splits measure different things and are always reported separately. No image is shared
# between splits.
#
# ### Boxes, phrases and the number of same-category objects (train / val)

# %%
train, val = dfs["train"], dfs["val"]
for d in (train, val):
    d["rel_area"] = (d.x2 - d.x1) * (d.y2 - d.y1) / (d.width * d.height)
    d["abs_area"] = (d.x2 - d.x1) * (d.y2 - d.y1)
    d["size_bin"] = pd.cut(d.rel_area, [0, 0.05, 0.1, 0.2, 1.0], labels=["<5%", "5-10%", "10-20%", ">20%"])
    d["spatial"] = d.phrase.map(M.has_spatial_word)
    d["left_right"] = d.phrase.map(M.has_left_right)
    d["n_words"] = d.phrase.str.split().str.len()

# all COCO instances of the photos (COCO 2014 instances_train2014.json) -> objects of the same category per image
inst_path = find_file("instances_train2014.json")
if inst_path is not None:
    inst = json.load(open(inst_path))
    ann = pd.DataFrame([(a["image_id"], a["category_id"]) for a in inst["annotations"]],
                       columns=["image_id", "category_id"])
    del inst
    same_cat = ann.groupby(["image_id", "category_id"]).size().rename("n_same_cat").reset_index()
    print(f"instances_train2014.json: {len(ann)} annotations")
else:  # fallback: count referred objects only (a lower bound)
    print("instances_train2014.json not found -> counting RefCOCO-referred objects only")
    same_cat = (pd.concat([train, val]).drop_duplicates("ref_id").groupby(["image_id", "category_id"]).size()
                .rename("n_same_cat").reset_index())
for name in ("train", "val"):
    dfs[name] = dfs[name].merge(same_cat, on=["image_id", "category_id"], how="left")
train, val = dfs["train"], dfs["val"]
val["same_cat_bin"] = pd.cut(val.n_same_cat, [0, 1, 2, 3, np.inf], labels=["1", "2", "3", "4+"])

stats = pd.DataFrame({
    s: {"min box area (px²)": d.abs_area.min(), "COCO-small/medium (<96² px)": (d.abs_area < 96**2).mean(),
        "median rel. area": d.rel_area.median(), **{f"rel. area {b}": (d.size_bin == b).mean()
                                                  for b in d.size_bin.cat.categories},
        "phrases with spatial word": d.spatial.mean(), "phrases with left/right": d.left_right.mean(),
        "median same-category objects": d.n_same_cat.median()}
    for s, d in (("train", train), ("val", val))}).T
display(stats.round(3))
RESULTS["box_phrase_stats"] = stats.round(4).to_dict()

fig, ax = plt.subplots(1, 4, figsize=(17, 3.4))
ax[0].hist([train.rel_area, val.rel_area], bins=40, density=True, label=["train", "val"])
ax[0].set(title="box area / image area", xlabel="relative area")
ax[0].legend()
cx = ((val.x1 + val.x2) / 2 / val.width)
cy = ((val.y1 + val.y2) / 2 / val.height)
ax[1].hist2d(cx, cy, bins=25, cmap="viridis")
ax[1].invert_yaxis()
ax[1].set(title="box centres (val, normalised)", xlabel="x", ylabel="y")
ax[2].hist(val.n_words, bins=range(1, 20), color="C2")
ax[2].set(title="words per phrase (val)")
val.same_cat_bin.value_counts().sort_index().plot.bar(ax=ax[3], color="C3", rot=0)
ax[3].set(title="objects of the same category in the photo (val)")
plt.tight_layout()
plt.savefig(FIG / "data_overview.png")
plt.show()

words = pd.Series([w for p in val.phrase for w in M.tokenize(p) if w in M.SPATIAL_WORDS]).value_counts()
print("most frequent spatial words (val):", words.head(12).to_dict())

# %% [markdown]
# **Observations.** RefCOCO has **no small objects in the COCO sense**: the smallest box covers ~11k px² (≈3% of the
image), objects were filtered by size when the dataset was collected. "Small" below therefore means small
*relative to the image* (bins of box area / image area). Most phrases point at a single object among several of the same category (RefCOCO was
# collected on images with ≥2 objects of the referred category), so "which instance?" is the core difficulty and
# about half of the phrases contain a spatial word (mostly *left/right*). Box centres concentrate in the middle
# band of the image — this is exactly what a constant-box baseline will exploit.
#
# ### Scene captions of the same photos (COCO captions)
# The RefCOCO photos are COCO train2014 images; their 5 human captions come from the Karpathy COCO json
# (`dataset_coco.json`, field `cocoid`). Only the rows of the RefCOCO images are kept.

# %%
coco_json = find_file("dataset_coco.json")
scene_caps = {}
if coco_json is not None:
    coco = json.load(open(coco_json))
    need = set().union(*[set(d.image_id) for d in dfs.values()])
    for im in coco["images"]:
        if im["cocoid"] in need:
            scene_caps[im["cocoid"]] = [s["raw"].strip() for s in im["sentences"]][:5]
    cov = {s: np.mean([i in scene_caps for i in set(d.image_id)]) for s, d in dfs.items()}
    print("share of RefCOCO images that have COCO captions:", cov)
    print("captions per image:", pd.Series([len(v) for v in scene_caps.values()]).value_counts().to_dict())
    RESULTS["scene_caption_coverage"] = cov
    ex = next(iter(scene_caps))
    print(ex, scene_caps[ex])

# %% [markdown]
# ## 2. Metrics and their unit tests
#
# **Find the object.** The model writes a box as text; `parse_box` turns it into a box on the 0–999 grid and
# records what had to be repaired: extra text around the box, more than four numbers (first four used), swapped
# corners (re-ordered), values outside the grid (clipped). Fewer than four numbers or a zero-area box is a parse
# failure, and **a parse failure counts as a miss with IoU 0**. Reported: Acc@0.5, mean IoU, parse-failure rate,
# and the rate of every repair case.
#
# **Describe the object.** The generated phrase is given back to a fixed finder (the best find model, frozen for
# all comparisons); a hit = the finder's box for the generated phrase has IoU ≥ 0.5 with the described object
# (`grounding_metrics` on the finder's boxes). BLEU-4 against the reference phrases of that object is reported as
# a secondary, surface-level metric.
#
# **Describe the scene.** Corpus BLEU-4 and CIDEr-D against the 5 reference captions (re-implemented, checked
# against `pycocoevalcap` to 1e-6 in the tests; tokenisation = lower-case, punctuation removed).
#
# The sanity checks of the assignment (perfect box, shifted box, swapped corners, unparseable answer) plus the
# parser cases, the McNemar example of Appendix 2 and the caption metrics are unit tests:

# %%
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", str(ROOT / "tests" / "test_metrics.py")],
                   capture_output=True, text=True, cwd=ROOT)
print(r.stdout[-3000:], r.stderr[-2000:])
RESULTS["unit_tests"] = r.stdout.strip().splitlines()[-1]

# %%
examples = ["[120,75,320,200]", "The lady is at [120, 75, 320, 200].", "[320,200,120,75]", "[120,75,320]",
            "left zebra", "[120,75,320,200] and [1,2,3,4]", "[0,0,1200,999]", "[50,50,50,90]",
            "<loc_120><loc_75><loc_320><loc_200>"]
parsed = [M.parse_box(t, fmt="loc" if t.startswith("<loc") else "digits") for t in examples]
gt_grid = (120, 75, 320, 200)
display(pd.DataFrame([{"answer": t, "box": p.box, "valid": p.ok, "reason": p.reason, "extra text": p.extra_text,
                       "swapped": p.swapped, "clipped": p.clipped,
                       "IoU vs [120,75,320,200]": float(M.box_iou(p.box, gt_grid)) if p.ok else 0.0}
                      for t, p in zip(examples, parsed)]))
print(M.parse_stats(parsed))

# %% [markdown]
# ## 3. Why IoU ≥ 0.5, and what it does to small objects
#
# * **Convention and annotation noise.** 0.5 is the PASCAL VOC threshold that ReferItGame/RefCOCO evaluation
#   adopted. Box boundaries are ambiguous (occlusion, where an arm or a shadow ends), so two careful annotators do
#   not agree perfectly; 0.5 tolerates that noise.
# * **It separates "which object" from "how precisely".** In referring expressions the hard decision is *which
#   instance*. A box on a neighbouring instance of the same category almost never reaches IoU 0.5 with the target,
#   while a slightly sloppy box on the right instance does. Concretely, for a box of the right size shifted along
#   one axis by *d*: IoU = (w − d)/(w + d) ≥ 0.5 ⇔ d ≤ w/3; a box that contains the object and is twice its area
#   has IoU exactly 0.5.
# * **Small objects.** The tolerance is *relative*: the allowed error in pixels scales with the object size. A
#   20-px object becomes a miss with a 7-px shift, a 200-px object tolerates ~66 px. A model with the same pixel
#   precision everywhere therefore looks much worse on small objects — and the coordinate format adds its own
#   error (0–999 grid: ≤ W/2000 ≈ 0.3 px for a 640-px image when decoding to cell centres, negligible except for
#   the tiniest boxes).

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
shifts = np.arange(0, 120)
for w_ in (20, 50, 100, 200):
    ax[0].plot(shifts, [M.box_iou((0, 0, w_, w_), (s, 0, s + w_, w_)) for s in shifts], label=f"{w_} px box")
ax[0].axhline(0.5, color="k", ls="--", lw=1)
ax[0].set(xlabel="shift (px)", ylabel="IoU", title="IoU of a same-size box shifted horizontally")
ax[0].legend()

# a predictor with the SAME pixel precision for every object: corners + N(0, sigma) px
rng = np.random.default_rng(0)
gt_px = val[["x1", "y1", "x2", "y2"]].to_numpy(float)
sim = []
for sigma in (8, 16, 32):
    noisy = gt_px + rng.normal(0, sigma, gt_px.shape)
    hit = M.box_iou(noisy, gt_px) >= 0.5
    acc = pd.Series(hit).groupby(val.size_bin.to_numpy(), observed=True).mean()
    sim.append(acc.rename(f"σ = {sigma} px"))
sim = pd.concat(sim, axis=1)
sim.plot.bar(ax=ax[1], rot=0)
ax[1].set(title="Acc@0.5 of a predictor with uniform pixel noise (val boxes)", ylabel="Acc@0.5")
plt.tight_layout()
plt.savefig(FIG / "iou_threshold_small_objects.png")
plt.show()
display(sim.round(3))
print("val phrases by box size:", val.size_bin.value_counts(normalize=True).round(3).to_dict())
RESULTS["uniform_noise_acc_by_size"] = sim.round(4).to_dict()

# %% [markdown]
# The same pixel noise costs far more accuracy on the boxes that are small relative to the image than on the
# large ones. When we later compare accuracy by box size, a drop on small boxes is partly this metric effect, not
# only a model weakness.
#
# ## 4. Blind baselines
#
# ### 4.1 Best constant box (fitted on train)
# IoU is invariant to scaling the x and y axes separately, so a constant box is searched in **normalised**
# coordinates and applies to images of any size. Search: coarse grid over (cx, cy, w, h) on 8k train objects,
# then coordinate-wise local search with a shrinking step on all ~120k train phrases, maximising train Acc@0.5.

# %%
gt_tr = normalised_boxes(train)
gt_va = normalised_boxes(val)
const = BL.fit_constant_box(gt_tr)
cbox = const["box"]
m_const = M.grounding_metrics(np.repeat(cbox[None], len(val), 0), gt_va)
print(f"constant box (normalised x1,y1,x2,y2) = {np.round(cbox, 3)}")
print(f"train Acc@0.5 = {const['train_acc']:.4f} | val Acc@0.5 = {m_const['acc@0.5']:.4f}, "
      f"mean IoU = {m_const['mean_iou']:.4f}")

# %% [markdown]
# ### 4.2 A text-only baseline: one constant box per spatial keyword
# Same fit, separately for phrases with *left*, *right*, *middle*, *top*, *bottom* and the rest. It never looks at
# the image either, so it shows how much the **phrase alone** tells about the box location.

# %%
kw = BL.fit_keyword_boxes(train.phrase.tolist(), gt_tr)
display(pd.DataFrame({k: {"n train": v["n"], "train acc": v["train_acc"], "box": np.round(v["box"], 2)}
                      for k, v in kw.items()}).T)
pred_kw = BL.predict_keyword_boxes(kw, val.phrase.tolist())
m_kw = M.grounding_metrics(pred_kw, gt_va)
print(f"keyword boxes: val Acc@0.5 = {m_kw['acc@0.5']:.4f}, mean IoU = {m_kw['mean_iou']:.4f}")

fig, ax = plt.subplots(figsize=(4.8, 4))
ax.hist2d((gt_va[:, 0] + gt_va[:, 2]) / 2, (gt_va[:, 1] + gt_va[:, 3]) / 2, bins=25, cmap="Greys")
for (k, v), c in zip(kw.items(), plt.cm.tab10.colors):
    b = v["box"]
    ax.add_patch(plt.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec=c, lw=1.5, label=k))
ax.add_patch(plt.Rectangle(cbox[:2], cbox[2] - cbox[0], cbox[3] - cbox[1], fill=False, ec="red", lw=3,
                           label="constant"))
ax.set(xlim=(0, 1), ylim=(1, 0), title="blind boxes over val box centres")
ax.legend(fontsize=7, loc="lower right")
plt.tight_layout()
plt.savefig(FIG / "blind_boxes.png")
plt.show()

by_group = pd.DataFrame({
    "constant": pd.Series(m_const["hit"]).groupby(val.size_bin.to_numpy(), observed=True).mean(),
    "keyword": pd.Series(m_kw["hit"]).groupby(val.size_bin.to_numpy(), observed=True).mean()})
display(by_group.round(3))

# %% [markdown]
# The constant box lands at ≈10% Acc@0.5 on val as the assignment predicts: a medium-size box in the middle band
# catches the large central objects. The keyword boxes add several points without looking at the image — the
# spatial words carry real location information. The second blind baseline (the fine-tuned model with the image
# replaced by zeros) needs the Part 4 model and is computed there; every later Acc@0.5 is read against both.
#
# ## 5. Confidence intervals: bootstrap over images vs binomial
#
# Phrases of one image (and of one object) are not independent: if the constant box covers the object, all 3–4
# phrases of that object are hits together. A binomial interval over phrases pretends there are 5.6k independent
# trials; the cluster bootstrap resamples **images** (with all their phrases) and gives an honest interval.

# %%
groups = val.image_id.to_numpy()
ci_rows, boot = [], {}
for name, m in (("constant box", m_const), ("keyword boxes", m_kw)):
    hits = m["hit"].astype(float)
    k, n = int(hits.sum()), len(hits)
    wl, wh = M.binomial_ci(k, n, method="wilson")
    al, ah = M.binomial_ci(k, n, method="wald")
    bs = M.bootstrap_ci_by_group(hits, groups, n_boot=10000, return_samples=True)
    bs_phr = M.bootstrap_ci_by_group(hits, np.arange(n), n_boot=10000)  # bootstrap over phrases (iid)
    boot[name] = bs["samples"]
    ci_rows.append({"model": name, "Acc@0.5": k / n, "binomial Wilson": f"[{wl:.4f}, {wh:.4f}]",
                    "width binomial": wh - wl, "width Wald": ah - al,
                    "width bootstrap phrases": bs_phr["hi"] - bs_phr["lo"],
                    "bootstrap images": f"[{bs['lo']:.4f}, {bs['hi']:.4f}]",
                    "width bootstrap images": bs["hi"] - bs["lo"],
                    "width ratio": (bs["hi"] - bs["lo"]) / (wh - wl),
                    "design effect": ((bs["hi"] - bs["lo"]) / (wh - wl)) ** 2})
ci_table = pd.DataFrame(ci_rows).set_index("model")
display(ci_table.round(4))
RESULTS["val_blind"] = {
    "constant_box": {"box_norm": cbox, "train_acc": const["train_acc"], "acc@0.5": m_const["acc@0.5"],
                     "mean_iou": m_const["mean_iou"], "parse_fail_rate": 0.0},
    "keyword_boxes": {"acc@0.5": m_kw["acc@0.5"], "mean_iou": m_kw["mean_iou"],
                      "boxes": {k: v["box"] for k, v in kw.items()}},
    "ci": ci_table.reset_index().to_dict("records")}

fig, ax = plt.subplots(figsize=(7, 3.2))
for (name, s), c in zip(boot.items(), ("C0", "C1")):
    ax.hist(s, bins=60, alpha=0.6, color=c, label=f"{name}: bootstrap over images")
    row = ci_table.loc[name]
    lo, hi = (float(v) for v in row["binomial Wilson"].strip("[]").split(","))
    ax.axvspan(lo, hi, color=c, alpha=0.15)
ax.set(title="val Acc@0.5: bootstrap distribution (bars) vs binomial 95% interval (shaded)", xlabel="Acc@0.5")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "bootstrap_vs_binomial.png")
plt.show()

per_img = pd.Series(m_const["hit"]).groupby(groups).agg(["mean", "size"])
print("images where all phrases agree (all hit or all miss):",
      f"{((per_img['mean'] == 0) | (per_img['mean'] == 1)).mean():.3f}")

# %% [markdown]
# The bootstrap over phrases reproduces the binomial width (same i.i.d. assumption), while the bootstrap over
# images is wider: the effective number of independent trials is the number of images, not phrases (design
# effect = (width ratio)² ≈ how many phrases are "worth" one independent trial). All test intervals later are
# bootstrap-over-images intervals.
#
# ## 6. Comparing two models on the same phrases: McNemar's exact test
#
# Two models evaluated on the **same** phrases are compared with McNemar's exact test: only the discordant
# phrases (one right, the other wrong) carry information; under H0 the count "only A right" is Bin(n, 0.5) with
# n = number of discordant phrases. It is more powerful than comparing two intervals because the shared
# difficulty of the phrases (both right / both wrong) cancels out.

# %%
mc = M.mcnemar_exact(m_kw["hit"], m_const["hit"])
display(pd.DataFrame([[mc["both"], mc["only_a"]], [mc["only_b"], mc["neither"]]],
                     index=["keyword right", "keyword wrong"], columns=["constant right", "constant wrong"]))
print(f"McNemar exact: only keyword = {mc['only_a']}, only constant = {mc['only_b']}, p = {mc['p_value']:.2e}")
diff = M.paired_bootstrap_diff_by_group(m_kw["hit"], m_const["hit"], groups)
print(f"paired bootstrap over images of the difference: {diff['diff']:.4f} [{diff['lo']:.4f}, {diff['hi']:.4f}]")
RESULTS["mcnemar_keyword_vs_constant"] = {**mc, "paired_bootstrap_diff": diff}

ex5_a = np.array([1] * 162 + [0] * 38, bool)
ex5_b = np.array([1] * 150 + [0] * 12 + [1] * 5 + [0] * 33, bool)
print("Appendix 2, exercise 5:", M.mcnemar_exact(ex5_a, ex5_b))

# %% [markdown]
# ## 7. Caption metrics: reference points and blind caption baselines
#
# Before training any captioner it helps to know the scale of BLEU-4 / CIDEr-D on these datasets:
# * **human leave-one-out**: each human caption scored against the other 4 (an approximate ceiling; it uses 4
#   instead of 5 references, so it is slightly pessimistic);
# * **best constant caption** (blind): the one training caption that maximises corpus BLEU-4 when it is output for
#   every training image, then evaluated on val. Any captioner that "uses the image" must beat it clearly.
#
# Computed for Flickr30k (Part 2 alignment), the COCO scene captions of the RefCOCO images (Part 4, *describe the
# scene*) and the RefCOCO phrases (Part 4, *describe the object*, BLEU-4 part).

# %%
rng = np.random.default_rng(0)
cap_rows = []


def caption_reference_points(name, train_refs, val_refs, n_cand=600, n_fit=1000):
    fit_idx = rng.choice(len(train_refs), size=min(n_fit, len(train_refs)), replace=False)
    pool = [c for i in rng.choice(len(train_refs), size=n_cand, replace=False) for c in train_refs[i][:1]]
    best, best_train_bleu, top = BL.best_constant_caption(pool, [train_refs[i] for i in fit_idx])
    m = M.caption_metrics([best] * len(val_refs), val_refs)
    human = M.leave_one_out_human(val_refs)
    cap_rows.append({"dataset": name, "constant caption": best, "const BLEU-4": m["bleu4"],
                     "const CIDEr": m["cider"], "human BLEU-4": human["bleu4"], "human CIDEr": human["cider"]})
    return best


flickr_json = find_file("dataset_flickr30k.json")
if flickr_json is not None:
    fl = load_flickr30k_karpathy(flickr_json, "/")
    caption_reference_points("Flickr30k val", [r["captions"] for r in fl["train"]], [r["captions"] for r in fl["val"]])
if scene_caps:
    tr_ids = sorted(set(train.image_id) & set(scene_caps))
    va_ids = sorted(set(val.image_id) & set(scene_caps))
    caption_reference_points("COCO scene captions, RefCOCO val images",
                             [scene_caps[i] for i in tr_ids], [scene_caps[i] for i in va_ids])
tr_obj = train.groupby("ref_id").phrase.apply(list)
va_obj = val.groupby("ref_id").phrase.apply(list)
va_obj = va_obj[va_obj.str.len() >= 2]  # leave-one-out needs >= 2 phrases
caption_reference_points("RefCOCO phrases (describe the object), val", tr_obj.tolist(), va_obj.tolist(),
                         n_cand=800, n_fit=3000)
cap_table = pd.DataFrame(cap_rows).set_index("dataset")
display(cap_table.round(4))
RESULTS["caption_reference_points"] = cap_table.reset_index().to_dict("records")

# %% [markdown]
# CIDEr punishes a constant caption hard (its n-grams are frequent, so their IDF weight is low), BLEU-4 much less:
# a generic sentence such as "a man in a blue shirt ..." shares many 1–4-grams with any Flickr caption. This is
# why both metrics are reported, and why a captioner is judged against this blind number, not against zero.
#
# ## 8. Summary — the numbers every later result is read against

# %%
summary = pd.DataFrame([
    {"what": "find: constant box (train-fitted), val", "Acc@0.5": m_const["acc@0.5"], "mean IoU": m_const["mean_iou"],
     "95% CI (bootstrap over images)": ci_table.loc["constant box", "bootstrap images"]},
    {"what": "find: keyword constant boxes (text only), val", "Acc@0.5": m_kw["acc@0.5"], "mean IoU": m_kw["mean_iou"],
     "95% CI (bootstrap over images)": ci_table.loc["keyword boxes", "bootstrap images"]},
]).set_index("what")
display(summary.round(4))
display(cap_table[["const BLEU-4", "const CIDEr", "human BLEU-4", "human CIDEr"]].round(4))
save_results()
print("saved", OUT / "part1_results.json")
