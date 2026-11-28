"""Metrics and statistics for the three tasks of the assignment.

Find the object      : IoU, Acc@0.5, mean IoU, parse-failure rate (box parser below).
Describe the object  : re-grounding accuracy (= Acc@0.5 of a fixed finder on the generated phrase) + BLEU-4.
Describe the scene   : BLEU-4 and CIDEr-D against the reference captions.
Statistics           : naive binomial intervals, bootstrap over images (cluster bootstrap), McNemar exact test.

Boxes are always (x1, y1, x2, y2). "grid" means integer coordinates on the 0..999 grid, x' = floor(1000 * x / W).
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

GRID = 1000  # 0..999

# --------------------------------------------------------------------------------------
# Boxes
# --------------------------------------------------------------------------------------


def box_iou(a, b) -> np.ndarray:
    """IoU of boxes in (x1, y1, x2, y2); broadcasts over leading dims. Degenerate boxes give 0."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ix1 = np.maximum(a[..., 0], b[..., 0])
    iy1 = np.maximum(a[..., 1], b[..., 1])
    ix2 = np.minimum(a[..., 2], b[..., 2])
    iy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = np.clip(a[..., 2] - a[..., 0], 0, None) * np.clip(a[..., 3] - a[..., 1], 0, None)
    area_b = np.clip(b[..., 2] - b[..., 0], 0, None) * np.clip(b[..., 3] - b[..., 1], 0, None)
    union = area_a + area_b - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / np.where(union > 0, union, 1.0), 0.0)


def box_to_grid(box, width: float, height: float) -> tuple[int, int, int, int]:
    """Pixel box -> integer 0..999 grid, x' = floor(1000 x / W) (clipped to 999)."""
    x1, y1, x2, y2 = box
    g = [
        math.floor(GRID * x1 / width),
        math.floor(GRID * y1 / height),
        math.floor(GRID * x2 / width),
        math.floor(GRID * y2 / height),
    ]
    return tuple(int(min(max(v, 0), GRID - 1)) for v in g)


def grid_to_box(g, width: float, height: float) -> tuple[float, float, float, float]:
    """Inverse of box_to_grid. Each grid cell is decoded to its centre, so the rounding error is <= W/2000."""
    x1, y1, x2, y2 = g
    return (
        (x1 + 0.5) * width / GRID,
        (y1 + 0.5) * height / GRID,
        (x2 + 0.5) * width / GRID,
        (y2 + 0.5) * height / GRID,
    )


def format_box_digits(g) -> str:
    """Text format of a grid box: '[x1,y1,x2,y2]' (each digit is one SmolLM2 token)."""
    return "[" + ",".join(str(int(v)) for v in g) + "]"


def format_box_loc_tokens(g) -> str:
    """Location-token format: '<loc_x1><loc_y1><loc_x2><loc_y2>' (4 new vocabulary tokens)."""
    return "".join(f"<loc_{int(v)}>" for v in g)


@dataclass
class ParsedBox:
    box: tuple | None  # grid box with ordered corners, None if the answer is not a valid box
    ok: bool
    reason: str  # ok | no_numbers | missing_numbers | degenerate
    extra_text: bool  # anything besides the box (words, extra numbers)
    extra_numbers: bool  # more than 4 numbers (the first 4 are used)
    swapped: bool  # x1 > x2 or y1 > y2 (corners were re-ordered)
    clipped: bool  # a value outside 0..999 was clipped
    n_numbers: int

    def as_dict(self) -> dict:
        return asdict(self)


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_LOC_RE = re.compile(r"<loc_(\d+)>")
_BOX_RE = re.compile(r"\[?\s*-?\d+(?:\.\d+)?(?:\s*[, ]\s*-?\d+(?:\.\d+)?){3}\s*\]?")


def parse_box(text: str, fmt: str = "digits") -> ParsedBox:
    """Parse a generated answer into a grid box.

    Handles: extra text around the box, more than 4 numbers (first 4 used), missing numbers (< 4 -> invalid),
    swapped corners (re-ordered), values outside 0..999 (clipped), zero-area boxes (invalid).
    fmt = "digits" for '[x1,y1,x2,y2]' text or "loc" for '<loc_i>' tokens.
    """
    text = text or ""
    if fmt == "loc":
        nums = [float(v) for v in _LOC_RE.findall(text)]
        rest = _LOC_RE.sub("", text)
    else:
        nums = [float(v) for v in _NUM_RE.findall(text)]
        m = _BOX_RE.search(text)
        rest = (text[: m.start()] + text[m.end():]) if m else _NUM_RE.sub("", text)
    extra_text = bool(re.sub(r"[\s\[\]\(\),.;:]+", "", rest)) or len(nums) > 4
    n = len(nums)
    if n == 0:
        return ParsedBox(None, False, "no_numbers", extra_text, False, False, False, 0)
    if n < 4:
        return ParsedBox(None, False, "missing_numbers", extra_text, False, False, False, n)
    x1, y1, x2, y2 = nums[:4]
    clipped = any(v < 0 or v > GRID - 1 for v in (x1, y1, x2, y2))
    x1, y1, x2, y2 = (min(max(v, 0.0), GRID - 1.0) for v in (x1, y1, x2, y2))
    swapped = x1 > x2 or y1 > y2
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    if x2 <= x1 or y2 <= y1:
        return ParsedBox((x1, y1, x2, y2), False, "degenerate", extra_text, n > 4, swapped, clipped, n)
    return ParsedBox((x1, y1, x2, y2), True, "ok", extra_text, n > 4, swapped, clipped, n)


def parse_stats(parsed: list[ParsedBox]) -> dict:
    """How often each parser case happens (shares over all answers)."""
    n = max(len(parsed), 1)
    reasons = Counter(p.reason for p in parsed)
    return {
        "n": len(parsed),
        "parse_fail_rate": sum(not p.ok for p in parsed) / n,
        **{f"reason_{k}": v / n for k, v in sorted(reasons.items())},
        "extra_text_rate": sum(p.extra_text for p in parsed) / n,
        "extra_numbers_rate": sum(p.extra_numbers for p in parsed) / n,
        "swapped_rate": sum(p.swapped for p in parsed) / n,
        "clipped_rate": sum(p.clipped for p in parsed) / n,
    }


def grounding_metrics(pred_boxes, gt_boxes, valid=None, thr: float = 0.5) -> dict:
    """Acc@thr, mean IoU, parse-failure rate. Invalid predictions count as IoU 0 / miss.

    pred_boxes, gt_boxes: (N, 4) arrays in the same coordinate system (pixels or normalised).
    valid: (N,) bool, False where the answer could not be parsed into a valid box.
    """
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    n = len(gt)
    valid = np.ones(n, bool) if valid is None else np.asarray(valid, bool)
    pred = np.zeros_like(gt)
    if n:
        pb = [p if (v and p is not None) else (0, 0, 0, 0) for p, v in zip(pred_boxes, valid)]
        pred = np.asarray(pb, dtype=np.float64).reshape(-1, 4)
    iou = np.where(valid, box_iou(pred, gt), 0.0)
    hit = iou >= thr
    return {
        "n": int(n),
        f"acc@{thr}": float(hit.mean()) if n else float("nan"),
        "mean_iou": float(iou.mean()) if n else float("nan"),
        "parse_fail_rate": float((~valid).mean()) if n else float("nan"),
        "iou": iou,
        "hit": hit,
    }


# --------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------


def binomial_ci(k: int, n: int, alpha: float = 0.05, method: str = "wilson") -> tuple[float, float]:
    """Naive binomial interval that treats every example as independent."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    z = stats.norm.ppf(1 - alpha / 2)
    if method == "wald":
        h = z * math.sqrt(p * (1 - p) / n)
        return (max(0.0, p - h), min(1.0, p + h))
    if method == "wilson":
        den = 1 + z**2 / n
        c = (p + z**2 / (2 * n)) / den
        h = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
        return (max(0.0, c - h), min(1.0, c + h))
    if method == "exact":  # Clopper-Pearson
        lo = stats.beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
        hi = stats.beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
        return (float(lo), float(hi))
    raise ValueError(method)


def _group_sums(values, groups):
    values = np.asarray(values, dtype=np.float64)
    _, gidx = np.unique(np.asarray(groups), return_inverse=True)
    sums = np.bincount(gidx, weights=values)
    counts = np.bincount(gidx).astype(np.float64)
    return sums, counts


def bootstrap_ci_by_group(values, groups, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0,
                          return_samples: bool = False):
    """Cluster bootstrap: resample *images* (groups) with replacement, statistic = pooled mean over all examples.

    Phrases of one image are correlated (same image, often the same object), so the effective sample size is
    closer to the number of images than to the number of phrases; this interval is therefore wider than the
    naive binomial one.
    """
    sums, counts = _group_sums(values, groups)
    g = len(sums)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(g, np.full(g, 1.0 / g), size=n_boot).astype(np.float64)  # (B, G) resample counts
    samples = (w @ sums) / (w @ counts)
    lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    est = sums.sum() / counts.sum()
    out = {"estimate": float(est), "lo": float(lo), "hi": float(hi), "n_groups": int(g), "n": int(counts.sum())}
    if return_samples:
        out["samples"] = samples
    return out


def paired_bootstrap_diff_by_group(values_a, values_b, groups, n_boot: int = 10000, alpha: float = 0.05,
                                   seed: int = 0) -> dict:
    """Bootstrap over images of the difference mean(a) - mean(b) on the same examples."""
    sa, counts = _group_sums(values_a, groups)
    sb, _ = _group_sums(values_b, groups)
    g = len(sa)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(g, np.full(g, 1.0 / g), size=n_boot).astype(np.float64)
    d = (w @ (sa - sb)) / (w @ counts)
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return {"diff": float((sa - sb).sum() / counts.sum()), "lo": float(lo), "hi": float(hi)}


def mcnemar_exact(hit_a, hit_b) -> dict:
    """McNemar's exact test on paired binary outcomes.

    Only the discordant pairs carry information: b = #(A right, B wrong), c = #(A wrong, B right).
    Under H0 (equal accuracy) b ~ Bin(b + c, 0.5); the two-sided p-value is 2 * P(X <= min(b, c)), capped at 1.
    """
    a = np.asarray(hit_a, bool)
    bb = np.asarray(hit_b, bool)
    both = int((a & bb).sum())
    only_a = int((a & ~bb).sum())
    only_b = int((~a & bb).sum())
    neither = int((~a & ~bb).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else min(1.0, 2.0 * stats.binom.cdf(min(only_a, only_b), n, 0.5))
    return {"both": both, "only_a": only_a, "only_b": only_b, "neither": neither, "n_discordant": n,
            "acc_a": float(a.mean()), "acc_b": float(bb.mean()), "p_value": float(p)}


# --------------------------------------------------------------------------------------
# Caption metrics: BLEU-4 and CIDEr-D (re-implementations of coco-caption, checked against pycocoevalcap)
# --------------------------------------------------------------------------------------

_TOK_RE = re.compile(r"[a-z0-9]+")


def tokenize(s: str) -> list[str]:
    """Lower-case, drop punctuation (close to the PTB tokenizer used by coco-caption, without Java)."""
    return _TOK_RE.findall(s.lower())


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _all_ngrams(tokens, n_max=4):
    c = Counter()
    for k in range(1, n_max + 1):
        c.update(_ngrams(tokens, k))
    return c


def corpus_bleu(candidates: list[str], references: list[list[str]], n_max: int = 4) -> dict:
    """Corpus BLEU as in coco-caption: clipped n-gram counts summed over the corpus, brevity penalty with the
    closest reference length. Returns BLEU-1..n_max."""
    match = np.zeros(n_max)
    total = np.zeros(n_max)
    cand_len = 0
    ref_len = 0
    for cand, refs in zip(candidates, references):
        ct = tokenize(cand)
        rts = [tokenize(r) for r in refs]
        cand_len += len(ct)
        # closest reference length, ties -> shorter
        ref_len += min((abs(len(r) - len(ct)), len(r)) for r in rts)[1]
        for k in range(1, n_max + 1):
            cng = _ngrams(ct, k)
            max_ref = Counter()
            for r in rts:
                for g, v in _ngrams(r, k).items():
                    max_ref[g] = max(max_ref[g], v)
            match[k - 1] += sum(min(v, max_ref[g]) for g, v in cng.items())
            total[k - 1] += max(len(ct) - k + 1, 0)
    tiny, small = 1e-15, 1e-9
    bp = 1.0 if cand_len >= ref_len else math.exp(1 - ref_len / max(cand_len, small))
    out = {}
    logs = 0.0
    for k in range(1, n_max + 1):
        logs += math.log((match[k - 1] + tiny) / (total[k - 1] + small))
        out[f"bleu{k}"] = float(bp * math.exp(logs / k))
    out["bp"] = bp
    out["ratio"] = cand_len / max(ref_len, 1)
    return out


def bleu4(candidates, references) -> float:
    return corpus_bleu(candidates, references)["bleu4"]


def cider_d(candidates: list[str], references: list[list[str]], n_max: int = 4, sigma: float = 6.0,
            return_per_example: bool = False):
    """CIDEr-D (coco-caption): TF-IDF n-gram cosine with clipping and a Gaussian length penalty, x10.
    Document frequencies are computed over the reference sets of the evaluated corpus."""
    crefs = [[_all_ngrams(tokenize(r), n_max) for r in refs] for refs in references]
    ccands = [_all_ngrams(tokenize(c), n_max) for c in candidates]
    df = Counter()
    for refs in crefs:
        for g in set(g for r in refs for g in r):
            df[g] += 1
    log_n = math.log(float(len(crefs)))

    def vec(cnts):
        v = [defaultdict(float) for _ in range(n_max)]
        norm = [0.0] * n_max
        length = 0
        for g, tf in cnts.items():
            k = len(g) - 1
            v[k][g] = float(tf) * (log_n - math.log(max(1.0, df[g])))
            norm[k] += v[k][g] ** 2
            if k == 1:
                length += tf
        return v, [math.sqrt(x) for x in norm], length

    def sim(vh, vr, nh, nr, lh, lr):
        delta = float(lh - lr)
        val = np.zeros(n_max)
        for k in range(n_max):
            for g in vh[k]:
                val[k] += min(vh[k][g], vr[k][g]) * vr[k][g]
            if nh[k] != 0 and nr[k] != 0:
                val[k] /= nh[k] * nr[k]
            val[k] *= math.e ** (-(delta**2) / (2 * sigma**2))
        return val

    scores = []
    for cand, refs in zip(ccands, crefs):
        vh, nh, lh = vec(cand)
        s = np.zeros(n_max)
        for r in refs:
            vr, nr, lr = vec(r)
            s += sim(vh, vr, nh, nr, lh, lr)
        scores.append(float(np.mean(s) / len(refs) * 10.0))
    scores = np.asarray(scores)
    if return_per_example:
        return float(scores.mean()), scores
    return float(scores.mean())


def caption_metrics(candidates, references) -> dict:
    b = corpus_bleu(candidates, references)
    c, per = cider_d(candidates, references, return_per_example=True)
    return {"bleu4": b["bleu4"], "bleu1": b["bleu1"], "cider": c, "bp": b["bp"], "len_ratio": b["ratio"],
            "mean_len": float(np.mean([len(tokenize(x)) for x in candidates])) if candidates else 0.0,
            "cider_per_example": per}


def leave_one_out_human(references: list[list[str]]) -> dict:
    """Human agreement reference point: each reference caption scored against the remaining ones."""
    out = []
    for j in range(min(len(r) for r in references)):
        cands = [r[j] for r in references]
        refs = [r[:j] + r[j + 1:] for r in references]
        m = caption_metrics(cands, refs)
        out.append((m["bleu4"], m["cider"]))
    arr = np.asarray(out)
    return {"bleu4": float(arr[:, 0].mean()), "cider": float(arr[:, 1].mean())}


# --------------------------------------------------------------------------------------
# Spatial words (flip test / error analysis)
# --------------------------------------------------------------------------------------

SPATIAL_WORDS = {
    "left", "right", "middle", "center", "centre", "top", "bottom", "upper", "lower", "front", "back", "behind",
    "closest", "nearest", "far", "farthest", "furthest", "near", "close", "corner", "edge", "side", "above",
    "below", "under", "next", "leftmost", "rightmost", "first", "second", "third", "last", "background",
    "foreground",
}
LEFT_RIGHT = {"left": "right", "right": "left", "leftmost": "rightmost", "rightmost": "leftmost"}


def has_spatial_word(phrase: str) -> bool:
    return any(t in SPATIAL_WORDS for t in tokenize(phrase))


def has_left_right(phrase: str) -> bool:
    return any(t in LEFT_RIGHT for t in tokenize(phrase))


def swap_left_right(phrase: str) -> str:
    return re.sub(r"\b(leftmost|rightmost|left|right)\b", lambda m: LEFT_RIGHT[m.group(1)], phrase)


def flip_box_horizontal(box, width: float):
    x1, y1, x2, y2 = box
    return (width - x2, y1, width - x1, y2)
