"""Blind baselines: the best constant box (fitted on train), a phrase-keyword constant box, the best constant caption."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .metrics import _ngrams, tokenize


# --------------------------------------------------------------------------------------
# Constant boxes (normalised coordinates: IoU is invariant to per-axis scaling, so one box fits all image sizes)
# --------------------------------------------------------------------------------------


def _iou_matrix(cands: np.ndarray, gts: np.ndarray) -> np.ndarray:
    """(C, 4) x (N, 4) -> (C, N) IoU."""
    c = cands[:, None, :]
    g = gts[None, :, :]
    iw = np.clip(np.minimum(c[..., 2], g[..., 2]) - np.maximum(c[..., 0], g[..., 0]), 0, None)
    ih = np.clip(np.minimum(c[..., 3], g[..., 3]) - np.maximum(c[..., 1], g[..., 1]), 0, None)
    inter = iw * ih
    ac = (c[..., 2] - c[..., 0]) * (c[..., 3] - c[..., 1])
    ag = (g[..., 2] - g[..., 0]) * (g[..., 3] - g[..., 1])
    return inter / np.maximum(ac + ag - inter, 1e-12)


def _score(cands, gts, w, thr, chunk=256):
    out = np.empty(len(cands))
    for i in range(0, len(cands), chunk):
        out[i:i + chunk] = ((_iou_matrix(cands[i:i + chunk], gts) >= thr) * w).sum(1) / w.sum()
    return out


def _cxcywh_to_xyxy(p):
    p = np.atleast_2d(p)
    x1 = np.clip(p[:, 0] - p[:, 2] / 2, 0, 1)
    y1 = np.clip(p[:, 1] - p[:, 3] / 2, 0, 1)
    x2 = np.clip(p[:, 0] + p[:, 2] / 2, 0, 1)
    y2 = np.clip(p[:, 1] + p[:, 3] / 2, 0, 1)
    return np.stack([x1, y1, x2, y2], 1)


def fit_constant_box(gts: np.ndarray, weights=None, thr: float = 0.5, n_coarse: int = 8000, seed: int = 0,
                     n_grid: int = 13, refine_iters: int = 6) -> dict:
    """Constant box maximising Acc@thr on the training boxes (normalised xyxy).

    Coarse grid over (cx, cy, w, h) on a subsample, then coordinate-wise local search with a shrinking step on the
    full set, starting from the 5 best coarse candidates.
    """
    gts = np.asarray(gts, np.float64)
    w = np.ones(len(gts)) if weights is None else np.asarray(weights, np.float64)
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(gts), size=min(n_coarse, len(gts)), replace=False)
    centres = np.linspace(0.1, 0.9, n_grid)
    sizes = np.linspace(0.08, 1.0, n_grid)
    grid = np.array(np.meshgrid(centres, centres, sizes, sizes, indexing="ij")).reshape(4, -1).T
    coarse = _score(_cxcywh_to_xyxy(grid), gts[sub], w[sub], thr)
    starts = grid[np.argsort(-coarse)[:5]]
    best_p, best_s = None, -1.0
    for p in starts:
        p = p.copy()
        s = _score(_cxcywh_to_xyxy(p), gts, w, thr)[0]
        step = 0.04
        for _ in range(refine_iters):
            improved = True
            while improved:
                improved = False
                moves = []
                for k in range(4):
                    for d in (-step, step):
                        q = p.copy()
                        q[k] = np.clip(q[k] + d, 0.01, 1.0)
                        moves.append(q)
                moves = np.array(moves)
                sc = _score(_cxcywh_to_xyxy(moves), gts, w, thr)
                j = int(np.argmax(sc))
                if sc[j] > s + 1e-12:
                    p, s, improved = moves[j], sc[j], True
            step /= 2
        if s > best_s:
            best_p, best_s = p, s
    return {"box": _cxcywh_to_xyxy(best_p)[0], "cxcywh": best_p, "train_acc": float(best_s)}


SPATIAL_KEYS = [("left", {"left", "leftmost"}), ("right", {"right", "rightmost"}),
                ("middle", {"middle", "center", "centre"}), ("top", {"top", "upper", "above"}),
                ("bottom", {"bottom", "lower", "below"})]


def phrase_key(phrase: str) -> str:
    toks = set(tokenize(phrase))
    for name, words in SPATIAL_KEYS:
        if toks & words:
            return name
    return "other"


def fit_keyword_boxes(phrases, gts, thr: float = 0.5) -> dict:
    """Text-only blind baseline: one constant box per spatial keyword group of the phrase."""
    keys = np.array([phrase_key(p) for p in phrases])
    out = {}
    for k in np.unique(keys):
        m = keys == k
        out[k] = fit_constant_box(gts[m], thr=thr)
        out[k]["n"] = int(m.sum())
    return out


def predict_keyword_boxes(models: dict, phrases) -> np.ndarray:
    fallback = models["other"]["box"]
    return np.stack([models.get(phrase_key(p), {"box": fallback})["box"] for p in phrases])


# --------------------------------------------------------------------------------------
# Constant caption (blind captioning baseline), selected by corpus BLEU-4 on training images
# --------------------------------------------------------------------------------------


class ConstantCaptionScorer:
    """Fast corpus BLEU-4 of one candidate caption repeated for every image."""

    def __init__(self, references: list[list[str]], n_max: int = 4):
        self.n_max = n_max
        self.max_ref = []
        self.ref_lens = []
        for refs in references:
            toks = [tokenize(r) for r in refs]
            m = Counter()
            for t in toks:
                for k in range(1, n_max + 1):
                    for g, v in _ngrams(t, k).items():
                        m[g] = max(m[g], v)
            self.max_ref.append(m)
            self.ref_lens.append([len(t) for t in toks])

    def bleu4(self, caption: str) -> float:
        ct = tokenize(caption)
        L = len(ct)
        n_img = len(self.max_ref)
        cngs = [_ngrams(ct, k) for k in range(1, self.n_max + 1)]
        logs = 0.0
        for k, cng in enumerate(cngs, start=1):
            match = sum(min(v, m.get(g, 0)) for m in self.max_ref for g, v in cng.items())
            total = n_img * max(L - k + 1, 0)
            logs += math.log((match + 1e-15) / (total + 1e-9))
        ref_len = sum(min((abs(r - L), r) for r in rl)[1] for rl in self.ref_lens)
        cand_len = n_img * L
        bp = 1.0 if cand_len >= ref_len else math.exp(1 - ref_len / max(cand_len, 1e-9))
        return bp * math.exp(logs / self.n_max)


def best_constant_caption(candidates: list[str], references: list[list[str]]) -> tuple[str, float, list]:
    scorer = ConstantCaptionScorer(references)
    scored = sorted(((scorer.bleu4(c), c) for c in set(candidates)), reverse=True)
    return scored[0][1], scored[0][0], scored[:10]
