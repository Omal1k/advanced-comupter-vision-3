"""Sanity checks (unit tests) for the metrics: run with `pytest -q tests`."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vlm.metrics import (  # noqa: E402
    binomial_ci, bootstrap_ci_by_group, box_iou, box_to_grid, corpus_bleu, cider_d, flip_box_horizontal,
    format_box_digits, grid_to_box, grounding_metrics, mcnemar_exact, parse_box, swap_left_right,
)

GT = (60, 30, 160, 80)  # Appendix 2, exercise 2 (image 500 x 400)


# ---------------------------------------------------------------- IoU / hit
def test_perfect_box():
    assert box_iou(GT, GT) == pytest.approx(1.0)
    m = grounding_metrics([GT], [GT])
    assert m["acc@0.5"] == 1.0 and m["mean_iou"] == pytest.approx(1.0)


def test_shifted_box():
    # exercise 2.1: [10,10,110,60] vs [60,30,160,80]: inter 50x30 = 1500, union 5000+5000-1500 = 8500
    assert box_iou((10, 10, 110, 60), GT) == pytest.approx(1500 / 8500)
    # exercise 2.2: shifted 10 px right: inter 90x50 = 4500, union 5500 -> 0.818 (hit)
    shifted = (70, 30, 170, 80)
    assert box_iou(shifted, GT) == pytest.approx(4500 / 5500)
    assert grounding_metrics([shifted], [GT])["hit"][0]
    # exercise 2.3: small 20x20 box shifted 10 px: inter 10x20 = 200, union 600 -> 0.333 (miss)
    small = (200, 110, 220, 130)
    assert box_iou((210, 110, 230, 130), small) == pytest.approx(1 / 3)
    assert not grounding_metrics([(210, 110, 230, 130)], [small])["hit"][0]


def test_disjoint_and_degenerate():
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert box_iou((5, 5, 5, 9), (0, 0, 10, 10)) == 0.0  # zero area


def test_swapped_corners():
    p = parse_box("[160,80,60,30]")
    assert p.ok and p.swapped and p.box == (60, 30, 160, 80)
    p = parse_box("[60,80,160,30]")  # only y swapped
    assert p.ok and p.swapped and p.box == (60, 30, 160, 80)
    m = grounding_metrics([p.box], [GT])
    assert m["hit"][0] and m["mean_iou"] == pytest.approx(1.0)


def test_unparseable_answer_is_a_miss():
    for text in ["", "the lady on the left", "[12, 40, 300]", "<loc_1><loc_2>"]:
        p = parse_box(text)
        assert not p.ok and p.box is None
        m = grounding_metrics([p.box], [GT], valid=[p.ok])
        assert m["acc@0.5"] == 0.0 and m["mean_iou"] == 0.0 and m["parse_fail_rate"] == 1.0
    assert parse_box("the lady").reason == "no_numbers"
    assert parse_box("[12, 40, 300]").reason == "missing_numbers"


# ---------------------------------------------------------------- parser cases
def test_parser_extra_text_and_numbers():
    p = parse_box("The box is [120, 75, 320, 200].")
    assert p.ok and p.extra_text and not p.extra_numbers and p.box == (120, 75, 320, 200)
    p = parse_box("[120,75,320,200]")
    assert p.ok and not p.extra_text
    p = parse_box("[120,75,320,200] [1,2,3,4]")
    assert p.ok and p.extra_numbers and p.box == (120, 75, 320, 200)
    p = parse_box("[0,0,1200,999]")
    assert p.ok and p.clipped and p.box == (0, 0, 999, 999)
    p = parse_box("[10,10,10,50]")
    assert not p.ok and p.reason == "degenerate"
    p = parse_box("<loc_120><loc_75><loc_320><loc_200>", fmt="loc")
    assert p.ok and p.box == (120, 75, 320, 200)


def test_grid_round_trip():
    w, h = 500, 400
    g = box_to_grid(GT, w, h)
    assert g == (120, 75, 320, 200)  # exercise 2.4
    assert format_box_digits(g) == "[120,75,320,200]"
    back = grid_to_box(g, w, h)
    assert max(abs(a - b) for a, b in zip(back, GT)) <= max(w, h) / 2000 + 1e-9
    assert box_to_grid((0, 0, w, h), w, h) == (0, 0, 999, 999)


def test_flip_and_swap():
    assert flip_box_horizontal((10, 5, 30, 20), 100) == (70, 5, 90, 20)
    assert swap_left_right("left zebra next to the right one") == "right zebra next to the left one"
    assert swap_left_right("leftmost man") == "rightmost man"
    assert swap_left_right("bright light") == "bright light"


# ---------------------------------------------------------------- statistics
def test_mcnemar_exercise5():
    a = np.array([1] * 150 + [1] * 12 + [0] * 5 + [0] * 33, bool)
    b = np.array([1] * 150 + [0] * 12 + [1] * 5 + [0] * 33, bool)
    r = mcnemar_exact(a, b)
    assert (r["only_a"], r["only_b"]) == (12, 5)
    assert r["acc_a"] == pytest.approx(0.81) and r["acc_b"] == pytest.approx(0.775)
    assert r["p_value"] == pytest.approx(0.1435, abs=1e-4)  # not significant at 5%
    assert mcnemar_exact(a, a)["p_value"] == 1.0


def test_binomial_and_bootstrap():
    lo, hi = binomial_ci(162, 200, method="wald")
    assert lo == pytest.approx(0.81 - 1.96 * math.sqrt(0.81 * 0.19 / 200), abs=1e-3)
    # perfectly correlated phrases inside an image -> bootstrap over images is wider than the binomial interval
    rng = np.random.default_rng(0)
    img_hit = rng.random(300) < 0.5
    values = np.repeat(img_hit, 5).astype(float)
    groups = np.repeat(np.arange(300), 5)
    bs = bootstrap_ci_by_group(values, groups, n_boot=4000)
    blo, bhi = binomial_ci(int(values.sum()), len(values))
    assert (bs["hi"] - bs["lo"]) > 1.8 * (bhi - blo)
    # independent phrases (one per group) -> widths agree
    bs1 = bootstrap_ci_by_group(values[::5], np.arange(300), n_boot=4000)
    lo1, hi1 = binomial_ci(int(values[::5].sum()), 300)
    assert (bs1["hi"] - bs1["lo"]) == pytest.approx(hi1 - lo1, rel=0.15)


# ---------------------------------------------------------------- caption metrics vs coco-caption
def test_bleu_cider_against_pycocoevalcap():
    pytest.importorskip("pycocoevalcap")
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from vlm.metrics import tokenize

    refs = [["a man is riding a horse on the beach", "a person rides a brown horse", "man on a horse near the sea"],
            ["two dogs play in the snow", "a pair of dogs running through snow", "dogs playing outside in winter"],
            ["a woman in a red dress dances", "a lady dancing in red", "a woman is dancing on a stage"],
            ["children playing soccer in a park", "kids kick a ball on the grass", "a group of kids plays football"]]
    cands = ["a man riding a horse on a beach", "two dogs running in the snow", "a woman in red is dancing",
             "a group of children playing soccer"]
    gts = {i: [" ".join(tokenize(r)) for r in rs] for i, rs in enumerate(refs)}
    res = {i: [" ".join(tokenize(c))] for i, c in enumerate(cands)}
    ref_bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    ref_cider, _ = Cider().compute_score(gts, res)
    mine = corpus_bleu(cands, refs)
    assert mine["bleu4"] == pytest.approx(ref_bleu[3], abs=1e-6)
    assert mine["bleu1"] == pytest.approx(ref_bleu[0], abs=1e-6)
    assert cider_d(cands, refs) == pytest.approx(ref_cider, abs=1e-6)
