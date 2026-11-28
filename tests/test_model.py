"""Shape / masking tests of the VLM with tiny random encoder and LM (no weights downloaded except the tokenizer)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vlm.model import VLM, pixel_shuffle  # noqa: E402

LM = "HuggingFaceTB/SmolLM2-360M-Instruct"


def test_pixel_shuffle_shapes_and_content():
    x = torch.arange(2 * 16 * 3, dtype=torch.float32).view(2, 16, 3)  # 4x4 grid, D=3
    y = pixel_shuffle(x, 2)
    assert y.shape == (2, 4, 12)
    # first output token = top-left 2x2 block: patches 0, 1, 4, 5
    assert torch.equal(y[0, 0], torch.cat([x[0, 0], x[0, 1], x[0, 4], x[0, 5]]))
    assert pixel_shuffle(torch.zeros(1, 1024, 768), 4).shape == (1, 64, 12288)


@pytest.fixture(scope="module", params=[None, {"r": 4, "alpha": 8}])
def tiny(request):
    cfg = {"encoder": "tiny", "lm": LM, "tiny": True, "connector": {"type": "ps_mlp", "k": 4, "hidden": 32},
           "lora": request.param}
    return VLM(cfg).setup_device("cpu")


def test_layout_and_loss_mask(tiny):
    ids, labels, img = tiny.encode_example("Describe this image.", "A dog runs.")
    assert sum(img) == tiny.n_image_tokens == 4  # 128/16 = 8 patches per side, k=4 -> 2x2 tokens
    n_ans = sum(l != -100 for l in labels)
    assert n_ans == len(tiny.tok("A dog runs.", add_special_tokens=False).input_ids) + 1  # + <|im_end|>
    assert labels[-1] == tiny.eos_id
    ids0, _, img0 = tiny.encode_example("Describe this image.", "A dog runs.", with_image=False)
    assert len(ids0) == len(ids) - 4 and not any(img0)


def test_forward_backward_and_generate(tiny):
    pv = torch.randn(3, 3, 128, 128)
    b = tiny.collate([tiny.encode_example("Describe.", t) for t in ["a cat", "two dogs play", "x"]])
    loss = tiny(b, pixel_values=pv)
    loss.backward()
    grads = [p.grad for _, p in tiny.trainable_parameters()]
    assert all(g is not None for g in grads)
    assert all(p.grad is None for p in tiny.encoder.parameters())
    s, k = tiny(b, pixel_values=pv, reduction="per_example")
    assert torch.allclose(s.sum() / k.sum(), loss, atol=1e-5)
    for corr in ["other", "permute", "zeros"]:
        assert torch.isfinite(tiny(b, pixel_values=pv, corruption=corr))
    g = tiny.collate([tiny.encode_example("Describe.", None) for _ in range(3)], side="left")
    out = tiny.generate(g, pixel_values=pv, max_new_tokens=5)
    assert len(out) == 3 and all(isinstance(t, str) for t in out)


def test_left_padding_generation_matches_single(tiny):
    """Batched left-padded greedy decoding must give the same tokens as decoding each prompt alone."""
    tiny.eval()
    prompts = ["Hi", "Write a long sentence about the sea and the sky"]
    enc = [tiny.encode_text_only(p) for p in prompts]
    _, batched = tiny.generate(tiny.collate(enc, side="left"), max_new_tokens=6, return_ids=True)
    for e, row in zip(enc, batched):
        _, single = tiny.generate(tiny.collate([e], side="left"), max_new_tokens=6, return_ids=True)
        assert single[0] == row[: len(single[0])]


def test_text_kl(tiny):
    r = tiny.text_kl(["Hello there", "What is 2+2?"], max_new_tokens=4)
    if tiny.use_lora:  # B = 0 at init -> identical model, KL = 0
        assert r["kl_per_token"] == pytest.approx(0.0, abs=1e-6) and r["top1_agreement"] == 1.0
    else:
        assert r["kl_per_token"] == 0.0
