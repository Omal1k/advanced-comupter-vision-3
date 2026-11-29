from __future__ import annotations

import sys

import lightning as L
import torch
import torch.nn.functional as F
from PIL import Image

from vlm.data import IMAGE_MEAN, IMAGE_STD, load_image, to_pixel_values
from vlm.evaluate import LOSS_CONDITIONS, evaluate_batch, summarize
from vlm.model import CHAT_ASSISTANT, CHAT_USER, END, VLM


class ReadyVLM(L.LightningModule):
    collate = VLM.collate

    def __init__(self, repo_id: str, nanovlm_dir: str, prompt: str, max_new_tokens: int = 40):
        super().__init__()
        sys.path.insert(0, str(nanovlm_dir))
        from models.vision_language_model import VisionLanguageModel

        self.m = VisionLanguageModel.from_pretrained(repo_id).eval()
        self.tok = self.m.tokenizer
        self.image_size = self.m.cfg.vit_img_size
        self.n_image_tokens = self.m.cfg.mp_image_token_length
        self.image_id = self.tok.image_token_id
        self.global_id = self.tok.convert_tokens_to_ids(self.tok.global_image_token)
        self.eos_id = self.tok.convert_tokens_to_ids(END)
        self.pad_id = self.tok.pad_token_id
        self._user_ids = self.tok(CHAT_USER, add_special_tokens=False).input_ids
        self._asst_ids = self.tok(CHAT_ASSISTANT, add_special_tokens=False).input_ids
        g = torch.Generator().manual_seed(1234)
        self.register_buffer("token_perm", torch.randperm(self.n_image_tokens, generator=g), persistent=False)
        self.prompt = prompt
        self.max_new_tokens = max_new_tokens
        self.split, self.items = None, None

    def setup_device(self, device):
        self.to(device)
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        self.m.vision_encoder.eval()
        return self

    def param_report(self) -> dict:
        def count(module):
            return sum(p.numel() for p in module.parameters())

        return {"encoder": count(self.m.vision_encoder), "connector": count(self.m.MP), "lm": count(self.m.decoder),
                "total": count(self.m), "image_tokens": self.n_image_tokens}

    def check_preprocessing(self, path) -> dict:
        from data.processors import get_image_processor

        img = Image.open(path).convert("RGB")
        default_views, default_grid = get_image_processor(self.m.cfg.max_img_size, self.image_size,
                                                          self.m.cfg.resize_to_max_side_len)(img)
        views, grid = get_image_processor(self.image_size, self.image_size, True)(img)
        ours = to_pixel_values(load_image(path, self.image_size)) * IMAGE_STD + IMAGE_MEAN
        ids = self.encode_example("x", None)[0]
        return {"default_grid": list(default_grid), "default_views": len(default_views),
                "default_image_tokens": len(default_views) * self.n_image_tokens,
                "grid": list(grid), "views": len(views), "image_tokens": sum(i == self.image_id for i in ids),
                "max_abs_diff_vs_nanovlm_processor": float((views[0] - ours).abs().max())}

    def encode_example(self, prompt: str, answer: str | None, with_image: bool = True):
        img_ids = [self.global_id] + [self.image_id] * self.n_image_tokens if with_image else []
        ids = self._user_ids + img_ids + self.tok(prompt, add_special_tokens=False).input_ids + self._asst_ids
        labels = [-100] * len(ids)
        if answer is not None:
            a_ids = self.tok(answer, add_special_tokens=False).input_ids + [self.eos_id]
            ids += a_ids
            labels += a_ids
        return ids, labels, [i == self.image_id for i in ids]

    @torch.no_grad()
    def encode_images(self, pixel_values):
        assert pixel_values.shape[1:] == (3, self.image_size, self.image_size), "one 512x512 view per photo"
        return self.m.vision_encoder(pixel_values.to(self.device) * IMAGE_STD + IMAGE_MEAN)

    def embeds(self, batch, feats=None, corruption=None):
        emb = self.m.decoder.token_embedding(batch["input_ids"].to(self.device))
        mask = batch["image_mask"].to(self.device)
        if mask.any():
            if corruption == "other":
                feats = feats.roll(1, dims=0)
            x = self.m.MP(feats)
            if corruption == "permute":
                x = x[:, self.token_perm]
            assert x.shape[:2] == (emb.shape[0], self.n_image_tokens), "64 image tokens per photo"
            assert bool((mask.sum(1) == self.n_image_tokens).all()), "64 image positions per prompt"
            emb = emb.masked_scatter(mask.unsqueeze(-1), x.to(emb.dtype))
        return emb

    def forward(self, batch, feats=None, corruption=None, reduction="per_example"):
        h, _ = self.m.decoder(self.embeds(batch, feats, corruption))
        labels = batch["labels"].to(self.device)[:, 1:]
        sel = labels != -100
        logits = self.m.decoder.head(h[:, :-1][sel]).float()
        tok_loss = F.cross_entropy(logits, labels[sel], reduction="none")
        rows = sel.nonzero()[:, 0]
        sums = torch.zeros(labels.shape[0], device=tok_loss.device).index_add_(0, rows, tok_loss)
        return sums, sel.sum(1)

    @torch.no_grad()
    def generate(self, batch, feats=None, corruption=None, max_new_tokens: int = 40):
        assert bool(batch["attention_mask"].all()), "nanoVLM uses the same positions for every row: no padding"
        emb = self.embeds(batch, feats, corruption)
        h, kv = self.m.decoder(emb)
        pos = emb.shape[1]
        nxt = self.m.decoder.head(h[:, -1]).argmax(-1)
        done = torch.zeros_like(nxt, dtype=torch.bool)
        toks = []
        for _ in range(max_new_tokens):
            toks.append(nxt)
            done |= nxt == self.eos_id
            if done.all():
                break
            h, kv = self.m.decoder(self.m.decoder.token_embedding(nxt[:, None]), kv_cache=kv, start_pos=pos)
            pos += 1
            nxt = self.m.decoder.head(h[:, -1]).argmax(-1)
        texts = []
        for row in torch.stack(toks, 1).tolist():
            if self.eos_id in row:
                row = row[: row.index(self.eos_id)]
            texts.append(self.tok.decode(row, skip_special_tokens=True).strip())
        return texts

    def on_test_epoch_start(self):
        self.zero_feats = None
        self.sums = {c: 0.0 for c in LOSS_CONDITIONS}
        self.n_tokens = 0
        self.split_preds = []

    def test_step(self, batch, batch_idx):
        pv, idx = batch
        if self.zero_feats is None:
            self.zero_feats = self.encode_images(torch.zeros(1, 3, self.image_size, self.image_size))
        preds, n = evaluate_batch(self, pv, idx, self.items, self.prompt, self.zero_feats, self.sums,
                                  self.max_new_tokens)
        self.split_preds += preds
        self.n_tokens += n

    def on_test_epoch_end(self):
        self.split_metrics = summarize(self.split_preds, self.sums, self.n_tokens)
        self.log_dict({f"{self.split}/{k}": float(v) for k, v in self.split_metrics.items()})

    @torch.no_grad()
    def text_kl(self, prompts: list[str], lm_name: str, max_new_tokens: int = 48) -> dict:
        from transformers import AutoModelForCausalLM

        ref = AutoModelForCausalLM.from_pretrained(lm_name).to(self.device).eval()
        vocab = ref.config.vocab_size
        kl, agree, n_tok, exact, examples = 0.0, 0, 0, 0, []
        for p in prompts:
            ids = self.encode_example(p, None, with_image=False)[0]
            x = torch.tensor([ids], device=self.device)
            out = ref.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=max_new_tokens,
                               do_sample=False, eos_token_id=self.eos_id, pad_token_id=self.eos_id)
            r = out[0, len(ids):].tolist()
            r = r[: r.index(self.eos_id) + 1] if self.eos_id in r else r
            orig = self.tok.decode([t for t in r if t != self.eos_id], skip_special_tokens=True).strip()
            new = self.generate(self.collate([(ids, [-100] * len(ids), [False] * len(ids))]),
                                max_new_tokens=max_new_tokens)[0]
            exact += orig == new
            if len(examples) < 5:
                examples.append({"prompt": p, "orig": orig, "new": new})
            full = torch.tensor([ids + r], device=self.device)
            lp_old = F.log_softmax(ref(full).logits[0, len(ids) - 1:-1, :vocab].float(), -1)
            h, _ = self.m.decoder(self.m.decoder.token_embedding(full))
            lp_new = F.log_softmax(self.m.decoder.head(h[0, len(ids) - 1:-1])[:, :vocab].float(), -1)
            kl += F.kl_div(lp_new, lp_old, log_target=True, reduction="sum").item()
            agree += int((lp_new.argmax(-1) == lp_old.argmax(-1)).sum())
            n_tok += len(r)
        del ref
        return {"kl_per_token": kl / max(n_tok, 1), "top1_agreement": agree / max(n_tok, 1),
                "exact_match": exact / len(prompts), "n_prompts": len(prompts), "n_tokens": n_tok,
                "examples": examples}
