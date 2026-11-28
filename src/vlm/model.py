"""VLM = frozen SigLIP 2 image encoder -> connector (new, random init) -> SmolLM2 (frozen or LoRA).

Interfaces for SigLIP 2-B/16-512 + pixel shuffle k=4 + SmolLM2-360M:
    pixels (B, 3, 512, 512) -> encoder (B, 32*32=1024, 768) -> pixel shuffle (B, 64, 768*16=12288)
    -> projection (B, 64, 960) -> spliced into the LM input embeddings at the <image> positions.
"""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CHAT_USER = "<|im_start|>user\n"
CHAT_ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n"
END = "<|im_end|>"

# --------------------------------------------------------------------------------------
# Connectors
# --------------------------------------------------------------------------------------


def pixel_shuffle(x: torch.Tensor, k: int) -> torch.Tensor:
    """(B, s*s, D) -> (B, (s/k)^2, D*k^2): every k x k block of neighbouring patches is concatenated (lossless)."""
    b, n, d = x.shape
    s = int(math.isqrt(n))
    assert s * s == n and s % k == 0, f"{n} patches cannot be pixel-shuffled with k={k}"
    x = x.view(b, s // k, k, s // k, k, d).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(b, (s // k) ** 2, d * k * k)


class PixelShuffleLinear(nn.Module):
    """Baseline = the connector of nanoVLM: pixel shuffle (k=4) + one linear layer without bias."""

    def __init__(self, d_vis: int, d_lm: int, k: int = 4):
        super().__init__()
        self.k = k
        self.proj = nn.Linear(d_vis * k * k, d_lm, bias=False)

    def forward(self, feats):
        return self.proj(pixel_shuffle(feats, self.k))


class PixelShuffleMLP(nn.Module):
    """Pixel shuffle + LayerNorm + 2-layer MLP with GELU (LLaVA-1.5-style projector on shuffled patches)."""

    def __init__(self, d_vis: int, d_lm: int, k: int = 4, hidden: int = 2048):
        super().__init__()
        self.k = k
        self.norm = nn.LayerNorm(d_vis * k * k)
        self.fc1 = nn.Linear(d_vis * k * k, hidden)
        self.fc2 = nn.Linear(hidden, d_lm)

    def forward(self, feats):
        x = self.norm(pixel_shuffle(feats, self.k))
        return self.fc2(F.gelu(self.fc1(x)))


def build_connector(cfg: dict, d_vis: int, d_lm: int) -> nn.Module:
    kind = cfg["type"]
    if kind == "ps_linear":
        return PixelShuffleLinear(d_vis, d_lm, k=cfg.get("k", 4))
    if kind == "ps_mlp":
        return PixelShuffleMLP(d_vis, d_lm, k=cfg.get("k", 4), hidden=cfg.get("hidden", 2048))
    raise ValueError(f"unknown connector {kind}")


# --------------------------------------------------------------------------------------
# Loading the pretrained parts
# --------------------------------------------------------------------------------------


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None:
        tok.pad_token = END
    return tok


def load_encoder(name: str, tiny: bool = False):
    from transformers import SiglipVisionConfig, SiglipVisionModel

    if tiny:  # random tiny encoder for unit tests (no download)
        cfg = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                 image_size=128, patch_size=16)
        return SiglipVisionModel(cfg)
    return SiglipVisionModel.from_pretrained(name)


def load_lm(name: str, vocab_size: int | None = None, tiny: bool = False):
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

    if tiny:
        cfg = LlamaConfig(vocab_size=vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
        return LlamaForCausalLM(cfg)
    return AutoModelForCausalLM.from_pretrained(name)


# --------------------------------------------------------------------------------------
# The VLM
# --------------------------------------------------------------------------------------


class VLM(nn.Module):
    def __init__(self, cfg: dict):
        """cfg = {"encoder", "lm", "connector": {...}, "lora": {...} | None, "tiny": bool}"""
        super().__init__()
        self.cfg = cfg
        tiny = cfg.get("tiny", False)
        self.tok = load_tokenizer(cfg["lm"])
        self.encoder = load_encoder(cfg["encoder"], tiny=tiny)
        lm = load_lm(cfg["lm"], vocab_size=len(self.tok), tiny=tiny)
        d_vis = self.encoder.config.hidden_size
        d_lm = lm.config.hidden_size
        self.connector = build_connector(cfg["connector"], d_vis, d_lm)
        n_side = self.encoder.config.image_size // self.encoder.config.patch_size
        self.image_size = self.encoder.config.image_size
        self.n_image_tokens = (n_side // cfg["connector"].get("k", 4)) ** 2

        for p in self.encoder.parameters():
            p.requires_grad_(False)
        for p in lm.parameters():
            p.requires_grad_(False)
        self.use_lora = bool(cfg.get("lora"))
        if self.use_lora:
            from peft import LoraConfig, get_peft_model

            lc = cfg["lora"]
            lm = get_peft_model(lm, LoraConfig(
                r=lc.get("r", 16), lora_alpha=lc.get("alpha", 32), lora_dropout=lc.get("dropout", 0.05),
                target_modules=lc.get("target_modules",
                                      ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
                bias="none"))
        self.lm = lm
        base = lm.get_base_model() if self.use_lora else lm
        self.body = base.model  # decoder stack (LoRA layers are injected in place)
        self.lm_head = base.lm_head
        self.embed = base.get_input_embeddings()
        g = torch.Generator().manual_seed(1234)
        self.register_buffer("token_perm", torch.randperm(self.n_image_tokens, generator=g), persistent=False)

        self.eos_id = self.tok.convert_tokens_to_ids(END)
        self.pad_id = self.tok.pad_token_id
        self._user_ids = self.tok(CHAT_USER, add_special_tokens=False).input_ids
        self._asst_ids = self.tok(CHAT_ASSISTANT, add_special_tokens=False).input_ids
        self.amp_dtype = None  # set by .setup_device()

    # ---------------------------------------------------------------- device / precision
    def setup_device(self, device):
        self.to(device)
        self.device_ = torch.device(device)
        if self.device_.type == "cuda":
            try:
                bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            except TypeError:  # older torch
                bf16 = torch.cuda.get_device_capability()[0] >= 8
            self.amp_dtype = torch.bfloat16 if bf16 else torch.float16
            self.encoder.to(self.amp_dtype)  # frozen, inference only
        else:
            self.amp_dtype = None
        self.encoder.eval()
        return self

    def autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.amp_dtype)

    # ---------------------------------------------------------------- parameters
    def trainable_parameters(self):
        return [(n, p) for n, p in self.named_parameters() if p.requires_grad]

    def param_report(self) -> dict:
        def count(ps):
            return sum(p.numel() for p in ps)

        lora = [p for n, p in self.named_parameters() if "lora_" in n]
        return {
            "encoder": count(self.encoder.parameters()),
            "connector": count(self.connector.parameters()),
            "lm": count(p for n, p in self.lm.named_parameters() if "lora_" not in n),
            "lora": count(lora),
            "trainable": count(p for _, p in self.trainable_parameters()),
            "total": count(self.parameters()),
            "image_tokens": self.n_image_tokens,
        }

    def trainable_state_dict(self):
        return {n: p.detach().cpu() for n, p in self.trainable_parameters()}

    def load_trainable(self, sd):
        missing, unexpected = self.load_state_dict(sd, strict=False)
        need = {n for n, _ in self.trainable_parameters()}
        assert not (need & set(missing)), f"missing trainable weights: {sorted(need & set(missing))[:5]}"
        assert not unexpected, f"unexpected keys: {unexpected[:5]}"

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()  # always frozen
        return self

    # ---------------------------------------------------------------- tokenisation
    def encode_example(self, prompt: str, answer: str | None, with_image: bool = True):
        """Token ids, labels (-100 outside the answer) and image-position mask for one example.

        Layout: <|im_start|>user\\n [IMG x T] prompt <|im_end|>\\n<|im_start|>assistant\\n answer <|im_end|>
        """
        n_img = self.n_image_tokens if with_image else 0
        p_ids = self.tok(prompt, add_special_tokens=False).input_ids
        ids = self._user_ids + [self.pad_id] * n_img + p_ids + self._asst_ids
        img = [False] * len(self._user_ids) + [True] * n_img + [False] * (len(p_ids) + len(self._asst_ids))
        labels = [-100] * len(ids)
        if answer is not None:
            a_ids = self.tok(answer, add_special_tokens=False).input_ids + [self.eos_id]
            ids += a_ids
            img += [False] * len(a_ids)
            labels += a_ids
        return ids, labels, img

    def encode_text_only(self, prompt: str, answer: str | None = None):
        return self.encode_example(prompt, answer, with_image=False)

    def collate(self, encoded: list[tuple], side: str = "right"):
        """Pad a list of (ids, labels, img_mask) -> tensors. side='left' for generation."""
        L = max(len(e[0]) for e in encoded)
        B = len(encoded)
        ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        labels = torch.full((B, L), -100, dtype=torch.long)
        img = torch.zeros((B, L), dtype=torch.bool)
        am = torch.zeros((B, L), dtype=torch.long)
        for i, (a, b, c) in enumerate(encoded):
            n = len(a)
            sl = slice(L - n, L) if side == "left" else slice(0, n)
            ids[i, sl] = torch.tensor(a)
            labels[i, sl] = torch.tensor(b)
            img[i, sl] = torch.tensor(c)
            am[i, sl] = 1
        return {"input_ids": ids, "labels": labels, "image_mask": img, "attention_mask": am}

    # ---------------------------------------------------------------- vision
    @torch.no_grad()
    def encode_images(self, pixel_values):
        dtype = next(self.encoder.parameters()).dtype
        return self.encoder(pixel_values=pixel_values.to(self.device_, dtype)).last_hidden_state

    def image_embeddings(self, feats, corruption: str | None = None):
        """Connector output (B, T, d_lm). corruption in {None, 'other', 'permute'} (visual-gap tests)."""
        if corruption == "other":  # every example gets the image of the next example in the batch
            feats = feats.roll(1, dims=0)
        x = self.connector(feats.float() if self.amp_dtype is None else feats)
        if corruption == "permute":  # same visual content, spatial order of the image tokens destroyed
            x = x[:, self.token_perm]
        return x

    def build_embeds(self, batch, img_emb=None):
        emb = self.embed(batch["input_ids"].to(self.device_))
        mask = batch["image_mask"].to(self.device_)
        if img_emb is not None and mask.any():
            emb = emb.masked_scatter(mask.unsqueeze(-1), img_emb.to(emb.dtype))
        return emb

    # ---------------------------------------------------------------- forward
    def forward(self, batch, pixel_values=None, feats=None, corruption: str | None = None, reduction="mean"):
        """Teacher-forced cross-entropy on the answer tokens only.

        reduction='mean' -> scalar mean over answer tokens; 'per_example' -> (sum of token losses, n tokens) per row.
        """
        with self.autocast():
            img_emb = None
            if batch["image_mask"].any():
                if feats is None:
                    pv = pixel_values
                    if corruption == "zeros":
                        pv = torch.zeros_like(pixel_values)
                    feats = self.encode_images(pv)
                img_emb = self.image_embeddings(feats, corruption if corruption in ("other", "permute") else None)
            emb = self.build_embeds(batch, img_emb)
            am = batch["attention_mask"].to(self.device_)
            h = self.body(inputs_embeds=emb, attention_mask=am).last_hidden_state
            labels = batch["labels"].to(self.device_)[:, 1:]
            sel = labels != -100
            logits = self.lm_head(h[:, :-1][sel]).float()
        tok_loss = F.cross_entropy(logits, labels[sel], reduction="none")
        if reduction == "mean":
            return tok_loss.mean()
        rows = sel.nonzero()[:, 0]
        sums = torch.zeros(labels.shape[0], device=tok_loss.device).index_add_(0, rows, tok_loss)
        return sums, sel.sum(1)

    # ---------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(self, batch, pixel_values=None, feats=None, corruption=None, max_new_tokens: int = 40,
                 return_ids: bool = False):
        """Greedy decoding with KV cache. `batch` must be left-padded (collate(side='left'))."""
        with self.autocast():
            img_emb = None
            if batch["image_mask"].any():
                if feats is None:
                    pv = torch.zeros_like(pixel_values) if corruption == "zeros" else pixel_values
                    feats = self.encode_images(pv)
                img_emb = self.image_embeddings(feats, corruption if corruption in ("other", "permute") else None)
            emb = self.build_embeds(batch, img_emb)
            am = batch["attention_mask"].to(self.device_)
            pos = (am.cumsum(-1) - 1).clamp(min=0)
            out = self.body(inputs_embeds=emb, attention_mask=am, position_ids=pos, use_cache=True)
            past = out.past_key_values
            nxt = self.lm_head(out.last_hidden_state[:, -1]).argmax(-1)
            B = nxt.shape[0]
            done = torch.zeros(B, dtype=torch.bool, device=nxt.device)
            toks = []
            for _ in range(max_new_tokens):
                toks.append(nxt)
                done |= nxt == self.eos_id
                if done.all():
                    break
                am = torch.cat([am, torch.ones((B, 1), dtype=am.dtype, device=am.device)], dim=1)
                pos = pos[:, -1:] + 1
                out = self.body(inputs_embeds=self.embed(nxt[:, None]), attention_mask=am, position_ids=pos,
                                past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = self.lm_head(out.last_hidden_state[:, -1]).argmax(-1)
        ids = torch.stack(toks, 1).tolist()
        texts = []
        for row in ids:
            if self.eos_id in row:
                row = row[: row.index(self.eos_id)]
            texts.append(self.tok.decode(row, skip_special_tokens=True).strip())
        return (texts, ids) if return_ids else texts

    # ---------------------------------------------------------------- text-only drift (LoRA)
    @torch.no_grad()
    def text_kl(self, prompts: list[str], batch_size: int = 16, max_new_tokens: int = 48) -> dict:
        """How much the LM's answers to text-only prompts changed: KL(p_orig || p_new) per answer token on the
        original model's greedy answers, top-1 agreement, and exact match of the greedy answers."""
        if not self.use_lora:
            return {"kl_per_token": 0.0, "top1_agreement": 1.0, "exact_match": 1.0, "n_prompts": len(prompts),
                    "note": "LM frozen -> identical text behaviour"}
        kls, agree, n_tok, exact, examples = 0.0, 0.0, 0, 0, []
        for i in range(0, len(prompts), batch_size):
            ps = prompts[i:i + batch_size]
            enc = [self.encode_text_only(p) for p in ps]
            b = self.collate(enc, side="left")
            with self.lm.disable_adapter():
                orig = self.generate(b, max_new_tokens=max_new_tokens, return_ids=True)
            new = self.generate(b, max_new_tokens=max_new_tokens)
            exact += sum(o == n for o, n in zip(orig[0], new))
            if len(examples) < 5:
                examples += [{"prompt": p, "orig": o, "new": n} for p, o, n in zip(ps, orig[0], new)][:5 - len(examples)]
            full = []
            for (ids, _, img), r in zip(enc, orig[1]):
                r = r[: r.index(self.eos_id) + 1] if self.eos_id in r else r
                full.append((ids + r, [-100] * len(ids) + r, img + [False] * len(r)))
            fb = self.collate(full, side="right")
            with self.autocast():
                emb = self.build_embeds(fb)
                am = fb["attention_mask"].to(self.device_)
                lab = fb["labels"].to(self.device_)[:, 1:]
                sel = lab != -100
                h_new = self.body(inputs_embeds=emb, attention_mask=am).last_hidden_state
                lp_new = F.log_softmax(self.lm_head(h_new[:, :-1][sel]).float(), -1)
                with self.lm.disable_adapter():
                    h_old = self.body(inputs_embeds=emb, attention_mask=am).last_hidden_state
                    lp_old = F.log_softmax(self.lm_head(h_old[:, :-1][sel]).float(), -1)
            kls += F.kl_div(lp_new, lp_old, log_target=True, reduction="sum").item()
            agree += (lp_new.argmax(-1) == lp_old.argmax(-1)).sum().item()
            n_tok += int(sel.sum())
        return {"kl_per_token": kls / max(n_tok, 1), "top1_agreement": agree / max(n_tok, 1),
                "exact_match": exact / len(prompts), "n_prompts": len(prompts), "n_tokens": n_tok,
                "examples": examples}
