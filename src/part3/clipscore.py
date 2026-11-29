from __future__ import annotations

import torch
import torch.nn.functional as F
from PIL import Image

PREFIX = "A photo depicts "
W = 2.5


class RefCLIPScorer:
    def __init__(self, name: str, device: str, batch_size: int = 64):
        from transformers import CLIPModel, CLIPProcessor

        self.model = CLIPModel.from_pretrained(name).to(device).eval()
        self.proc = CLIPProcessor.from_pretrained(name)
        self.device, self.bs = device, batch_size
        self.image_cache, self.text_cache = {}, {}

    @staticmethod
    def _features(out):
        return out if torch.is_tensor(out) else out.pooler_output

    @torch.no_grad()
    def images(self, paths: list[str]) -> torch.Tensor:
        new = [p for p in dict.fromkeys(paths) if p not in self.image_cache]
        for i in range(0, len(new), self.bs):
            chunk = new[i:i + self.bs]
            x = self.proc(images=[Image.open(p).convert("RGB") for p in chunk], return_tensors="pt")
            e = self._features(self.model.get_image_features(pixel_values=x["pixel_values"].to(self.device)))
            self.image_cache.update(zip(chunk, F.normalize(e.float(), dim=-1).cpu()))
        return torch.stack([self.image_cache[p] for p in paths])

    @torch.no_grad()
    def texts(self, texts: list[str]) -> torch.Tensor:
        new = [t for t in dict.fromkeys(texts) if t not in self.text_cache]
        for i in range(0, len(new), self.bs):
            chunk = new[i:i + self.bs]
            x = self.proc(text=[PREFIX + t for t in chunk], return_tensors="pt", padding=True, truncation=True,
                          max_length=77).to(self.device)
            e = self._features(self.model.get_text_features(input_ids=x["input_ids"],
                                                            attention_mask=x["attention_mask"]))
            self.text_cache.update(zip(chunk, F.normalize(e.float(), dim=-1).cpu()))
        return torch.stack([self.text_cache[t] for t in texts])

    def score(self, paths: list[str], candidates: list[str], references: list[list[str]]):
        img, cand = self.images(paths), self.texts(candidates)
        clip_s = W * (img * cand).sum(-1).clamp(min=0)
        ref_sim = torch.stack([(self.texts(refs) @ c).max() for c, refs in zip(cand, references)])
        den = clip_s + ref_sim
        refclip_s = torch.where(den > 0, 2 * clip_s * ref_sim / den.clamp(min=1e-8), torch.zeros_like(den))
        return clip_s.numpy(), refclip_s.numpy()
