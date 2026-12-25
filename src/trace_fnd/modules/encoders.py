from __future__ import annotations

import torch
import torch.nn.functional as F
from PIL import Image

from trace_fnd.config import EncoderConfig


class HFTextEncoder:
    def __init__(self, model_name: str, output_dim: int, freeze: bool = True):
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError("Install the project dependencies to use Hugging Face text encoders.") from exc
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        if freeze:
            for p in self.model.parameters():
                p.requires_grad_(False)
        hidden = int(getattr(self.model.config, "hidden_size", output_dim))
        self.proj = _fixed_projection(hidden, output_dim, seed=13)
        self.output_dim = output_dim

    @torch.no_grad()
    def encode(self, texts: str | list[str]) -> torch.Tensor:
        single = isinstance(texts, str)
        if single:
            texts = [texts]
        tokens = self.tokenizer(list(texts), padding=True, truncation=True, max_length=256, return_tensors="pt")
        device = next(self.model.parameters()).device
        tokens = {k: v.to(device) for k, v in tokens.items()}
        out = self.model(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        proj = self.proj.to(pooled.device)
        pooled = F.normalize(pooled @ proj, dim=-1)
        pooled = pooled.cpu()
        return pooled[0] if single else pooled


class CLIPImageEncoder:
    def __init__(self, model_name: str, output_dim: int, freeze: bool = True):
        try:
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise ImportError("Install the project dependencies to use CLIP image encoders.") from exc
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name)
        self.model.eval()
        if freeze:
            for p in self.model.parameters():
                p.requires_grad_(False)
        projection_dim = int(getattr(self.model.config, "projection_dim", output_dim))
        self.proj = _fixed_projection(projection_dim, output_dim, seed=17)
        self.output_dim = output_dim

    @torch.no_grad()
    def pooled(self, image_path):
        paths = image_path if isinstance(image_path, list) else [image_path]
        images = []
        for path in paths:
            if not path:
                continue
            try:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            except (OSError, ValueError):
                continue
            if len(images) == 3:
                break
        if not images:
            return None
        inputs = self.processor(images=images, return_tensors="pt")
        device = next(self.model.parameters()).device
        result = self.model.get_image_features(pixel_values=inputs["pixel_values"].to(device), return_dict=True)
        features = result if torch.is_tensor(result) else result.pooler_output
        return F.normalize(features, dim=-1).mean(dim=0).cpu()

    @torch.no_grad()
    def similarities(self, texts, image):
        if image is None:
            return [0.0] * len(texts)
        inputs = self.processor(text=texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        device = next(self.model.parameters()).device
        result = self.model.get_text_features(**{k: v.to(device) for k, v in inputs.items()}, return_dict=True)
        features = result if torch.is_tensor(result) else result.pooler_output
        return F.cosine_similarity(features.cpu(), image.unsqueeze(0)).clamp(0, 1).tolist()

    def encode(self, image_path):
        return self.project(self.pooled(image_path))

    def project(self, image):
        if image is None:
            return torch.zeros(self.output_dim, dtype=torch.float32)
        return F.normalize(image @ self.proj, dim=-1)


class EncoderBundle:
    def __init__(self, cfg: EncoderConfig):
        self.cfg = cfg
        if cfg.backend.lower() != "hf":
            raise ValueError(f"Unsupported text encoder backend: {cfg.backend!r}. Expected 'hf'.")
        if cfg.image_backend.lower() != "clip":
            raise ValueError(f"Unsupported image encoder backend: {cfg.image_backend!r}. Expected 'clip'.")
        self.text = HFTextEncoder(cfg.text_model_name, cfg.embedding_dim, cfg.freeze_hf)
        self.image = CLIPImageEncoder(cfg.image_model_name, cfg.embedding_dim, cfg.freeze_hf)
        self.dim = cfg.embedding_dim

    def encode_text(self, texts: str | list[str]) -> torch.Tensor:
        return self.text.encode(texts)

    def encode_image(self, image_path: str | list[str] | None) -> torch.Tensor:
        return self.image.encode(image_path)


def _fixed_projection(input_dim: int, output_dim: int, seed: int) -> torch.Tensor:
    if input_dim == output_dim:
        return torch.eye(input_dim, dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(input_dim, output_dim, generator=generator, dtype=torch.float32) / max(1.0, input_dim ** 0.5)
