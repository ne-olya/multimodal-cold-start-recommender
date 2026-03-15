from pathlib import Path

import numpy as np
from PIL import Image


def normalize(array):
    array = np.asarray(array, dtype=np.float32)
    return array / np.maximum(np.linalg.norm(array, axis=-1, keepdims=True), 1e-12)


def weighted_fusion(parts, weights):
    available = [(parts[name], weights[name]) for name in weights if parts.get(name) is not None]
    total = sum(weight for _, weight in available)
    if not available or total <= 0:
        raise ValueError("At least one positive-weight modality is required")
    return normalize(sum(vector * weight / total for vector, weight in available))


class ClipItemEncoder:
    def __init__(self, model_name="ViT-B-32", weights="laion2b_s34b_b79k", device=None):
        import open_clip
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=weights, device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()

    def encode_items(self, items, weights):
        images = self.torch.stack(
            [self.preprocess(Image.open(Path(item.image_path)).convert("RGB")) for item in items]
        ).to(self.device)
        texts = self.tokenizer([f"{item.title}. {item.description}" for item in items]).to(
            self.device
        )
        categories = self.tokenizer([item.category for item in items]).to(self.device)
        with self.torch.inference_mode():
            image_vec = normalize(self.model.encode_image(images).float().cpu().numpy())
            text_vec = normalize(self.model.encode_text(texts).float().cpu().numpy())
            category_vec = normalize(self.model.encode_text(categories).float().cpu().numpy())
        return np.vstack(
            [
                weighted_fusion({"image": i, "text": t, "category": c}, weights)
                for i, t, c in zip(image_vec, text_vec, category_vec)
            ]
        )
