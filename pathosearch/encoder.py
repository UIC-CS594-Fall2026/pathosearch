
from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .config import settings


class Encoder:
    def __init__(self):
        if settings.device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = settings.device

        self.processor = CLIPProcessor.from_pretrained(settings.model_name)

        self.model = (
            CLIPModel.from_pretrained(settings.model_name)
            .to(self.device)
            .eval()
        )

        self.max_length = self.model.config.text_config.max_position_embeddings

    @staticmethod
    def normalize(values):
        values = np.asarray(values, dtype=np.float32)
        norms = np.linalg.norm(values, axis=-1, keepdims=True)
        return values / np.maximum(norms, 1e-12)

    @torch.inference_mode()
    def images(self, paths, batch_size=16):
        vectors = []

        for start in range(0, len(paths), batch_size):
            batch = paths[start:start + batch_size]
            images = []

            for path in batch:
                with Image.open(path) as image:
                    images.append(image.convert("RGB").copy())

            inputs = self.processor(
                images=images,
                return_tensors="pt",
                padding=True
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            features = self.model.get_image_features(**inputs)
            vectors.append(features.float().cpu().numpy())

        if not vectors:
            return np.empty(
                (0, self.model.config.projection_dim),
                dtype=np.float32
            )

        return self.normalize(np.concatenate(vectors))

    @torch.inference_mode()
    def texts(self, texts, batch_size=32):
        vectors = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]

            inputs = self.processor(
                text=batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            features = self.model.get_text_features(**inputs)
            vectors.append(features.float().cpu().numpy())

        if not vectors:
            return np.empty(
                (0, self.model.config.projection_dim),
                dtype=np.float32
            )

        return self.normalize(np.concatenate(vectors))


@lru_cache(maxsize=1)
def get_encoder():
    return Encoder()
