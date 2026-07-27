# src/gmit/utils/encoders.py
from __future__ import annotations

from typing import Iterable

import numpy as np

try:
    # sentence-transformers >=2.2
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None  # type: ignore


class SentenceEncoder:
    """
    Lightweight wrapper around Sentence-Transformers.
    Default: all-mpnet-base-v2 (768 dims, 109M params).
    Normalizes embeddings to unit length for cosine comparability.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        device: str | None = None,
    ):
        if SentenceTransformer is None:
            raise ImportError(
                "Please `pip install sentence-transformers` to use SentenceEncoder."
            )
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = int(self.model.get_sentence_embedding_dimension() or 0)

    def encode(self, texts: Iterable[str]) -> np.ndarray:
        arr = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return arr.astype(np.float32)

    @property
    def output_dim(self) -> int:
        return self.dim
