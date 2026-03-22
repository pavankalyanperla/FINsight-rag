"""
embedder.py
───────────
Generates dense sentence embeddings using a local Sentence-Transformers model.
No external API calls – embeddings are produced on the local machine, keeping
financial data private.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Union

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

_DEFAULT_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
_EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", 384))


class Embedder:
    """Wraps a Sentence-Transformers model for batch and single-text embedding."""

    def __init__(self, model_name: str = _DEFAULT_MODEL) -> None:
        from sentence_transformers import SentenceTransformer  # lazy import

        logger.info("Loading embedding model: %s", model_name)
        self._model = SentenceTransformer(model_name)
        self.dim: int = self._model.get_sentence_embedding_dimension()
        logger.info("Embedding model loaded – dimension: %d", self.dim)

    def embed(self, text: str) -> list[float]:
        """Return a single embedding vector as a plain Python list."""
        vec = self._model.encode(text, normalize_embeddings=True)
        return vec.tolist()

    def embed_batch(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        """Return a list of embedding vectors."""
        vecs = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 100,
        )
        return [v.tolist() for v in vecs]


@lru_cache(maxsize=1)
def get_embedder(model_name: str = _DEFAULT_MODEL) -> Embedder:
    """Singleton factory – avoids reloading the model on every call."""
    return Embedder(model_name)
