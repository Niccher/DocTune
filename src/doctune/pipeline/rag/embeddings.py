"""
pipeline/rag/embeddings.py
--------------------------
Modular embedding generator supporting local sentence-transformers models
(BAAI/bge-small-en-v1.5, all-MiniLM-L6-v2), external gateway endpoints
(Ollama/OpenAI /v1/embeddings), and explicit offline fallback.
Prevents silently mixing MD5 hash vectors into neural embedding collections.
"""

import hashlib
import logging
import math
import os
from typing import List, Optional

import numpy as np

logger = logging.getLogger("doctune.rag.embeddings")

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    SentenceTransformer = None
    HAS_SENTENCE_TRANSFORMERS = False


class EmbeddingService:
    """Provides normalized dense vector embeddings for RAG indexing and search."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimensions: int = 384,
        gateway_url: Optional[str] = None,
        gateway_api_key: Optional[str] = None,
    ):
        self.model_name = os.getenv("RAG_EMBEDDING_MODEL", model_name)
        self.dimensions = dimensions
        self.gateway_url = gateway_url or os.getenv("RAG_EMBEDDING_GATEWAY_URL")
        self.gateway_api_key = gateway_api_key or os.getenv("RAG_EMBEDDING_API_KEY", "not-needed")
        self._local_model = None
        self._active_backend: Optional[str] = None  # "sentence_transformers", "gateway", or "hash_fallback"

    @property
    def embedding_space_id(self) -> str:
        """Identifier of the active vector space to prevent mixing incompatible spaces."""
        if self._active_backend in ("sentence_transformers", "gateway"):
            return f"neural:{self.model_name}"
        if self._active_backend == "hash_fallback":
            return f"hash_fallback:{self.dimensions}"
        if HAS_SENTENCE_TRANSFORMERS or self.gateway_url:
            return f"neural:{self.model_name}"
        return f"hash_fallback:{self.dimensions}"

    def _get_local_model(self):
        if not HAS_SENTENCE_TRANSFORMERS:
            return None
        if self._local_model is None:
            try:
                logger.info("Loading sentence-transformers embedding model: %s", self.model_name)
                self._local_model = SentenceTransformer(self.model_name)
            except Exception as e:
                logger.warning("Could not load sentence-transformers model '%s': %s", self.model_name, e)
                self._local_model = None
        return self._local_model

    def _fallback_embedding(self, text: str) -> List[float]:
        """
        Deterministic, zero-external-dependency normalized dense vector fallback (384-dim).
        Only used when no neural embedding backend is active.
        """
        vec = [0.0] * self.dimensions
        words = text.lower().split()
        if not words:
            return vec

        for word in words:
            h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
            idx = h % self.dimensions
            val = ((h >> 4) % 1000) / 1000.0 - 0.5
            vec[idx] += val

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generate normalized vector embeddings for a batch of strings.
        Once a neural backend is active, failures raise RuntimeError instead of
        silently injecting incompatible hash vectors into a neural collection.
        """
        if not texts:
            return []

        # 1. Try local sentence-transformers
        model = self._get_local_model()
        if model is not None:
            try:
                embeddings = model.encode(
                    texts,
                    batch_size=32,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                )
                self._active_backend = "sentence_transformers"
                if isinstance(embeddings, np.ndarray):
                    return embeddings.tolist()
                return [list(e) for e in embeddings]
            except Exception as e:
                if self._active_backend == "sentence_transformers":
                    raise RuntimeError(
                        f"Neural embedding model '{self.model_name}' failed during encode; "
                        f"refusing to silently mix hash fallback vectors into neural space: {e}"
                    ) from e
                logger.warning("SentenceTransformer encode error: %s.", e)

        # 2. Try external gateway if configured
        if self.gateway_url:
            try:
                import httpx
                headers = {"Content-Type": "application/json"}
                if self.gateway_api_key and self.gateway_api_key != "not-needed":
                    headers["Authorization"] = f"Bearer {self.gateway_api_key}"

                endpoint = self.gateway_url.rstrip("/")
                if not endpoint.endswith("/embeddings"):
                    endpoint = f"{endpoint}/embeddings"

                with httpx.Client(timeout=30.0) as client:
                    resp = client.post(
                        endpoint,
                        json={"model": self.model_name, "input": texts},
                        headers=headers,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    raw_data = data.get("data", [])
                    raw_data.sort(key=lambda x: x.get("index", 0))
                    self._active_backend = "gateway"
                    return [item["embedding"] for item in raw_data]
            except Exception as e:
                raise RuntimeError(
                    f"Configured embedding gateway '{self.gateway_url}' failed; "
                    f"refusing to silently mix hash fallback vectors into neural space: {e}"
                ) from e

        # Never downgrade an already-active neural session to MD5 hash vectors
        if self._active_backend in ("sentence_transformers", "gateway"):
            raise RuntimeError(
                f"Active neural embedding backend '{self._active_backend}' is unavailable; "
                "refusing to silently fall back to incompatible hash vectors."
            )

        # 3. Deterministic offline fallback (only when no neural backend is configured/available)
        self._active_backend = "hash_fallback"
        return [self._fallback_embedding(t) for t in texts]

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query string."""
        results = self.embed_texts([query])
        return results[0] if results else [0.0] * self.dimensions


embedding_service = EmbeddingService()
