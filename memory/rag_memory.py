"""
RAG (Retrieval-Augmented Generation) memory strategy.

Stores context as overlapping text chunks in a local FAISS vector index.
Embeddings are generated via OpenAI text-embedding-3-small (no local torch needed).
At query time, the top-k most semantically similar chunks are retrieved.
"""

import numpy as np
import faiss

import config
from .base_memory import BaseMemory


class RAGMemory(BaseMemory):
    """
    FAISS-backed vector memory with OpenAI embeddings.

    - Embedding model : text-embedding-3-small via OpenAI API (1536-dim)
    - Index type      : IndexFlatIP (inner product = cosine on L2-normalised vecs)
    - Chunking        : 512-word windows with 50-word overlap
    """

    def __init__(
        self,
        llm_client=None,
        top_k: int = config.TOP_K,
        chunk_words: int = 512,
        overlap_words: int = 50,
    ):
        # Import here to avoid circular imports
        from llm_client import OpenAIClient
        self.llm = llm_client or OpenAIClient()
        self.top_k = top_k
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words
        self._dim = config.EMBEDDING_DIM
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[str] = []

    def reset(self) -> None:
        self._index = faiss.IndexFlatIP(self._dim)
        self._chunks = []

    def add_session(self, session_text: str, session_id: int) -> None:
        chunks = self._chunk(session_text)
        if not chunks:
            return
        embeddings = self._encode(chunks)
        self._index.add(embeddings)
        self._chunks.extend(chunks)

    def retrieve(self, query: str) -> str:
        if self._index is None or self._index.ntotal == 0:
            return ""
        k = min(self.top_k, self._index.ntotal)
        query_emb = self._encode([query])
        _, indices = self._index.search(query_emb, k)
        retrieved = [self._chunks[i] for i in indices[0] if 0 <= i < len(self._chunks)]
        return "\n\n---\n\n".join(retrieved)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _chunk(self, text: str) -> list[str]:
        words = text.split()
        chunks = []
        step = self.chunk_words - self.overlap_words
        for start in range(0, len(words), step):
            chunk = " ".join(words[start : start + self.chunk_words])
            if chunk.strip():
                chunks.append(chunk)
        return chunks

    def _encode(self, texts: list[str], batch_size: int = 100) -> np.ndarray:
        # OpenAI embedding API allows max 300K tokens per request.
        # Each 512-word chunk ≈ 700 tokens, so 100 chunks ≈ 70K tokens — safely under the limit.
        all_vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            all_vectors.extend(self.llm.embed(batch))
        return np.array(all_vectors, dtype=np.float32)
