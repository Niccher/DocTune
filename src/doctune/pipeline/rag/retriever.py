"""
pipeline/rag/retriever.py
-------------------------
Hybrid dense (ChromaDB) + sparse (corpus-level Okapi BM25) retriever with
true Reciprocal Rank Fusion (RRF: 1/(60+r_dense) + 1/(60+r_bm25)),
strict min_score gating, citation tracking, and grounded prompt assembly.
"""

import logging
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from doctune.pipeline.rag.chroma_store import ChromaVectorStore, chroma_store

logger = logging.getLogger("doctune.rag.retriever")

RRF_K = 60


def tokenize_words(text: str) -> List[str]:
    """Word-boundary lowercase tokenizer for BM25 scoring."""
    if not text:
        return []
    return re.findall(r"\b\w+\b", text.lower())


def compute_bm25_scores(
    query: str,
    documents: List[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> List[float]:
    """
    Compute corpus-level Okapi BM25 relevance scores for `query` against `documents`.
    Returns a list of non-negative float scores aligned with `documents`.
    """
    if not documents:
        return []
    query_tokens = tokenize_words(query)
    if not query_tokens:
        return [0.0] * len(documents)

    tokenized_docs = [tokenize_words(doc) for doc in documents]
    n_docs = len(tokenized_docs)
    avgdl = sum(len(d) for d in tokenized_docs) / max(1, n_docs)

    doc_freqs: Dict[str, int] = {}
    for doc_tokens in tokenized_docs:
        for term in set(doc_tokens):
            doc_freqs[term] = doc_freqs.get(term, 0) + 1

    scores: List[float] = []
    for doc_tokens in tokenized_docs:
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        score = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = doc_freqs.get(term, 0)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * (freq * (k1 + 1.0)) / denom
        scores.append(score)

    return scores


class RAGRetriever:
    """Orchestrates hybrid dense + BM25 retrieval with true RRF and strict gating."""

    def __init__(self, vector_store: Optional[ChromaVectorStore] = None):
        self.store = vector_store or chroma_store

    def retrieve(
        self,
        query: str,
        project_id: Optional[str] = "proj_default",
        top_k: int = 3,
        min_score: float = 0.25,
    ) -> List[Dict[str, Any]]:
        """
        Execute hybrid search:
        1. Fetch dense candidates from ChromaDB.
        2. Score candidates using corpus-level Okapi BM25 with word-boundary tokenization.
        3. Fuse dense and BM25 rankings via true Reciprocal Rank Fusion:
           RRF = 1 / (60 + r_dense) + 1 / (60 + r_bm25)
        4. Apply strict min_score gating (returns [] if no candidates pass).
        """
        if not query or not query.strip():
            return []

        fetch_k = max(top_k * 3, 10)
        dense_hits = self.store.query_similar(query_text=query, project_id=project_id, top_k=fetch_k)

        if not dense_hits:
            return []

        # Build corpus-level BM25 scores across all stored chunks when available,
        # falling back to the dense candidate pool if the store does not expose all chunks.
        corpus_chunks = self.store.get_all_chunks(project_id=project_id, limit=500)
        by_id: Dict[str, Dict[str, Any]] = {}
        dense_rank_map: Dict[str, int] = {}

        for rank_idx, hit in enumerate(dense_hits, start=1):
            cid = hit["id"]
            by_id[cid] = dict(hit)
            dense_rank_map[cid] = rank_idx

        if corpus_chunks:
            corpus_ids = [c["id"] for c in corpus_chunks]
            corpus_texts = [c["text"] for c in corpus_chunks]
            bm25_raw = compute_bm25_scores(query, corpus_texts)
            bm25_by_id = dict(zip(corpus_ids, bm25_raw, strict=True))
            # Also include high-BM25 chunks not in dense top-fetch_k
            for c, b_score in zip(corpus_chunks, bm25_raw, strict=True):
                cid = c["id"]
                if cid not in by_id and b_score > 0.0:
                    by_id[cid] = {
                        "id": cid,
                        "text": c["text"],
                        "metadata": c.get("metadata", {}),
                        "distance": 1.0,
                        "similarity": 0.0,
                    }
        else:
            cand_ids = list(by_id.keys())
            cand_texts = [by_id[cid]["text"] for cid in cand_ids]
            bm25_raw = compute_bm25_scores(query, cand_texts)
            bm25_by_id = dict(zip(cand_ids, bm25_raw, strict=True))

        # Rank all candidates by BM25 score (1-based)
        bm25_sorted_ids = sorted(
            by_id.keys(),
            key=lambda cid: bm25_by_id.get(cid, 0.0),
            reverse=True,
        )
        bm25_rank_map = {cid: r for r, cid in enumerate(bm25_sorted_ids, start=1)}

        fallback_dense_rank = len(dense_hits) + 1
        fused: List[Dict[str, Any]] = []

        for cid, hit in by_id.items():
            r_dense = dense_rank_map.get(cid, fallback_dense_rank)
            bm25_score = bm25_by_id.get(cid, 0.0)
            r_bm25 = bm25_rank_map[cid]

            rrf_score = (1.0 / (RRF_K + r_dense)) + (1.0 / (RRF_K + r_bm25))
            bm25_norm = bm25_score / (bm25_score + 1.5) if bm25_score > 0.0 else 0.0
            hit["rrf_score"] = round(rrf_score, 6)
            hit["hybrid_score"] = round(rrf_score, 6)
            hit["bm25_score"] = round(bm25_score, 4)
            hit["sparse_score"] = round(bm25_norm, 4)
            hit["dense_rank"] = r_dense
            hit["bm25_rank"] = r_bm25
            fused.append(hit)

        fused.sort(key=lambda x: (x["rrf_score"], x["similarity"], x["bm25_score"]), reverse=True)

        # Strict min_score gating: return [] if no candidate meets relevance threshold
        gated = [
            h for h in fused
            if max(h.get("similarity", 0.0), h.get("sparse_score", 0.0)) >= min_score
        ]
        return gated[:top_k]

    def assemble_context(
        self,
        chunks: List[Dict[str, Any]],
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Pack retrieved chunks into a standard grounded context block and
        extract structured citation metadata for the frontend.
        """
        if not chunks:
            return "", []

        context_lines = [
            "Enterprise Document Knowledge Base Excerpts:",
            "===========================================",
        ]
        citations = []

        for i, c in enumerate(chunks, start=1):
            meta = c.get("metadata", {})
            doc_name = meta.get("document_name", "Unknown Document")
            chunk_idx = meta.get("chunk_index", i)
            sim_pct = int(c.get("similarity", 0.0) * 100)
            text = c.get("text", "").strip()

            snippet = (text[:160] + "...") if len(text) > 160 else text

            citations.append({
                "citation_id": f"ref_{i}",
                "document_name": doc_name,
                "document_id": meta.get("document_id"),
                "chunk_index": chunk_idx,
                "similarity_pct": sim_pct,
                "snippet": snippet,
            })

            context_lines.append(f"[{i}] Document: {doc_name} (Section/Chunk {chunk_idx}, Relevance: {sim_pct}%):")
            context_lines.append(text)
            context_lines.append("-------------------------------------------")

        context_lines.append("===========================================")
        context_lines.append(
            "Instructions: Answer the query accurately using ONLY the excerpts above. "
            "If the information is not present in the excerpts, state that you do not have sufficient internal documentation."
        )

        return "\n".join(context_lines), citations

    def augment_messages(
        self,
        messages: List[Dict[str, str]],
        chunks: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
        """
        Augment chat completion messages with grounded RAG context.
        Prepends or updates the system prompt and returns the augmented message list with citations.
        """
        context_str, citations = self.assemble_context(chunks)
        if not context_str:
            return messages, []

        augmented = list(messages)
        system_idx = next((i for i, m in enumerate(augmented) if m.get("role") == "system"), None)

        if system_idx is not None:
            existing_content = augmented[system_idx].get("content", "")
            augmented[system_idx] = {
                "role": "system",
                "content": f"{existing_content}\n\n{context_str}".strip(),
            }
        else:
            augmented.insert(0, {
                "role": "system",
                "content": context_str,
            })

        return augmented, citations


rag_retriever = RAGRetriever()
