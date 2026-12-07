"""
pipeline/rag/chroma_store.py
----------------------------
Embedded ChromaDB vector store manager.
Runs in-process inside Web and Celery containers with zero external container dependencies.
Persists vectors and HNSW indexes locally under data/vectorstore/.
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from doctune.pipeline.common import DATA_DIR
from doctune.pipeline.rag.chunker import TextChunk
from doctune.pipeline.rag.embeddings import EmbeddingService, embedding_service

logger = logging.getLogger("doctune.rag.chroma")

try:
    import chromadb
    from chromadb.config import Settings
    HAS_CHROMADB = True
except ImportError:
    chromadb = None
    HAS_CHROMADB = False


def _matches_where(metadata: Dict[str, Any], where: Optional[Dict[str, Any]]) -> bool:
    """Evaluate Chroma-style metadata `where` filter against a record's metadata dict."""
    if not where:
        return True
    for key, condition in where.items():
        if key == "$and" and isinstance(condition, list):
            if not all(_matches_where(metadata, sub) for sub in condition):
                return False
            continue
        if key == "$or" and isinstance(condition, list):
            if not any(_matches_where(metadata, sub) for sub in condition):
                return False
            continue

        val = metadata.get(key)
        if isinstance(condition, dict):
            for op, target in condition.items():
                if op == "$eq" and val != target:
                    return False
                elif op == "$ne" and val == target:
                    return False
                elif op == "$in" and val not in target:
                    return False
                elif op == "$nin" and val in target:
                    return False
        else:
            if val != condition:
                return False
    return True


class ChromaVectorStore:
    """Manages persistent embedded ChromaDB collections partitioned by project."""

    def __init__(
        self,
        persist_dir: Optional[Path] = None,
        embedder: Optional[EmbeddingService] = None,
    ):
        self.persist_dir = persist_dir or (DATA_DIR / "vectorstore")
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or embedding_service
        self._client = None
        self._memory_fallback: Dict[str, List[Dict[str, Any]]] = {}
        self._collection_spaces: Dict[str, str] = {}

    def _get_client(self):
        if not HAS_CHROMADB:
            return None
        if self._client is None:
            try:
                self._client = chromadb.PersistentClient(
                    path=str(self.persist_dir),
                    settings=Settings(anonymized_telemetry=False),
                )
                logger.info("Initialized embedded ChromaDB at: %s", self.persist_dir)
            except Exception as e:
                logger.warning("Failed to initialize ChromaDB PersistentClient: %s", e)
                self._client = None
        return self._client

    def _collection_name(self, project_id: Optional[str]) -> str:
        """
        Produce a ChromaDB-compliant collection name:
        3-63 chars, [a-zA-Z0-9_-], starting and ending with an alphanumeric char.
        """
        raw = (project_id or "default").lower()
        clean = re.sub(r"[^a-z0-9_-]", "_", raw)
        clean = re.sub(r"_+", "_", clean).strip("_-")
        if not clean:
            clean = "default"
        name = f"doctune_{clean}"
        if len(name) > 63:
            name = name[:63].rstrip("_-")
        if len(name) < 3:
            name = f"{name}_db"
        if not name[-1].isalnum():
            name = f"{name[:-1]}0"
        return name

    def _validate_embedding_space(self, coll_name: str, existing_space: Optional[str]) -> None:
        """Prevent silently mixing hash fallback vectors into neural collections (or vice versa)."""
        current_space = self.embedder.embedding_space_id
        if existing_space and existing_space != current_space:
            raise ValueError(
                f"Embedding space mismatch for collection '{coll_name}': "
                f"collection uses '{existing_space}', but embedder produced '{current_space}'. "
                "Re-index the collection or configure the matching embedding model."
            )
        self._collection_spaces[coll_name] = current_space

    def get_or_create_collection(self, project_id: Optional[str] = "proj_default"):
        client = self._get_client()
        if client is None:
            return None
        name = self._collection_name(project_id)
        space = self.embedder.embedding_space_id
        coll = client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine", "embedding_space": space},
        )
        coll_meta = getattr(coll, "metadata", None) or {}
        existing_space = coll_meta.get("embedding_space") or self._collection_spaces.get(name)
        if existing_space and coll.count() > 0:
            self._validate_embedding_space(name, existing_space)
        else:
            self._collection_spaces[name] = space
        return coll

    def add_chunks(
        self,
        chunks: List[TextChunk],
        project_id: Optional[str] = "proj_default",
    ) -> int:
        """Embed and upsert text chunks into the project's vector collection."""
        if not chunks:
            return 0

        client = self._get_client()
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_texts(texts)
        ids = [c.id for c in chunks]
        metadatas = [c.metadata for c in chunks]

        sanitized_metas = []
        for m in metadatas:
            clean_m = {}
            for k, v in m.items():
                if isinstance(v, (str, int, float, bool)):
                    clean_m[k] = v
                elif v is None:
                    clean_m[k] = ""
                else:
                    clean_m[k] = str(v)
            sanitized_metas.append(clean_m)

        coll_name = self._collection_name(project_id)
        if client is not None:
            collection = self.get_or_create_collection(project_id)
            batch_size = 100
            for i in range(0, len(chunks), batch_size):
                collection.upsert(
                    ids=ids[i : i + batch_size],
                    documents=texts[i : i + batch_size],
                    embeddings=embeddings[i : i + batch_size],
                    metadatas=sanitized_metas[i : i + batch_size],
                )
        else:
            existing_records = self._memory_fallback.get(coll_name, [])
            if existing_records:
                self._validate_embedding_space(coll_name, self._collection_spaces.get(coll_name))
            else:
                self._collection_spaces[coll_name] = self.embedder.embedding_space_id

            if coll_name not in self._memory_fallback:
                self._memory_fallback[coll_name] = []

            # True upsert by chunk id (replace existing entry in place, never duplicate)
            id_to_idx = {r["id"]: idx for idx, r in enumerate(self._memory_fallback[coll_name])}
            for cid, txt, emb, meta in zip(ids, texts, embeddings, sanitized_metas, strict=True):
                record = {
                    "id": cid,
                    "document": txt,
                    "embedding": emb,
                    "metadata": meta,
                }
                if cid in id_to_idx:
                    self._memory_fallback[coll_name][id_to_idx[cid]] = record
                else:
                    id_to_idx[cid] = len(self._memory_fallback[coll_name])
                    self._memory_fallback[coll_name].append(record)

        return len(chunks)

    def query_similar(
        self,
        query_text: str,
        project_id: Optional[str] = "proj_default",
        top_k: int = 3,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve the top-K semantically closest chunks to query_text."""
        if not query_text or not query_text.strip():
            return []

        query_emb = self.embedder.embed_query(query_text)
        client = self._get_client()
        coll_name = self._collection_name(project_id)

        if client is not None:
            collection = self.get_or_create_collection(project_id)
            count = collection.count()
            if count == 0:
                return []

            actual_k = min(top_k, count)
            results = collection.query(
                query_embeddings=[query_emb],
                n_results=actual_k,
                where=where if where else None,
            )

            hits = []
            if results and results.get("ids") and results["ids"][0]:
                res_ids = results["ids"][0]
                res_docs = results.get("documents", [[]])[0]
                res_metas = results.get("metadatas", [[]])[0]
                res_dists = results.get("distances", [[]])[0]

                for i, cid in enumerate(res_ids):
                    dist = res_dists[i] if i < len(res_dists) else 0.5
                    sim = max(0.0, min(1.0, 1.0 - dist))
                    hits.append({
                        "id": cid,
                        "text": res_docs[i] if i < len(res_docs) else "",
                        "metadata": res_metas[i] if i < len(res_metas) else {},
                        "distance": round(dist, 4),
                        "similarity": round(sim, 4),
                    })
            return hits

        # Memory fallback query with embedding-space validation and `where` metadata filtering
        records = self._memory_fallback.get(coll_name, [])
        if not records:
            return []
        self._validate_embedding_space(coll_name, self._collection_spaces.get(coll_name))

        scored = []
        for r in records:
            if not _matches_where(r.get("metadata", {}), where):
                continue
            emb = r["embedding"]
            sim = sum(a * b for a, b in zip(query_emb, emb, strict=False))
            scored.append((sim, r))

        scored.sort(key=lambda x: x[0], reverse=True)
        hits = []
        for sim, r in scored[:top_k]:
            hits.append({
                "id": r["id"],
                "text": r["document"],
                "metadata": r["metadata"],
                "distance": round(1.0 - sim, 4),
                "similarity": round(max(0.0, min(1.0, sim)), 4),
            })
        return hits

    def delete_document(self, document_name: str, project_id: Optional[str] = "proj_default") -> int:
        """Remove all indexed chunks belonging to a given document."""
        client = self._get_client()
        if client is not None:
            collection = self.get_or_create_collection(project_id)
            try:
                collection.delete(where={"document_name": document_name})
                return 1
            except Exception as e:
                logger.warning("Failed to delete document chunks from Chroma: %s", e)
                return 0
        else:
            coll_name = self._collection_name(project_id)
            if coll_name in self._memory_fallback:
                before = len(self._memory_fallback[coll_name])
                self._memory_fallback[coll_name] = [
                    r for r in self._memory_fallback[coll_name]
                    if r["metadata"].get("document_name") != document_name
                ]
                return before - len(self._memory_fallback[coll_name])
        return 0

    def clear_collection(self, project_id: Optional[str] = "proj_default") -> bool:
        """Drop and reset the collection for a project."""
        client = self._get_client()
        coll_name = self._collection_name(project_id)
        self._collection_spaces.pop(coll_name, None)
        if client is not None:
            try:
                client.delete_collection(name=coll_name)
                return True
            except Exception:
                return False
        else:
            self._memory_fallback.pop(coll_name, None)
            return True

    def get_stats(self, project_id: Optional[str] = "proj_default") -> Dict[str, Any]:
        """Return total chunks, collection name, and persistence info."""
        client = self._get_client()
        coll_name = self._collection_name(project_id)
        count = 0
        is_ready = False

        if client is not None:
            try:
                coll = self.get_or_create_collection(project_id)
                count = coll.count()
                is_ready = True
            except Exception as e:
                logger.debug("Chroma get_stats count notice: %s", e)
        else:
            count = len(self._memory_fallback.get(coll_name, []))
            is_ready = count > 0

        return {
            "collection_name": coll_name,
            "project_id": project_id or "proj_default",
            "total_chunks": count,
            "persist_dir": str(self.persist_dir),
            "backend": "chromadb_embedded" if client is not None else "memory_fallback",
            "embedding_space": self._collection_spaces.get(coll_name, self.embedder.embedding_space_id),
            "ready": is_ready and count > 0,
        }

    def get_all_chunks(
        self,
        project_id: Optional[str] = "proj_default",
        limit: int = 150,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Retrieve stored text chunks and their document metadata from ChromaDB or memory fallback."""
        client = self._get_client()
        coll_name = self._collection_name(project_id)
        chunks = []

        if client is not None:
            try:
                coll = self.get_or_create_collection(project_id)
                res = coll.get(limit=limit, offset=offset, include=["documents", "metadatas"])
                ids = res.get("ids", [])
                docs = res.get("documents", [])
                metas = res.get("metadatas", [])
                for i, cid in enumerate(ids):
                    text = docs[i] if i < len(docs) else ""
                    meta = metas[i] if (metas and i < len(metas)) else {}
                    doc_name = (
                        (meta or {}).get("document_name")
                        or (meta or {}).get("file_name")
                        or (meta or {}).get("document_id")
                        or "Document"
                    )
                    chunks.append({
                        "id": cid,
                        "text": text,
                        "metadata": meta or {},
                        "char_count": len(text),
                        "document": doc_name,
                        "source": doc_name,
                    })
            except Exception as e:
                logger.warning("Failed retrieving chunks from ChromaDB: %s", e)
        else:
            records = self._memory_fallback.get(coll_name, [])
            for r in records[offset : offset + limit]:
                text = r.get("document", "")
                meta = r.get("metadata", {})
                doc_name = meta.get("document_name") or meta.get("file_name") or "Document"
                chunks.append({
                    "id": r.get("id"),
                    "text": text,
                    "metadata": meta,
                    "char_count": len(text),
                    "document": doc_name,
                    "source": doc_name,
                })

        return chunks


chroma_store = ChromaVectorStore()
