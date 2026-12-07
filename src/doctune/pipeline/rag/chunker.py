"""
pipeline/rag/chunker.py
-----------------------
Sentence- and paragraph-aware sliding-window document chunker preserving
structural context, document boundaries, trailing tails, and source metadata.
"""

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import polars as pl
except ImportError:
    pl = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document
except ImportError:
    Document = None


@dataclass
class TextChunk:
    id: str
    text: str
    document_name: str
    document_id: Optional[str]
    chunk_index: int
    char_start: int
    char_end: int
    token_count: int
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _split_into_units(text: str, max_len: int) -> List[str]:
    """
    Split text along paragraph boundaries first, then sentence boundaries
    for paragraphs exceeding `max_len`, and finally word boundaries if a
    single sentence exceeds `max_len`.
    """
    units: List[str] = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]

    for para in paragraphs:
        if len(para) <= max_len:
            units.append(para)
            continue

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        for sent in sentences:
            if len(sent) <= max_len:
                units.append(sent)
                continue

            # Fallback word-boundary split for unusually long single sentences
            words = sent.split()
            buf: List[str] = []
            buf_len = 0
            for w in words:
                added = len(w) + (1 if buf else 0)
                if buf and buf_len + added > max_len:
                    units.append(" ".join(buf))
                    buf = [w]
                    buf_len = len(w)
                else:
                    buf.append(w)
                    buf_len += added
            if buf:
                units.append(" ".join(buf))

    return units


def _tail_overlap_text(text: str, overlap_chars: int) -> str:
    """Extract up to `overlap_chars` from the end of `text` aligned to a word boundary."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text
    snippet = text[-overlap_chars:]
    space_idx = snippet.find(" ")
    if space_idx != -1 and space_idx < len(snippet) - 1:
        return snippet[space_idx + 1 :].strip()
    return snippet.strip()


class DocumentChunker:
    """Extracts and chunks enterprise documents using sentence/paragraph-aware windows."""

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        min_chunk_length: int = 50,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = min(chunk_overlap, max(0, chunk_size - 1))
        self.min_chunk_length = min_chunk_length

    def extract_text(self, file_path: Path) -> str:
        """Extract clean text from PDF, DOCX, CSV, TXT, and Markdown files."""
        ext = file_path.suffix.lower()
        try:
            if ext == ".pdf":
                if PdfReader is None:
                    return ""
                reader = PdfReader(str(file_path))
                pages = [page.extract_text() or "" for page in reader.pages]
                return "\n\n".join(pages)

            elif ext == ".docx":
                if Document is None:
                    return ""
                doc = Document(str(file_path))
                paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
                return "\n\n".join(paragraphs)

            elif ext == ".csv":
                if pl is not None:
                    df = pl.read_csv(str(file_path))
                    rows = [str(row) for row in df.iter_rows(named=True)]
                    return "\n".join(rows)
                else:
                    return file_path.read_text(encoding="utf-8", errors="ignore")

            elif ext in (".txt", ".md", ".json", ".log"):
                return file_path.read_text(encoding="utf-8", errors="ignore")

        except Exception as e:
            print(f"[WARN] Failed to read {file_path.name}: {e}")

        return ""

    def chunk_text(
        self,
        text: str,
        document_name: str,
        document_id: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[TextChunk]:
        """
        Split text into sentence/paragraph-aware overlapping chunks with metadata.
        Short trailing tails (< min_chunk_length) are merged into the previous chunk
        rather than silently dropped.
        """
        if not text or not text.strip():
            return []

        cleaned_text = re.sub(r"\r\n|\r", "\n", text)
        cleaned_text = re.sub(r"[ \t]+", " ", cleaned_text).strip()

        units = _split_into_units(cleaned_text, self.chunk_size)
        if not units:
            return []

        raw_chunks: List[str] = []
        current_parts: List[str] = []
        current_len = 0

        for unit in units:
            sep_len = 1 if current_parts else 0
            if current_parts and current_len + sep_len + len(unit) > self.chunk_size:
                finished = " ".join(current_parts).strip()
                raw_chunks.append(finished)
                overlap = _tail_overlap_text(finished, self.chunk_overlap)
                if overlap and len(overlap) + 1 + len(unit) <= self.chunk_size:
                    current_parts = [overlap, unit]
                    current_len = len(overlap) + 1 + len(unit)
                else:
                    current_parts = [unit]
                    current_len = len(unit)
            else:
                current_parts.append(unit)
                current_len += sep_len + len(unit)

        if current_parts:
            tail = " ".join(current_parts).strip()
            if tail:
                if raw_chunks and len(tail) < self.min_chunk_length:
                    # Merge short trailing tail into previous chunk instead of dropping it
                    prev = raw_chunks[-1]
                    # Avoid duplicating overlap prefix if tail begins with it
                    overlap_prefix = _tail_overlap_text(prev, self.chunk_overlap)
                    if overlap_prefix and tail.startswith(overlap_prefix):
                        new_suffix = tail[len(overlap_prefix) :].strip()
                    else:
                        new_suffix = tail
                    if new_suffix:
                        raw_chunks[-1] = f"{prev} {new_suffix}".strip()
                else:
                    raw_chunks.append(tail)

        chunks: List[TextChunk] = []
        search_cursor = 0
        for chunk_index, chunk_slice in enumerate(raw_chunks):
            anchor = chunk_slice[:40]
            found_at = cleaned_text.find(anchor, max(0, search_cursor - self.chunk_overlap))
            start = found_at if found_at != -1 else search_cursor
            end = min(len(cleaned_text), start + len(chunk_slice))
            search_cursor = max(search_cursor, end)

            hash_src = f"{document_name}_{chunk_index}_{start}_{end}_{chunk_slice[:30]}"
            chunk_id = f"chunk_{hashlib.sha256(hash_src.encode('utf-8')).hexdigest()[:16]}"
            token_est = max(1, len(chunk_slice.split()))

            meta = {
                "document_name": document_name,
                "document_id": document_id or "doc_unknown",
                "chunk_index": chunk_index,
                "char_start": start,
                "char_end": end,
                "token_count": token_est,
                **(extra_metadata or {}),
            }

            chunks.append(
                TextChunk(
                    id=chunk_id,
                    text=chunk_slice,
                    document_name=document_name,
                    document_id=document_id,
                    chunk_index=chunk_index,
                    char_start=start,
                    char_end=end,
                    token_count=token_est,
                    metadata=meta,
                )
            )

        return chunks

    def process_file(
        self,
        file_path: Path,
        document_id: Optional[str] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[TextChunk]:
        """Extract text and chunk a document in one call."""
        text = self.extract_text(file_path)
        return self.chunk_text(
            text=text,
            document_name=file_path.name,
            document_id=document_id,
            extra_metadata=extra_metadata,
        )
