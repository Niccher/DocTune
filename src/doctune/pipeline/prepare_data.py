"""
pipeline/prepare_data.py
------------------------
Turn a folder of private documents (PDF, DOCX, CSV, TXT, MD) into a clean
instruction-tuning JSONL file that can be used by the training scripts.
"""

import argparse
import hashlib
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Optional, Set, Tuple

logger = logging.getLogger("doctune.prepare_data")

try:
    import polars as pl
    from docx import Document
    from openai import OpenAI
    from pypdf import PdfReader
except ImportError:
    pl = None
    PdfReader = None
    Document = None
    OpenAI = None

try:
    from doctune.pipeline.common import CONFIG_FILE, DATA_DIR, DEFAULT_JSONL, RAW_DOCS_DIR
except ImportError:
    from common import CONFIG_FILE, DATA_DIR, DEFAULT_JSONL, RAW_DOCS_DIR


def load_settings_defaults() -> dict:
    """Read defaults from config/settings.json if available."""
    defaults = {
        "teacher_url": "http://localhost:8000/v1",
        "teacher_model": "Qwen/Qwen2.5-72B-Instruct",
        "teacher_api_key": os.environ.get("TEACHER_API_KEY") or "not-needed",
        "max_chunks": 3,
        "chunk_size": 1000,
        "overlap": 150,
        "workers": 12,
    }
    try:
        cfg_path = Path(CONFIG_FILE)
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            dp = data.get("data_prep", {})
            qa = dp.get("qa_generator", {})
            if qa.get("base_url"):
                defaults["teacher_url"] = qa["base_url"]
            if qa.get("model"):
                defaults["teacher_model"] = qa["model"]
            if qa.get("api_key"):
                defaults["teacher_api_key"] = qa["api_key"]
            if dp.get("chunk_size"):
                defaults["chunk_size"] = dp["chunk_size"]
            if dp.get("chunk_overlap"):
                defaults["overlap"] = dp["chunk_overlap"]
    except Exception:
        pass
    return defaults


def resolve_teacher_url(url: str) -> str:
    """Map localhost/127.0.0.1 to host.docker.internal when executing inside Docker."""
    if os.path.exists("/.dockerenv") or os.environ.get("IS_DOCKER"):
        if "localhost" in url:
            return url.replace("localhost", "host.docker.internal")
        if "127.0.0.1" in url:
            return url.replace("127.0.0.1", "host.docker.internal")
    return url


# ============================================================
# DEFAULTS
# ============================================================
_INITIAL_DEFAULTS = load_settings_defaults()
DEFAULT_TEACHER_BASE_URL = _INITIAL_DEFAULTS["teacher_url"]
DEFAULT_TEACHER_MODEL = _INITIAL_DEFAULTS["teacher_model"]
DEFAULT_TEACHER_API_KEY = _INITIAL_DEFAULTS["teacher_api_key"]

DEFAULT_MAX_CHUNKS = _INITIAL_DEFAULTS["max_chunks"]
DEFAULT_CHUNK_SIZE = _INITIAL_DEFAULTS["chunk_size"]
DEFAULT_CHUNK_OVERLAP = _INITIAL_DEFAULTS["overlap"]
DEFAULT_MAX_WORKERS = _INITIAL_DEFAULTS["workers"]


# ============================================================
# TEXT EXTRACTION
# ============================================================
def extract_text(file_path: Path) -> str:
    """
    Extract clean plain text from PDF, DOCX, CSV, TXT, or MD.
    Returns empty string on failure so the pipeline can continue.
    """
    ext = file_path.suffix.lower()
    try:
        if ext == ".pdf":
            reader = PdfReader(str(file_path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages)

        elif ext == ".docx":
            doc = Document(str(file_path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n".join(paragraphs)

        elif ext == ".csv":
            df = pl.read_csv(str(file_path))
            rows = [str(row) for row in df.iter_rows(named=True)]
            return "\n".join(rows)

        elif ext in (".txt", ".md"):
            return file_path.read_text(encoding="utf-8", errors="replace")

    except Exception as e:
        print(f"[WARN] Failed to read {file_path.name}: {e}")

    return ""


# ============================================================
# CHUNKING
# ============================================================
def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Simple overlapping word-based chunker.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    step = max(1, chunk_size - overlap)

    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        chunk = " ".join(chunk_words).strip()
        if len(chunk) > 80:
            chunks.append(chunk)

    return chunks


def _normalized_question_hash(question: str) -> str:
    """Compute canonical hash of a normalized question string for deduplication."""
    norm = re.sub(r"\s+", " ", question.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def extract_json_object(content: str) -> dict:
    """Safely extract and parse JSON object even if wrapped in markdown code blocks or preamble."""
    if not content:
        return {}
    cleaned = content.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        return json.loads(cleaned)
    except Exception:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except Exception:
                pass
    return {}


def synthesize_qa(client: OpenAI, model: str, chunk: str, max_retries: int = 3) -> Tuple[list[dict], Optional[str]]:
    """
    Ask the teacher model to create one grounded question-answer pair.
    Includes exponential backoff retries for rate-limited cloud APIs (Gemini, Grok, OpenAI),
    fallback for engines without json_object schema support, and resilient JSON extraction.
    Returns: Tuple of (records_list, last_error_message)
    """
    system_prompt = (
        "You are an internal company assistant. "
        "Answer questions using ONLY information present in the provided document excerpt. "
        "Be precise, factual and concise."
    )

    user_prompt = f"""
Given the document excerpt below, generate exactly ONE realistic user question
and a direct, accurate answer that can be found in the text.

Return STRICT JSON with the keys "question" and "answer".

Document excerpt:
\"\"\"{chunk}\"\"\"
"""
    last_err = None
    for attempt in range(max_retries):
        try:
            base_url_str = str(getattr(client, "base_url", ""))
            if "anthropic.com" in base_url_str:
                import httpx
                api_key = getattr(client, "api_key", "")
                endpoint = base_url_str.rstrip("/")
                if not endpoint.endswith("/messages"):
                    endpoint = f"{endpoint}/messages"
                req_headers = {
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                }
                req_body = {
                    "model": model,
                    "messages": [{"role": "user", "content": user_prompt}],
                    "max_tokens": 512,
                    "temperature": 0.15,
                }
                with httpx.Client(timeout=60.0) as http_c:
                    anth_res = http_c.post(endpoint, json=req_body, headers=req_headers)
                    anth_res.raise_for_status()
                    res_json = anth_res.json()
                    blocks = res_json.get("content", [])
                    content = ""
                    if isinstance(blocks, list):
                        for block in blocks:
                            if isinstance(block, dict) and block.get("type") == "text":
                                content = block.get("text", "")
                                break
                            elif isinstance(block, dict) and "text" in block:
                                content = block.get("text", "")
                                break
            else:
                try:
                    response = client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": user_prompt}],
                        temperature=0.15,
                        response_format={"type": "json_object"},
                        max_tokens=512,
                    )
                except Exception as param_err:
                    if "response_format" in str(param_err).lower():
                        response = client.chat.completions.create(
                            model=model,
                            messages=[{"role": "user", "content": user_prompt}],
                            temperature=0.15,
                            max_tokens=512,
                        )
                    else:
                        raise

                content = response.choices[0].message.content
            data = extract_json_object(content)

            question = data.get("question", "").strip()
            answer = data.get("answer", "").strip()

            if not question or not answer:
                return ([], "Teacher response did not contain valid question and answer keys")

            return ([{
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            }], None)

        except Exception as e:
            last_err = str(e)
            err_str = last_err.lower()
            if attempt < max_retries - 1 and (
                "rate_limit" in err_str
                or "429" in err_str
                or "resource_exhausted" in err_str
                or "overloaded" in err_str
            ):
                sleep_sec = 2 ** (attempt + 1)
                time.sleep(sleep_sec)
                continue
            return ([], last_err)

    return ([], last_err or "Max retries exceeded")


# ============================================================
# PER-FILE PROCESSING
# ============================================================
def process_one_file(
    file_path: Path,
    client: OpenAI,
    model: str,
    output_file: Path,
    max_chunks: int,
    chunk_size: int,
    overlap: int,
    redact_pii: bool = True,
    pii_mode: str = "placeholder",
    write_lock: Optional[threading.Lock] = None,
    seen_question_hashes: Optional[Set[str]] = None,
) -> tuple:
    t_start = time.time()
    text = extract_text(file_path)
    if not text:
        elapsed = round(time.time() - t_start, 2)
        return (
            0,
            {"file": file_path.name, "counts": {}, "excerpts": [], "chunks": 0, "words": 0, "duration_sec": elapsed},
            "Empty or unparseable document text",
        )

    word_count = len(text.split())
    pii_counts = {}
    pii_excerpts = []
    if redact_pii:
        try:
            from doctune.pipeline.pii_redactor import PIIRedactor
        except ImportError:
            from pii_redactor import PIIRedactor
        redactor = PIIRedactor(mode=pii_mode)
        raw_matches = redactor.analyze(text)
        # Never persist raw PII to audit logs; store masked/redacted previews only
        for m in raw_matches[:10]:
            pii_excerpts.append({
                "entity": m["entity"],
                "text": redactor.mask_value(m["entity"], m["text"]),
                "start": m["start"],
                "end": m["end"],
            })
        text, pii_counts = redactor.redact(text)

    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)[:max_chunks]
    written = 0
    last_err = None

    for chunk in chunks:
        records, err = synthesize_qa(client, model, chunk)
        if records:
            def _write_records(recs: list[dict]) -> int:
                count = 0
                with open(output_file, "a", encoding="utf-8") as f:
                    for record in recs:
                        # Attach source_doc metadata for document-grouped train/val splitting
                        record["source_doc"] = file_path.name
                        if seen_question_hashes is not None:
                            user_msgs = [m.get("content", "") for m in record.get("messages", []) if m.get("role") == "user"]
                            q_text = user_msgs[0] if user_msgs else ""
                            if q_text:
                                q_hash = _normalized_question_hash(q_text)
                                if q_hash in seen_question_hashes:
                                    continue
                                seen_question_hashes.add(q_hash)
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        count += 1
                return count

            if write_lock:
                with write_lock:
                    written += _write_records(records)
            else:
                written += _write_records(records)
        elif err:
            last_err = err

    elapsed = round(time.time() - t_start, 2)
    return (
        written,
        {
            "file": file_path.name,
            "counts": pii_counts,
            "excerpts": pii_excerpts,
            "chunks": len(chunks),
            "words": word_count,
            "duration_sec": elapsed,
        },
        last_err,
    )


# ============================================================
# MAIN
# ============================================================
def run_preparation(
    docs_dir: Path = RAW_DOCS_DIR,
    output_file: Path = DEFAULT_JSONL,
    teacher_url: str = DEFAULT_TEACHER_BASE_URL,
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    teacher_api_key: Optional[str] = None,
    max_chunks: int = DEFAULT_MAX_CHUNKS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    max_workers: int = DEFAULT_MAX_WORKERS,
    redact_pii: bool = True,
    pii_mode: str = "placeholder",
    dataset_name: Optional[str] = None,
    run_id: Optional[str] = None,
):
    start_time = time.time()
    output_file = Path(output_file)
    docs_dir = Path(docs_dir)

    # Resolve target output file based on optional custom dataset_name
    if dataset_name and dataset_name.strip():
        clean_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", dataset_name.strip()).strip("_") or "private_docs"
        output_file = DATA_DIR / f"{clean_slug}.jsonl"

    def notify_log(level_or_msg: str, msg: Optional[str] = None):
        if msg is None:
            msg = level_or_msg
            level = "INFO"
            if msg.startswith("--- [COMPLETED]"):
                level = "SUCCESS"
            elif msg.startswith("--- [FAILED]") or "error" in msg.lower() or "failed" in msg.lower():
                level = "DANGER"
            elif "warn" in msg.lower():
                level = "WARN"
        else:
            level = level_or_msg

        now_str = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{now_str}] [{level.upper()}] {msg}"
        print(formatted, flush=True)
        if run_id:
            try:
                from doctune.worker.celery_app import publish_redis_event
                publish_redis_event(f"run:{run_id}:stream", {
                    "type": "log",
                    "level": level.lower(),
                    "line": formatted,
                    "message": formatted,
                })
            except Exception:
                pass

    if any(pkg is None for pkg in [pl, PdfReader, Document, OpenAI]):
        raise ImportError(
            "Data ingestion packages (polars, pypdf, python-docx, openai) are not installed. "
            "Please run: pip install -e '.[worker]'"
        )
    output_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        from doctune.services.storage_service import storage_service
        synced_count = storage_service.sync_bucket_to_dir(storage_service.bucket_docs, docs_dir)
        if synced_count > 0:
            notify_log("INFO", f"[STORAGE] Synchronized {synced_count} documents from S3 bucket: {storage_service.bucket_docs}")
    except Exception as e:
        print(f"[STORAGE NOTICE] Document sync from S3 skipped or failed: {e}")

    patterns = [
        "*.pdf", "*.docx", "*.csv", "*.txt", "*.md",
        "*.PDF", "*.DOCX", "*.CSV", "*.TXT", "*.MD",
    ]
    all_files = []
    for pattern in patterns:
        all_files.extend(docs_dir.glob(pattern))

    all_files = sorted(set(all_files))
    notify_log("INFO", f"Found {len(all_files)} documents to process in {docs_dir}")

    if not all_files:
        notify_log("WARN", f"No documents found. Please upload PDF / DOCX / CSV / TXT / MD files into: {docs_dir}")
        return 0

    effective_url = resolve_teacher_url(teacher_url)
    resolved_key = teacher_api_key or os.environ.get("TEACHER_API_KEY") or DEFAULT_TEACHER_API_KEY
    effective_key = resolved_key.strip() if resolved_key and resolved_key.strip() else "not-needed"
    notify_log("INFO", f"Connecting to Teacher LLM gateway at: {effective_url} (Model: {teacher_model})")
    notify_log("INFO", f"Enterprise PII Redaction: {'ENABLED (' + pii_mode + ')' if redact_pii else 'DISABLED'}")
    notify_log("INFO", f"Target Output File: {output_file}")
    client = OpenAI(base_url=effective_url, api_key=effective_key, timeout=30.0)

    # 0. Pre-Flight Gateway Probe (before touching any existing dataset file)
    notify_log("INFO", f"Probing Teacher LLM gateway responsiveness at {effective_url}...")
    try:
        if "anthropic.com" not in effective_url:
            client.chat.completions.create(
                model=teacher_model,
                messages=[{"role": "user", "content": "respond with OK"}],
                max_tokens=4,
                timeout=12.0,
            )
        notify_log("SUCCESS", f"Teacher LLM gateway verified online and responsive ({teacher_model}).")
    except Exception as pe:
        probe_err = str(pe)
        notify_log("DANGER", f"Teacher LLM gateway probe FAILED at {effective_url} (Model: {teacher_model}): {probe_err}")
        notify_log("WARN", "Data preparation halted early to avoid generating 0 pairs. Existing dataset was preserved.")
        notify_log("INFO", "Pro-Tip: You can click 'Snapshot Chunks to Dataset' on the ChromaDB card to fine-tune directly on your indexed chunks without requiring an external Teacher LLM!")
        elapsed = round(time.time() - start_time, 2)
        notify_log("DANGER", f"--- [ABORTED] Teacher LLM unreachable after {elapsed}s | 0 instruction pairs generated ---")
        return 0

    # Write into a temporary staging file and atomically replace output_file only when total_pairs > 0
    tmp_output_file = output_file.with_name(f"{output_file.name}.tmp")
    if tmp_output_file.exists():
        tmp_output_file.unlink()

    total_pairs = 0
    pii_files_audit = []
    pii_aggregate_counts = {}
    file_write_lock = threading.Lock()
    seen_question_hashes: Set[str] = set()

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    process_one_file,
                    f,
                    client,
                    teacher_model,
                    tmp_output_file,
                    max_chunks,
                    chunk_size,
                    overlap,
                    redact_pii,
                    pii_mode,
                    file_write_lock,
                    seen_question_hashes,
                ): f
                for f in all_files
            }
            for future in as_completed(futures):
                f_path = futures[future]
                try:
                    pairs, pii_data, last_err = future.result()
                    total_pairs += pairs
                    dur = pii_data.get("duration_sec", 0.0)
                    chunks_cnt = pii_data.get("chunks", 0)
                    words_cnt = pii_data.get("words", 0)
                    if pairs > 0:
                        notify_log("SUCCESS", f"{f_path.name} (took {dur}s): extracted {words_cnt} words, {chunks_cnt} chunks -> generated {pairs} pairs (running total: {total_pairs})")
                    elif last_err:
                        notify_log("DANGER", f"{f_path.name} (took {dur}s): extracted {words_cnt} words, {chunks_cnt} chunks -> 0 pairs generated | Teacher Error: {last_err}")
                    else:
                        notify_log("WARN", f"{f_path.name} (took {dur}s): 0 pairs generated (empty document text or no chunks created)")
                    if pii_data and pii_data.get("counts"):
                        pii_files_audit.append(pii_data)
                        for k, v in pii_data["counts"].items():
                            pii_aggregate_counts[k] = pii_aggregate_counts.get(k, 0) + v
                except Exception as fe:
                    notify_log("DANGER", f"{f_path.name} worker error: {fe}")

        if total_pairs > 0 and tmp_output_file.exists():
            os.replace(tmp_output_file, output_file)
        else:
            tmp_output_file.unlink(missing_ok=True)
    except Exception:
        tmp_output_file.unlink(missing_ok=True)
        raise

    # 1. Save and upload PII audit summary (contains masked previews only, never raw PII)
    pii_audit_file = DATA_DIR / "pii_audit_latest.json"
    pii_summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "redact_pii": redact_pii,
        "pii_mode": pii_mode,
        "total_entities_scrubbed": sum(pii_aggregate_counts.values()),
        "entity_counts": pii_aggregate_counts,
        "files_scrubbed": pii_files_audit,
    }
    try:
        with open(pii_audit_file, "w", encoding="utf-8") as pf:
            json.dump(pii_summary, pf, indent=2, default=str)
        from doctune.services.storage_service import storage_service
        storage_service.upload_file(pii_audit_file, storage_service.bucket_datasets, "pii_audits/latest.json")
    except Exception as ex:
        logger.warning("Failed to record PII audit: %s", ex)

    # 2. Upload generated active JSONL to MinIO/S3 datasets bucket
    if total_pairs > 0 and output_file.exists():
        try:
            from doctune.services.storage_service import storage_service
            storage_service.upload_file(output_file, storage_service.bucket_datasets, output_file.name)
            notify_log("INFO", f"[STORAGE] Uploaded dataset artifact {output_file.name} to S3 bucket: {storage_service.bucket_datasets}")
        except Exception as e:
            notify_log("WARN", f"[STORAGE NOTICE] Dataset upload to S3 skipped or failed: {e}")

    # 3. Auto-save immutable snapshot
    elapsed = round(time.time() - start_time, 2)
    avg_per_doc = round(elapsed / len(all_files), 2) if all_files else 0.0
    throughput = round(len(all_files) / elapsed, 2) if elapsed > 0 else 0.0
    auto_snap_info = None

    if output_file.exists() and total_pairs > 0:
        try:
            from doctune.services.dataset_version_service import dataset_version_service
            slug = (dataset_name.strip() if dataset_name else all_files[0].stem) if all_files else "docs"
            auto_snap = dataset_version_service.create_auto_version(
                source_file=output_file,
                slug_hint=slug,
                description=f"Auto-generated from {len(all_files)} documents via {teacher_model}",
                metadata={
                    "teacher_model": teacher_model,
                    "teacher_provider": "Teacher Gateway",
                    "duration_sec": elapsed,
                    "files_count": len(all_files),
                },
                set_active=True,
            )
            auto_snap_info = auto_snap
            notify_log("SUCCESS", f"[AUTO-SNAPSHOT] Saved snapshot to MinIO: {auto_snap['filename']} ({auto_snap['sample_count']} pairs, {auto_snap['size_kb']} KB)")
        except Exception as snap_ex:
            notify_log("WARN", f"[AUTO-SNAPSHOT NOTICE] Automatic snapshot creation skipped: {snap_ex}")

    # Mirror to DEFAULT_JSONL if custom name was used and pairs were generated
    if total_pairs > 0 and output_file != DEFAULT_JSONL and output_file.exists():
        try:
            import shutil
            shutil.copy2(output_file, DEFAULT_JSONL)
        except Exception:
            pass

    notify_log("INFO", "============================================================")
    notify_log("INFO", f"INGESTION SUMMARY | Total Duration: {elapsed}s | Documents: {len(all_files)} | Avg: {avg_per_doc}s/doc | Speed: {throughput} docs/s")
    notify_log("INFO", f"Target Working File: {output_file} ({total_pairs} pairs, {round(output_file.stat().st_size / 1024, 1) if output_file.exists() else 0} KB)")
    if auto_snap_info:
        notify_log("SUCCESS", f"[AUTO-SNAPSHOT] Created immutable snapshot: {auto_snap_info['filename']} | MinIO Key: {auto_snap_info.get('s3_key', '-')}")
        notify_log("INFO", "Next Step: Head to Training Studio to fine-tune your model on this snapshot!")
    elif total_pairs == 0:
        notify_log("WARN", "[AUTO-SNAPSHOT] Skipped snapshot generation: 0 instruction pairs were generated (no data to save).")
        notify_log("DANGER", "Cause: Teacher LLM calls failed or returned empty content. Verify provider gateway is online.")
        notify_log("INFO", "Pro-Tip: Use 'Snapshot Chunks to Dataset' on ChromaDB card above to fine-tune directly on your indexed chunks!")
    notify_log("INFO", "============================================================")
    return total_pairs


def main():
    parser = argparse.ArgumentParser(description="Prepare document instruction dataset.")
    parser.add_argument("--docs-dir", type=Path, default=RAW_DOCS_DIR)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_JSONL)
    parser.add_argument("--teacher-url", type=str, default=DEFAULT_TEACHER_BASE_URL)
    parser.add_argument("--teacher-model", type=str, default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--teacher-api-key", type=str, default=None, help="Teacher API key (defaults to TEACHER_API_KEY env var)")
    parser.add_argument("--max-chunks", type=int, default=DEFAULT_MAX_CHUNKS)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument("--workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--redact-pii", action="store_true", default=True, help="Enable PII redaction")
    parser.add_argument("--no-redact-pii", dest="redact_pii", action="store_false", help="Disable PII redaction")
    parser.add_argument("--pii-mode", type=str, default="placeholder", help="PII mode: placeholder, mask, synthetic_hash, semantic_tag, or custom:<filler>")
    parser.add_argument("--dataset-name", type=str, default=None, help="Optional custom dataset name (overrides --output-jsonl)")

    args = parser.parse_args()
    effective_api_key = args.teacher_api_key or os.environ.get("TEACHER_API_KEY") or DEFAULT_TEACHER_API_KEY
    run_preparation(
        docs_dir=args.docs_dir,
        output_file=args.output_jsonl,
        teacher_url=args.teacher_url,
        teacher_model=args.teacher_model,
        teacher_api_key=effective_api_key,
        max_chunks=args.max_chunks,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        max_workers=args.workers,
        redact_pii=args.redact_pii,
        pii_mode=args.pii_mode,
        dataset_name=args.dataset_name,
    )


if __name__ == "__main__":
    main()
