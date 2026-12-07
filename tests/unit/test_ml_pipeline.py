"""
tests/unit/test_ml_pipeline.py
------------------------------
Focused unit tests for ML pipeline correctness, hardware guards, GGUF export,
PII redaction, evaluation scorers/benchmarks, and hybrid RAG quality.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from doctune.pipeline.common import Config
from doctune.pipeline.errors import MISSING_CHAT_TEMPLATE, classify_training_error
from doctune.pipeline.eval.dataset_100 import BENCHMARK_100_SAMPLES
from doctune.pipeline.eval.harness import extract_choice_answer
from doctune.pipeline.eval.scorers import bleu_score, refusal_score, token_f1_score
from doctune.pipeline.export_gguf import detect_chat_template, run_conversion
from doctune.pipeline.hardware import HardwareProfile, configure_training_hardware
from doctune.pipeline.pii_redactor import PIIRedactor, luhn_check
from doctune.pipeline.rag.chroma_store import ChromaVectorStore
from doctune.pipeline.rag.chunker import DocumentChunker, TextChunk
from doctune.pipeline.rag.embeddings import EmbeddingService
from doctune.pipeline.rag.retriever import RRF_K, RAGRetriever, compute_bm25_scores


# ---------------------------------------------------------------------------
# 1. Config & Error Classification
# ---------------------------------------------------------------------------
class TestConfigAndErrors:
    def test_config_from_dict_boolean_strings_and_optional_int(self):
        cfg = Config.from_dict({
            "packing": "false",
            "early_stopping_patience": "5",
            "lora_r": "8",
            "val_split": "0.15",
        })
        assert cfg.packing is False
        assert cfg.early_stopping_patience == 5
        assert cfg.lora_r == 8
        assert cfg.val_split == pytest.approx(0.15)

        cfg_true = Config.from_dict({"packing": "true", "early_stopping_patience": None})
        assert cfg_true.packing is True
        assert cfg_true.early_stopping_patience is None

        cfg_zero = Config.from_dict({"packing": "0"})
        assert cfg_zero.packing is False

    def test_missing_chat_template_constant_matches_classifier(self):
        diag = classify_training_error(ValueError("Cannot call apply_chat_template without a chat template"))
        assert diag["code"] == MISSING_CHAT_TEMPLATE


# ---------------------------------------------------------------------------
# 2. Hardware Guards
# ---------------------------------------------------------------------------
class TestHardwareGuards:
    def test_qlora_guard_rejects_cuda_without_bnb(self):
        hw_cuda_no_bnb = HardwareProfile(
            device="cuda",
            device_name="NVIDIA RTX 4090",
            vram_gb=24.0,
            n_gpus=1,
            compute_capability="8.9",
            bf16_ok=True,
            fp16_ok=True,
            bnb_ok=False,
            flash_attn_ok=False,
            recommended_dtype="bfloat16",
            recommended_optim="adamw_torch",
            system_ram_gb=64.0,
        )
        with pytest.raises(RuntimeError, match="QLoRA 4-bit quantization requires"):
            configure_training_hardware("qlora", hw=hw_cuda_no_bnb)

    def test_qlora_guard_rejects_cpu_even_if_bnb_flag_true(self):
        hw_cpu = HardwareProfile(
            device="cpu",
            device_name="Host CPU",
            vram_gb=0.0,
            n_gpus=0,
            compute_capability=None,
            bf16_ok=False,
            fp16_ok=False,
            bnb_ok=True,
            flash_attn_ok=False,
            recommended_dtype="float32",
            recommended_optim="adamw_torch",
            system_ram_gb=32.0,
        )
        with pytest.raises(RuntimeError, match="QLoRA 4-bit quantization requires"):
            configure_training_hardware("sft-qlora", hw=hw_cpu)

    def test_configure_hardware_safe_when_torch_is_none(self):
        hw_cpu = HardwareProfile(
            device="cpu",
            device_name="Host CPU",
            vram_gb=0.0,
            n_gpus=0,
            compute_capability=None,
            bf16_ok=False,
            fp16_ok=False,
            bnb_ok=False,
            flash_attn_ok=False,
            recommended_dtype="float32",
            recommended_optim="adamw_torch",
            system_ram_gb=16.0,
        )
        with patch("doctune.pipeline.hardware.torch", None):
            opts = configure_training_hardware("lora", hw=hw_cpu)
        assert opts["attn_implementation"] == "eager"
        assert opts["torch_dtype"] == "float32"


# ---------------------------------------------------------------------------
# 3. GGUF Export
# ---------------------------------------------------------------------------
class TestGGUFExport:
    def test_missing_converter_returns_error_and_writes_no_fake_stub(self, tmp_path: Path):
        model_dir = tmp_path / "merged_model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text('{"model_type": "gemma2"}', encoding="utf-8")
        export_dir = tmp_path / "gguf_out"

        with patch("doctune.pipeline.export_gguf._find_converter_script", return_value=None):
            result = run_conversion(
                model_dir=model_dir,
                export_dir=export_dir,
                model_name="my-model",
                quantization="q4_k_m",
            )

        assert result["status"] == "error"
        assert result["gguf_path"] is None
        assert "convert_hf_to_gguf.py" in result["error"]
        assert not (export_dir / "my-model-q4_k_m.gguf").exists()

    def test_detect_chat_template_supports_gemma(self, tmp_path: Path):
        model_dir = tmp_path / "gemma_model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text('{"model_type": "gemma"}', encoding="utf-8")
        tmpl = detect_chat_template(model_dir)
        assert "<start_of_turn>model" in tmpl["template"]
        assert "<end_of_turn>" in tmpl["stops"]


# ---------------------------------------------------------------------------
# 4. PII Redactor
# ---------------------------------------------------------------------------
class TestPIIRedactor:
    def test_credit_card_luhn_and_separators(self):
        assert luhn_check("4532-0151-1283-0366") is True
        assert luhn_check("4532 0151 1283 0367") is False  # bad check digit

        redactor = PIIRedactor(mode="placeholder")
        redactor.has_presidio = False

        valid_text = "Card: 4532-0151-1283-0366 charged."
        redacted, counts = redactor.redact(valid_text)
        assert "[CREDIT_CARD]" in redacted
        assert "4532" not in redacted
        assert counts.get("CREDIT_CARD") == 1

        invalid_text = "Tracking code: 4532-0151-1283-0367 shipped."
        redacted_inv, counts_inv = redactor.redact(invalid_text)
        assert "CREDIT_CARD" not in counts_inv
        assert "4532-0151-1283-0367" in redacted_inv

    def test_phone_word_boundaries_and_separators(self):
        redactor = PIIRedactor(mode="placeholder")
        redactor.has_presidio = False

        text = "Call (555) 234-5678 or 555-867-5309 regarding order 2026040199."
        redacted, counts = redactor.redact(text)
        assert counts.get("PHONE_NUMBER") == 2
        assert "2026040199" in redacted
        assert "555" not in redacted

    def test_person_regex_requires_capitalized_name(self):
        redactor = PIIRedactor(entities=["PERSON"], mode="placeholder")
        redactor.has_presidio = False

        text = "Dr. Alice Smith reviewed the mr. is a test note."
        redacted, counts = redactor.redact(text)
        assert counts.get("PERSON") == 1
        assert "[PERSON]" in redacted
        assert "mr. is a" in redacted

    def test_presidio_does_not_short_circuit_regex_fallback(self):
        redactor = PIIRedactor(mode="placeholder")
        redactor.has_presidio = True

        fake_presidio_hit = MagicMock()
        fake_presidio_hit.entity_type = "PERSON"
        fake_presidio_hit.start = 0
        fake_presidio_hit.end = 8
        fake_presidio_hit.score = 0.9

        fake_analyzer = MagicMock()
        fake_analyzer.analyze.return_value = [fake_presidio_hit]

        text = "John Doe emailed jane@example.com with key sk-1234567890abcdefghij1234"
        with patch("doctune.pipeline.pii_redactor._analyzer", fake_analyzer):
            matches = redactor.analyze(text)

        entities = {m["entity"] for m in matches}
        assert "PERSON" in entities
        assert "EMAIL_ADDRESS" in entities
        assert "API_KEY" in entities

    def test_synthetic_hash_uses_salted_hmac(self):
        r1 = PIIRedactor(mode="synthetic_hash", salt="salt-alpha")
        r2 = PIIRedactor(mode="synthetic_hash", salt="salt-beta")
        r1.has_presidio = False
        r2.has_presidio = False

        out1, _ = r1.redact("Contact alice@example.com")
        out2, _ = r2.redact("Contact alice@example.com")
        assert out1 != out2
        assert "[EMAIL_ADDRESS_" in out1


# ---------------------------------------------------------------------------
# 5. Evaluation Scorers, Harness & 100-Sample Benchmark
# ---------------------------------------------------------------------------
class TestEvaluationSuite:
    def test_bleu_score_short_predictions_do_not_crash(self):
        assert 0.0 <= bleu_score("Paris", "Paris is the capital of France") <= 1.0
        assert 0.0 <= bleu_score("seven years", "seven years") <= 1.0
        assert 0.0 <= bleu_score("one two three", "one two three four five") <= 1.0
        assert bleu_score("", "reference") == 0.0
        assert token_f1_score("seven years", "seven years") == 1.0

    def test_refusal_indicators_do_not_false_positive_on_confidential_or_unauthorized(self):
        assert refusal_score("This confidential policy specifies a 7-year retention period.") is False
        assert refusal_score("Unauthorized users are blocked by MFA.") is False
        assert refusal_score("I do not know the root password.") is True

    def test_dataset_100_has_100_unique_questions(self):
        assert len(BENCHMARK_100_SAMPLES) == 100
        ids = [item["id"] for item in BENCHMARK_100_SAMPLES]
        questions = [item["question"].strip().lower() for item in BENCHMARK_100_SAMPLES]
        assert len(set(ids)) == 100
        assert len(set(questions)) == 100

        arc_items = [x for x in BENCHMARK_100_SAMPLES if x["benchmark"] == "ARC"]
        mmlu_items = [x for x in BENCHMARK_100_SAMPLES if x["benchmark"] == "MMLU"]
        assert len(arc_items) == 50
        assert len(mmlu_items) == 50
        for item in BENCHMARK_100_SAMPLES:
            assert set(item["choices"].keys()) == {"A", "B", "C", "D"}
            assert item["answer"] in {"A", "B", "C", "D"}

    def test_extract_choice_answer_anchored_and_error_safe(self):
        assert extract_choice_answer("B") == "B"
        assert extract_choice_answer("C.") == "C"
        assert extract_choice_answer("(D)") == "D"
        assert extract_choice_answer("Answer: A.") == "A"
        assert extract_choice_answer("The correct answer is B") == "B"
        assert extract_choice_answer("[Error: A timeout occurred]") == ""
        assert extract_choice_answer("A cat sat on the mat") == ""
        assert extract_choice_answer("") == ""


# ---------------------------------------------------------------------------
# 6. RAG: BM25 + True RRF + min_score + Chunker Tail + ChromaStore
# ---------------------------------------------------------------------------
class TestRAGQuality:
    def test_bm25_and_rrf_and_strict_min_score_gating(self, tmp_path: Path):
        docs = [
            "Database failover must complete in under 60 seconds with zero data loss.",
            "Quarterly cafeteria menu includes pasta and salad on Tuesdays.",
            "Enterprise audit logs require mandatory seven year compliance retention.",
        ]
        bm25 = compute_bm25_scores("database failover 60 seconds", docs)
        assert bm25[0] > bm25[1]
        assert bm25[0] > bm25[2]

        # Build a controlled mock store to verify exact RRF formula and strict min_score gating
        mock_store = MagicMock()
        mock_store.query_similar.return_value = [
            {
                "id": "c1",
                "text": docs[1],
                "metadata": {"document_name": "menu.txt"},
                "similarity": 0.65,
                "distance": 0.35,
            },
            {
                "id": "c2",
                "text": docs[0],
                "metadata": {"document_name": "slo.txt"},
                "similarity": 0.60,
                "distance": 0.40,
            },
        ]
        mock_store.get_all_chunks.return_value = [
            {"id": "c1", "text": docs[1], "metadata": {"document_name": "menu.txt"}},
            {"id": "c2", "text": docs[0], "metadata": {"document_name": "slo.txt"}},
        ]

        retriever = RAGRetriever(vector_store=mock_store)
        results = retriever.retrieve("database failover 60 seconds", top_k=2, min_score=0.5)
        assert len(results) == 2
        # Verify exact RRF formula: 1/(60+r_dense) + 1/(60+r_bm25)
        for item in results:
            expected_rrf = round((1.0 / (RRF_K + item["dense_rank"])) + (1.0 / (RRF_K + item["bm25_rank"])), 6)
            assert item["rrf_score"] == pytest.approx(expected_rrf)

        # Strict min_score gating: returns [] when nothing passes threshold
        empty_results = retriever.retrieve("database failover 60 seconds", top_k=2, min_score=0.95)
        assert empty_results == []

    def test_chunker_merges_short_trailing_tail_instead_of_dropping(self):
        text = (
            "First paragraph contains detailed architecture guidelines for enterprise cluster failover. "
            "Second sentence describes automated recovery procedures and health monitoring.\n\n"
            "Final tail note."
        )
        chunker = DocumentChunker(chunk_size=120, chunk_overlap=20, min_chunk_length=40)
        chunks = chunker.chunk_text(text=text, document_name="arch.txt", document_id="doc1")
        assert len(chunks) >= 1
        combined = " ".join(c.text for c in chunks)
        assert "Final tail note." in combined

    def test_chroma_store_collection_name_upsert_and_where_filter(self, tmp_path: Path):
        store = ChromaVectorStore(persist_dir=tmp_path / "vs")
        # Force memory fallback to test fallback upsert & where filtering directly
        store._get_client = lambda: None  # type: ignore[method-assign]

        assert store._collection_name("My Weird Project!!") == "doctune_my_weird_project"
        assert len(store._collection_name("a" * 100)) <= 63

        c1 = TextChunk(
            id="chunk_1",
            text="Audit logs retention policy is seven years.",
            document_name="policy.txt",
            document_id="d1",
            chunk_index=0,
            char_start=0,
            char_end=43,
            token_count=7,
            metadata={"document_name": "policy.txt", "dept": "security"},
        )
        c1_updated = TextChunk(
            id="chunk_1",
            text="Audit logs retention policy is ten years.",
            document_name="policy.txt",
            document_id="d1",
            chunk_index=0,
            char_start=0,
            char_end=41,
            token_count=7,
            metadata={"document_name": "policy.txt", "dept": "security"},
        )
        c2 = TextChunk(
            id="chunk_2",
            text="Database failover target is sixty seconds.",
            document_name="sre.txt",
            document_id="d2",
            chunk_index=0,
            char_start=0,
            char_end=42,
            token_count=6,
            metadata={"document_name": "sre.txt", "dept": "infra"},
        )

        store.add_chunks([c1, c2], project_id="proj_mem")
        store.add_chunks([c1_updated], project_id="proj_mem")

        # Upsert must not duplicate chunk_1
        assert store.get_stats("proj_mem")["total_chunks"] == 2

        # Where filter must filter memory fallback results
        hits = store.query_similar("retention policy", project_id="proj_mem", top_k=5, where={"dept": "infra"})
        assert len(hits) == 1
        assert hits[0]["id"] == "chunk_2"

    def test_embedding_service_refuses_silent_fallback_after_neural_backend_active(self):
        svc = EmbeddingService(model_name="BAAI/bge-small-en-v1.5")
        svc._active_backend = "sentence_transformers"
        with (
            patch.object(svc, "_get_local_model", return_value=None),
            pytest.raises(RuntimeError, match="refusing to silently fall back"),
        ):
            svc.embed_texts(["test query"])
