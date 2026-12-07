"""
pipeline/trainer/builder.py
---------------------------
Modular builder components for fine-tuning pipelines:
model instantiation, PEFT adapter configuration, dataset splitting,
loss masking data collators, and hardware-optimized training arguments.
"""

import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from doctune.pipeline.common import Config, print_trainable_parameters
from doctune.pipeline.hardware import HardwareProfile, configure_training_hardware

logger = logging.getLogger("doctune.trainer.builder")

try:
    import torch
    from datasets import Dataset, load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from trl import DataCollatorForCompletionOnlyLM, SFTConfig
    HAS_ML = True
except ImportError:
    torch = None
    load_dataset = None
    Dataset = None
    AutoModelForCausalLM = None
    BitsAndBytesConfig = None
    LoraConfig = None
    prepare_model_for_kbit_training = None
    get_peft_model = None
    SFTConfig = None
    DataCollatorForCompletionOnlyLM = None
    HAS_ML = False


def build_model_and_peft(
    cfg: Config,
    hw: HardwareProfile,
    method: str = "qlora",
) -> Tuple[Any, Optional[Any]]:
    """
    Build and configure base causal language model and PEFT adapter wrappers.
    Adapts seamlessly across QLoRA (4-bit), LoRA (16-bit), and Full Fine-Tuning.
    """
    if not HAS_ML:
        raise ImportError("Machine learning libraries (torch, transformers, peft) are required.")

    hw_opts = configure_training_hardware(method=method, hw=hw)
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(hw_opts["torch_dtype"], torch.float32)

    is_qlora = method.lower() in ("qlora", "sft-qlora")
    is_lora = method.lower() in ("lora", "sft-lora")
    is_fft = method.lower() in ("fft", "sft-full")

    model_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": torch_dtype,
    }

    if hw.device == "cuda":
        model_kwargs["device_map"] = "auto"

    # Attention implementation
    if hw_opts.get("attn_implementation") == "flash_attention_2":
        model_kwargs["attn_implementation"] = "flash_attention_2"
    elif hw_opts.get("attn_implementation") == "sdpa":
        model_kwargs["attn_implementation"] = "sdpa"

    # 1. QLoRA 4-bit Quantization Setup
    if is_qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )
        model_kwargs["quantization_config"] = bnb_config

    logger.info("Instantiating base model: %s (precision: %s)", cfg.model_id, torch_dtype)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, **model_kwargs)

    # Required when gradient checkpointing is active
    if hasattr(model, "config") and model.config is not None:
        model.config.use_cache = False

    # 2. Prepare gradient checkpointing & k-bit / LoRA gradients
    if is_qlora:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    elif is_lora:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    elif is_fft:
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # 3. PEFT Adapter Setup
    peft_config = None
    if is_qlora or is_lora:
        # Default to all-linear target modules if unspecified or set to default (PEFT >= 0.10)
        target_mods: Any = list(cfg.target_modules) if cfg.target_modules else "all-linear"
        if target_mods == ["all-linear"] or target_mods == ("all-linear",):
            target_mods = "all-linear"

        peft_config = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=target_mods,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_config)
        print_trainable_parameters(model)

    return model, peft_config


def build_dataset_and_eval(
    cfg: Config,
    tokenizer: Any,
) -> Tuple[Any, Optional[Any]]:
    """
    Load dataset from JSONL, perform document-grouped train/validation split
    when `source_doc` metadata is present (or random split otherwise, min 20 samples),
    and return (train_dataset, eval_dataset).
    """
    if not HAS_ML:
        raise ImportError("datasets package required.")

    ds_path = Path(cfg.dataset_path)
    if not ds_path.exists():
        raise FileNotFoundError(f"Dataset not found at {ds_path}")

    raw_ds = load_dataset("json", data_files=str(ds_path), split="train")
    total_samples = len(raw_ds)
    logger.info("Loaded %d dataset examples from %s", total_samples, ds_path)

    val_split = getattr(cfg, "val_split", 0.1)
    if val_split and val_split > 0 and total_samples >= 20:
        # Prefer document-grouped splitting when `source_doc` is available with >= 2 distinct docs
        col_names = getattr(raw_ds, "column_names", []) or []
        if "source_doc" in col_names:
            doc_to_indices: Dict[str, List[int]] = defaultdict(list)
            for idx, doc in enumerate(raw_ds["source_doc"]):
                key = str(doc).strip() if doc else f"__unknown_{idx}"
                doc_to_indices[key].append(idx)

            distinct_docs = list(doc_to_indices.keys())
            if len(distinct_docs) >= 2:
                rng = random.Random(cfg.seed)
                rng.shuffle(distinct_docs)
                target_val = max(1, int(round(total_samples * val_split)))
                val_indices: List[int] = []
                train_indices: List[int] = []

                for i, doc_key in enumerate(distinct_docs):
                    indices = doc_to_indices[doc_key]
                    # Keep at least 1 document in train
                    if len(val_indices) < target_val and (i < len(distinct_docs) - 1):
                        val_indices.extend(indices)
                    else:
                        train_indices.extend(indices)

                if train_indices and val_indices:
                    train_ds = raw_ds.select(sorted(train_indices))
                    eval_ds = raw_ds.select(sorted(val_indices))
                    logger.info(
                        "Document-grouped split: %d training and %d validation samples across %d documents",
                        len(train_ds),
                        len(eval_ds),
                        len(distinct_docs),
                    )
                    return train_ds, eval_ds

        split_dict = raw_ds.train_test_split(test_size=val_split, seed=cfg.seed)
        train_ds = split_dict["train"]
        eval_ds = split_dict["test"]
        logger.info("Split dataset into %d training and %d validation samples", len(train_ds), len(eval_ds))
        return train_ds, eval_ds

    return raw_ds, None


def _find_subsequence_positions(seq: List[int], subseq: List[int]) -> List[int]:
    """Find all start indices where `subseq` occurs in `seq`."""
    sub_len = len(subseq)
    if sub_len == 0 or len(seq) < sub_len:
        return []
    positions: List[int] = []
    i = 0
    limit = len(seq) - sub_len + 1
    while i < limit:
        if seq[i : i + sub_len] == subseq:
            positions.append(i)
            i += sub_len
        else:
            i += 1
    return positions


class CompletionOnlyDataCollator:
    """
    Robust completion-only loss masking collator.
    Pads variable-length sequences via `tokenizer.pad(...)`, masks pad tokens
    with -100, and masks all non-assistant tokens (including multi-turn user/system
    prompts) with -100 so gradients are only computed on assistant completions.
    """

    def __init__(
        self,
        response_template: str,
        tokenizer: Any,
        instruction_template: Optional[str] = None,
        ignore_index: int = -100,
    ):
        self.response_template = response_template
        self.instruction_template = instruction_template
        self.tokenizer = tokenizer
        self.ignore_index = ignore_index
        self.response_token_ids = tokenizer.encode(response_template, add_special_tokens=False)
        self.instruction_token_ids = (
            tokenizer.encode(instruction_template, add_special_tokens=False)
            if instruction_template
            else []
        )

    def __call__(self, examples: list) -> Dict[str, Any]:
        # Strip pre-existing labels before padding so tokenizer.pad handles variable lengths cleanly
        features = []
        for ex in examples:
            feat = {k: v for k, v in ex.items() if k != "labels"}
            features.append(feat)

        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        input_ids = batch["input_ids"]
        attention_mask = batch.get("attention_mask")
        labels = input_ids.clone()

        resp_len = len(self.response_token_ids)
        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        pad_token_id = getattr(self.tokenizer, "pad_token_id", None)

        if resp_len > 0:
            for i in range(len(input_ids)):
                seq = input_ids[i].tolist()
                # Effective (non-padded) sequence length
                if attention_mask is not None:
                    seq_len = int(attention_mask[i].sum().item())
                else:
                    seq_len = len(seq)
                active_seq = seq[:seq_len]

                resp_positions = _find_subsequence_positions(active_seq, self.response_token_ids)
                if not resp_positions:
                    labels[i, :] = self.ignore_index
                    continue

                inst_positions = (
                    _find_subsequence_positions(active_seq, self.instruction_token_ids)
                    if self.instruction_token_ids
                    else []
                )

                # Mask everything first, then unmask only assistant completion spans
                labels[i, :] = self.ignore_index

                for r_idx, r_pos in enumerate(resp_positions):
                    span_start = r_pos + resp_len
                    if span_start >= seq_len:
                        continue

                    next_r_pos = resp_positions[r_idx + 1] if (r_idx + 1) < len(resp_positions) else seq_len
                    # Find earliest instruction boundary after span_start
                    next_inst = next((p for p in inst_positions if p >= span_start), seq_len)
                    span_end = min(next_r_pos, next_inst, seq_len)

                    # If no instruction template matched and there is a subsequent assistant turn,
                    # stop after the first EOS token in this turn so intermediate user tokens stay masked
                    if next_inst == seq_len and (r_idx + 1) < len(resp_positions) and eos_token_id is not None:
                        for pos in range(span_start, span_end):
                            if active_seq[pos] == eos_token_id:
                                span_end = pos + 1
                                break

                    labels[i, span_start:span_end] = input_ids[i, span_start:span_end]

        # Always mask pad tokens
        if attention_mask is not None:
            labels[attention_mask == 0] = self.ignore_index
        elif pad_token_id is not None:
            labels[input_ids == pad_token_id] = self.ignore_index

        batch["labels"] = labels
        return batch


def build_data_collator(
    cfg: Config,
    tokenizer: Any,
) -> Optional[Any]:
    """
    Build response-only / completion-only loss masking collator when loss_on == 'assistant'.
    Prevents model from wasting capacity memorizing prompt tokens.
    """
    loss_on = getattr(cfg, "loss_on", "assistant")
    if loss_on != "assistant" or not HAS_ML:
        return None

    # Detect assistant response & user instruction delimiters from tokenizer chat template
    response_template = None
    instruction_template = None
    chat_template = getattr(tokenizer, "chat_template", "") or ""
    model_id_lower = cfg.model_id.lower()

    if "<|start_header_id|>assistant<|end_header_id|>" in chat_template or "llama-3" in model_id_lower:
        response_template = "<|start_header_id|>assistant<|end_header_id|>\n\n"
        instruction_template = "<|start_header_id|>user<|end_header_id|>\n\n"
    elif "<|im_start|>assistant" in chat_template or "qwen" in model_id_lower:
        response_template = "<|im_start|>assistant\n"
        instruction_template = "<|im_start|>user\n"
    elif "<start_of_turn>model" in chat_template or "gemma" in model_id_lower:
        response_template = "<start_of_turn>model\n"
        instruction_template = "<start_of_turn>user\n"
    elif "[/INST]" in chat_template or "mistral" in model_id_lower:
        response_template = "[/INST]"
        instruction_template = "[INST]"
    else:
        response_template = "assistant\n"
        instruction_template = "user\n"

    # Try TRL DataCollatorForCompletionOnlyLM first if available
    if DataCollatorForCompletionOnlyLM is not None:
        try:
            collator = DataCollatorForCompletionOnlyLM(
                response_template=response_template,
                instruction_template=instruction_template,
                tokenizer=tokenizer,
            )
            logger.info("Enabled TRL completion-only loss masking with delimiter: %r", response_template)
            return collator
        except Exception as ex:
            logger.debug(
                "TRL DataCollatorForCompletionOnlyLM initialization failed: %s, falling back to built-in collator",
                ex,
            )

    # Fallback to robust built-in completion collator
    try:
        collator = CompletionOnlyDataCollator(
            response_template=response_template,
            instruction_template=instruction_template,
            tokenizer=tokenizer,
        )
        logger.info("Enabled built-in completion-only loss masking with delimiter: %r", response_template)
        return collator
    except Exception as ex:
        logger.warning("Could not initialize completion loss masking collator: %s", ex)
        return None


def build_training_arguments(
    cfg: Config,
    hw: HardwareProfile,
    method: str = "qlora",
    has_eval: bool = False,
    output_dir: Optional[Path] = None,
    has_completion_collator: bool = False,
) -> Any:
    """
    Construct optimized Hugging Face / TRL SFTConfig with cosine learning rate
    schedules, gradient checkpointing, early stopping, and step-based validation.
    """
    if not HAS_ML:
        raise ImportError("trl package required.")

    hw_opts = configure_training_hardware(method=method, hw=hw)
    out_dir = str(output_dir or cfg.output_dir or cfg.output_qlora)

    is_fft = method.lower() in ("fft", "sft-full")
    learning_rate = cfg.learning_rate_fft if is_fft else cfg.learning_rate_lora

    # Packing is incompatible with completion-only masking collators
    packing = bool(getattr(cfg, "packing", False)) and not has_completion_collator

    eval_strategy = "steps" if has_eval else "no"
    eval_steps = cfg.logging_steps * 5 if has_eval else None
    load_best = bool(has_eval)
    metric_best = "eval_loss" if has_eval else None

    return SFTConfig(
        output_dir=out_dir,
        max_seq_length=cfg.max_seq_length,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        num_train_epochs=cfg.num_train_epochs,
        logging_steps=cfg.logging_steps,
        eval_strategy=eval_strategy,
        eval_steps=eval_steps,
        save_strategy="steps" if has_eval else "epoch",
        save_steps=eval_steps if has_eval else None,
        save_total_limit=3,
        load_best_model_at_end=load_best,
        metric_for_best_model=metric_best,
        bf16=hw_opts["bf16"],
        fp16=hw_opts["fp16"],
        optim=hw_opts["optim"],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        packing=packing,
        report_to="none",
        seed=cfg.seed,
    )
