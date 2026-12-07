"""
pipeline/trainer/runner.py
--------------------------
Unified runner orchestrating the complete model fine-tuning lifecycle.
Handles deterministic seeding, pre-flight checks, dataset tokenization preview,
training execution with Auto-OOM recovery, reproducibility manifest generation,
and adapter persistence.
"""

import gc
import hashlib
import json
import logging
import random
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

from doctune.pipeline.common import Config, get_run_artifacts_dir, get_tokenizer
from doctune.pipeline.hardware import get_hardware_profile
from doctune.pipeline.trainer.builder import (
    build_data_collator,
    build_dataset_and_eval,
    build_model_and_peft,
    build_training_arguments,
)
from doctune.pipeline.trainer.callbacks import HeartbeatAndCancelCallback, MetricLoggingCallback

logger = logging.getLogger("doctune.trainer.runner")

try:
    import numpy as np
except ImportError:
    np = None

try:
    import peft
    import torch
    import transformers
    import trl
    from transformers import EarlyStoppingCallback
    from trl import SFTTrainer
    HAS_ML = True
except ImportError:
    torch = None
    transformers = None
    peft = None
    trl = None
    SFTTrainer = None
    EarlyStoppingCallback = None
    HAS_ML = False


def set_all_seeds(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, PyTorch, and Transformers."""
    random.seed(seed)
    if np is not None:
        np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    if transformers is not None and hasattr(transformers, "set_seed"):
        transformers.set_seed(seed)


def _compute_file_sha256(path: Path) -> Optional[str]:
    """Compute SHA-256 hex digest of a dataset file."""
    try:
        if not path.exists() or not path.is_file():
            return None
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _is_cuda_oom(exc: BaseException) -> bool:
    """Detect CUDA out-of-memory exceptions across PyTorch versions."""
    if (
        torch is not None
        and hasattr(torch, "cuda")
        and hasattr(torch.cuda, "OutOfMemoryError")
        and isinstance(exc, torch.cuda.OutOfMemoryError)
    ):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def get_git_commit_hash() -> str:
    """Retrieve current repository git commit SHA for auditability."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        return res.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _build_split_metadata(cfg: Config, train_ds: Any, eval_ds: Optional[Any]) -> Dict[str, Any]:
    """Construct train/validation split metadata for manifest reproducibility."""
    train_cols = getattr(train_ds, "column_names", []) or []
    has_source_doc = "source_doc" in train_cols
    train_docs = len(set(train_ds["source_doc"])) if has_source_doc else None
    eval_docs = len(set(eval_ds["source_doc"])) if (eval_ds is not None and has_source_doc) else None

    if eval_ds is None:
        strategy = "none"
    elif has_source_doc and train_docs and eval_docs:
        strategy = "document_grouped"
    else:
        strategy = "random"

    return {
        "strategy": strategy,
        "val_split": cfg.val_split,
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds) if eval_ds is not None else 0,
        "train_docs": train_docs,
        "eval_docs": eval_docs,
    }


def run_training(
    cfg: Config,
    method: str = "qlora",
    callbacks: Optional[list] = None,
    resume_from_checkpoint: Optional[str] = None,
    job_id: Optional[str] = None,
) -> Path:
    """
    Execute unified training with isolated artifact trees, hardware profiling,
    deterministic seeding, Auto-OOM recovery, train/val splitting, and
    reproducibility manifests.
    """
    if not HAS_ML or SFTTrainer is None:
        raise ImportError("Machine learning libraries (torch, transformers, peft, trl) are required.")

    set_all_seeds(cfg.seed)

    # Invariant: Hardware profile probe must precede model loading to dynamically tier
    # precision (bfloat16 vs float16), optimizer (paged_adamw_8bit vs adamw_torch),
    # and gradient accumulation steps based on detected GPU VRAM headroom.
    hw = get_hardware_profile()
    run_id = cfg.run_id or f"run_{method.lower()}_{int(time.time())}"

    # Invariant: Trainer checkpoints go under artifacts/runs/<run_id>/checkpoints so
    # resume discovery matches, while final weights go under artifacts/runs/<run_id>/adapter.
    run_artifacts_dir = Path(cfg.output_dir) if cfg.output_dir else get_run_artifacts_dir(run_id)
    checkpoints_dir = run_artifacts_dir / "checkpoints"
    output_dir = run_artifacts_dir / "adapter"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72, flush=True)
    print(f"DOCTUNE UNIFIED TRAINER — [{method.upper()}]", flush=True)
    print("=" * 72, flush=True)
    print(f"Run ID       : {run_id}", flush=True)
    print(f"Model        : {cfg.model_id}", flush=True)
    print(f"Hardware     : {hw.device_name} ({hw.device.upper()}, {hw.vram_gb} GB VRAM)", flush=True)
    print(f"Precision    : {hw.recommended_dtype} (Optimizer: {hw.recommended_optim})", flush=True)
    print(f"Dataset      : {cfg.dataset_path}", flush=True)
    print(f"Checkpoints  : {checkpoints_dir}", flush=True)
    print(f"Output Path  : {output_dir}", flush=True)
    print(f"LoRA Rank    : r={cfg.lora_r}, alpha={cfg.lora_alpha}, dropout={cfg.lora_dropout}", flush=True)
    print(f"Target Mods  : {cfg.target_modules}", flush=True)
    print(f"Loss Masking : {cfg.loss_on} (only on completions)", flush=True)
    print(f"Seed         : {cfg.seed}", flush=True)
    if resume_from_checkpoint:
        print(f"Resume State : {resume_from_checkpoint}", flush=True)
    print("=" * 72, flush=True)

    # 1. Tokenizer & Chat Template Verification
    tokenizer = get_tokenizer(cfg.model_id)

    # 2. Dataset and Validation Split
    train_ds, eval_ds = build_dataset_and_eval(cfg, tokenizer)
    has_eval = eval_ds is not None

    # Pre-flight: Render sample chat template formatting for preview
    try:
        sample_messages = train_ds[0].get("messages")
        if sample_messages:
            rendered = tokenizer.apply_chat_template(sample_messages, tokenize=False)
            print("\n--- [PRE-FLIGHT] Chat Template Formatting Sample ---", flush=True)
            print(rendered[:400] + "..." if len(rendered) > 400 else rendered, flush=True)
            print("-" * 52 + "\n", flush=True)
    except Exception as ex:
        logger.debug("Chat template preview omitted: %s", ex)

    # 3. Model and PEFT
    model, peft_config = build_model_and_peft(cfg, hw, method=method)

    # Avoid double PEFT wrapping: if model is already a PeftModel, do not also pass peft_config
    is_already_peft = hasattr(model, "peft_config") or (
        peft is not None and hasattr(peft, "PeftModel") and isinstance(model, peft.PeftModel)
    )
    trainer_peft_config = None if is_already_peft else peft_config

    # 4. Collator & Loss Masking
    data_collator = build_data_collator(cfg, tokenizer)

    # 5. Callbacks
    cb_list = [
        MetricLoggingCallback(),
        HeartbeatAndCancelCallback(run_id=run_id, job_id=job_id),
    ]

    patience = getattr(cfg, "early_stopping_patience", 3)
    if has_eval and patience and EarlyStoppingCallback is not None:
        cb_list.append(EarlyStoppingCallback(early_stopping_patience=patience))
        print(f"Early stopping enabled (metric: eval_loss, patience={patience})", flush=True)

    if callbacks:
        cb_list.extend(callbacks)

    # 6. Train Execution with Auto-OOM Recovery (up to 2 retries)
    resume_arg: Any = None
    if resume_from_checkpoint:
        if str(resume_from_checkpoint).lower() in ("true", "auto", "1", "latest"):
            resume_arg = True
        else:
            resume_arg = str(resume_from_checkpoint)

    start_time = time.time()
    max_oom_retries = 2
    oom_retries = 0
    train_result = None
    trainer = None

    while True:
        training_args = build_training_arguments(
            cfg,
            hw,
            method=method,
            has_eval=has_eval,
            output_dir=checkpoints_dir,
            has_completion_collator=(data_collator is not None),
        )

        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tokenizer,
            data_collator=data_collator,
            peft_config=trainer_peft_config,
            callbacks=cb_list,
        )

        print(
            f"\nExecuting model optimization pass (batch_size={cfg.per_device_train_batch_size}, "
            f"grad_accum={cfg.gradient_accumulation_steps})...",
            flush=True,
        )
        try:
            train_result = trainer.train(resume_from_checkpoint=resume_arg)
            break
        except Exception as exc:
            if _is_cuda_oom(exc) and oom_retries < max_oom_retries and cfg.per_device_train_batch_size > 1:
                oom_retries += 1
                old_bs = cfg.per_device_train_batch_size
                old_ga = cfg.gradient_accumulation_steps
                cfg.per_device_train_batch_size = max(1, old_bs // 2)
                cfg.gradient_accumulation_steps = old_ga * 2

                logger.warning(
                    "CUDA OOM detected (retry %d/%d). Reducing per_device_train_batch_size %d -> %d "
                    "and increasing gradient_accumulation_steps %d -> %d to preserve effective batch size.",
                    oom_retries,
                    max_oom_retries,
                    old_bs,
                    cfg.per_device_train_batch_size,
                    old_ga,
                    cfg.gradient_accumulation_steps,
                )
                print(
                    f"[AUTO-OOM RECOVERY] Retry {oom_retries}/{max_oom_retries}: "
                    f"batch_size {old_bs}->{cfg.per_device_train_batch_size}, "
                    f"grad_accum {old_ga}->{cfg.gradient_accumulation_steps}",
                    flush=True,
                )
                del trainer
                gc.collect()
                if torch is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            raise

    elapsed_sec = time.time() - start_time
    print(f"\nTraining completed in {elapsed_sec / 60:.1f} minutes ({elapsed_sec:.0f} seconds)", flush=True)

    # 7. Save Final Weights and Tokenizer to isolated adapter directory
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # 8. Reproducibility Manifest
    dataset_sha256 = cfg.dataset_sha256 or _compute_file_sha256(Path(cfg.dataset_path))
    split_metadata = _build_split_metadata(cfg, train_ds, eval_ds)

    manifest = {
        "run_id": run_id,
        "method": method,
        "model_id": cfg.model_id,
        "seed": cfg.seed,
        "dataset_sha256": dataset_sha256,
        "split": split_metadata,
        "oom_retries": oom_retries,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "duration_seconds": round(elapsed_sec, 1),
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds) if eval_ds is not None else 0,
        "train_loss": getattr(train_result, "training_loss", None),
        "git_commit": get_git_commit_hash(),
        "libraries": {
            "torch": torch.__version__ if torch else None,
            "transformers": transformers.__version__ if transformers else None,
            "peft": peft.__version__ if peft else None,
            "trl": trl.__version__ if trl else None,
        },
        "hardware": hw.to_dict(),
        "resolved_config": cfg.to_dict(),
    }

    manifest_path = run_artifacts_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Weights saved to: {output_dir}", flush=True)
    print(f"Manifest saved to: {manifest_path}", flush=True)
    return output_dir
