"""
pipeline/train_qlora.py
-----------------------
QLoRA (Quantized LoRA) fine-tuning in 4-bit.
"""

import time
import json
import argparse
from pathlib import Path
from typing import Optional

try:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, TrainerCallback
    from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
    from trl import SFTTrainer, SFTConfig
except ImportError:
    torch = None
    load_dataset = None
    AutoModelForCausalLM = None
    BitsAndBytesConfig = None
    TrainerCallback = object
    LoraConfig = None
    prepare_model_for_kbit_training = None
    get_peft_model = None
    SFTTrainer = None
    SFTConfig = None

try:
    from doctune.pipeline.common import Config, get_tokenizer, print_trainable_parameters
except ImportError:
    from common import Config, get_tokenizer, print_trainable_parameters


class MetricLoggingCallback(TrainerCallback):
    """Logs metrics in structured JSON format for web dashboard consumption."""
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            payload = {"step": state.global_step, "epoch": round(state.epoch or 0, 4), **logs}
            print(f"[METRIC_JSON] {json.dumps(payload)}", flush=True)


def train(cfg: Config, callbacks: Optional[list] = None, resume_from_checkpoint: Optional[str] = None) -> Path:
    """Execute QLoRA fine-tuning using unified runner."""
    from doctune.pipeline.trainer.runner import run_training
    return run_training(
        cfg=cfg,
        method="qlora",
        callbacks=callbacks,
        resume_from_checkpoint=resume_from_checkpoint,
    )


def main(config_path: Optional[str] = None, resume_checkpoint: Optional[str] = None):
    if config_path and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = Config.from_dict(json.load(f))
    else:
        cfg = Config()
    train(cfg, resume_from_checkpoint=resume_checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QLoRA Fine-Tuning")
    parser.add_argument("--config-json", type=str, default=None, help="Path to JSON configuration file")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None, help="Path to checkpoint directory or 'auto'")
    args = parser.parse_args()
    main(config_path=args.config_json, resume_checkpoint=args.resume_from_checkpoint)
