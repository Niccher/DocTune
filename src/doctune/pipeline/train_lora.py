"""
pipeline/train_lora.py
----------------------
LoRA (Low-Rank Adaptation) fine-tuning in bfloat16.
"""

import argparse
import json
from pathlib import Path
from typing import Optional

try:
    from doctune.pipeline.common import Config
except ImportError:
    from common import Config


def train(cfg: Config, callbacks: Optional[list] = None, resume_from_checkpoint: Optional[str] = None) -> Path:
    """Execute LoRA fine-tuning using unified runner."""
    from doctune.pipeline.trainer.runner import run_training
    return run_training(
        cfg=cfg,
        method="lora",
        callbacks=callbacks,
        resume_from_checkpoint=resume_from_checkpoint,
    )


def main(config_path: Optional[str] = None, resume_checkpoint: Optional[str] = None):
    if config_path and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = Config.from_dict(json.load(f))
    else:
        cfg = Config.load()
    train(cfg, resume_from_checkpoint=resume_checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA Fine-Tuning")
    parser.add_argument("--config-json", type=str, default=None, help="Path to JSON configuration file")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None, help="Path to checkpoint directory or 'auto'")
    args = parser.parse_args()
    main(config_path=args.config_json, resume_checkpoint=args.resume_from_checkpoint)
