"""
pipeline/export_gguf.py
-----------------------
Converts fine-tuned merged Hugging Face models to GGUF format and generates
production-ready Ollama Modelfiles for local deployment.
"""

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from doctune.core.paths import OUTPUT_GGUF_DIR, PROJECT_ROOT
    from doctune.pipeline.common import Config
except ImportError:
    from common import PROJECT_ROOT, Config
    OUTPUT_GGUF_DIR = PROJECT_ROOT / "output_gguf"

GGUF_MAGIC = b"GGUF"


def _verify_gguf_magic(path: Path) -> bool:
    """Verify that a generated GGUF file exists and starts with the 4-byte GGUF magic header."""
    if not path.exists() or not path.is_file():
        return False
    try:
        with open(path, "rb") as f:
            return f.read(4) == GGUF_MAGIC
    except OSError:
        return False


def _find_converter_script() -> Optional[Path]:
    """Locate llama.cpp convert_hf_to_gguf.py Python script."""
    candidates = [
        shutil.which("convert_hf_to_gguf.py"),
        Path("/app/llama.cpp/convert_hf_to_gguf.py"),
        Path.home() / "llama.cpp" / "convert_hf_to_gguf.py",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


def _find_quantizer_binary() -> Optional[Path]:
    """Locate the native C++ llama-quantize executable."""
    candidates = [
        shutil.which("llama-quantize"),
        Path("/app/llama.cpp/build/bin/llama-quantize"),
        Path("/app/llama.cpp/llama-quantize"),
        Path.home() / "llama.cpp" / "build" / "bin" / "llama-quantize",
        Path.home() / "llama.cpp" / "llama-quantize",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


def detect_chat_template(model_dir: Path) -> Dict[str, Any]:
    """Detect model architecture and return optimal Ollama Modelfile configuration."""
    cfg_file = model_dir / "config.json"
    tok_file = model_dir / "tokenizer_config.json"

    arch = "llama"
    if cfg_file.exists():
        try:
            with open(cfg_file, "r", encoding="utf-8") as f:
                cfg_data = json.load(f)
            model_type = cfg_data.get("model_type", "").lower()
            if "qwen" in model_type:
                arch = "qwen"
            elif "mistral" in model_type:
                arch = "mistral"
            elif "gemma" in model_type:
                arch = "gemma"
        except Exception:
            pass

    if tok_file.exists():
        try:
            with open(tok_file, "r", encoding="utf-8") as f:
                tok_data = json.load(f)
            chat_tmpl = str(tok_data.get("chat_template", "")).lower()
            if "<|im_start|>" in chat_tmpl or "qwen" in chat_tmpl:
                arch = "qwen"
            elif "<start_of_turn>" in chat_tmpl or "gemma" in chat_tmpl:
                arch = "gemma"
            elif "<|start_header_id|>" in chat_tmpl:
                arch = "llama"
            elif "[inst]" in chat_tmpl:
                arch = "mistral"
        except Exception:
            pass

    if arch == "qwen":
        return {
            "template": '{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}{{ if .Prompt }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n{{ end }}<|im_start|>assistant\n{{ .Response }}<|im_end|>',
            "stops": ["<|im_start|>", "<|im_end|>"],
            "system_prompt": "You are an internal enterprise assistant fine-tuned on proprietary company documents. Answer accurately based on verified knowledge.",
        }
    elif arch == "gemma":
        return {
            "template": '{{ if .System }}<start_of_turn>user\n{{ .System }}\n\n{{ .Prompt }}<end_of_turn>\n{{ else if .Prompt }}<start_of_turn>user\n{{ .Prompt }}<end_of_turn>\n{{ end }}<start_of_turn>model\n{{ .Response }}<end_of_turn>',
            "stops": ["<start_of_turn>", "<end_of_turn>"],
            "system_prompt": "You are an internal enterprise assistant fine-tuned on proprietary company documents. Answer accurately based on verified knowledge.",
        }
    elif arch == "mistral":
        return {
            "template": '[INST] {{ if .System }}{{ .System }}\n\n{{ end }}{{ .Prompt }} [/INST] {{ .Response }}',
            "stops": ["[/INST]"],
            "system_prompt": "You are an internal enterprise assistant fine-tuned on proprietary company documents.",
        }
    else:  # Default: Llama 3
        return {
            "template": '{{ if .System }}<|start_header_id|>system<|end_header_id|>\n\n{{ .System }}<|eot_id|>{{ end }}{{ if .Prompt }}<|start_header_id|>user<|end_header_id|>\n\n{{ .Prompt }}<|eot_id|>{{ end }}<|start_header_id|>assistant<|end_header_id|>\n\n{{ .Response }}<|eot_id|>',
            "stops": ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"],
            "system_prompt": "You are an internal company assistant fine-tuned on private enterprise documentation. Answer factually, concisely, and cite verified information.",
        }


def generate_ollama_modelfile(
    gguf_filename: str,
    template_config: Dict[str, Any],
    system_prompt: Optional[str] = None,
) -> str:
    """Construct standard Ollama Modelfile syntax."""
    sys_prompt = system_prompt or template_config.get("system_prompt", "You are an internal company assistant.")
    lines = [
        f"FROM ./{gguf_filename}",
        f'TEMPLATE """{template_config["template"]}"""',
    ]
    for stop_token in template_config.get("stops", []):
        lines.append(f'PARAMETER stop "{stop_token}"')

    lines.append("PARAMETER temperature 0.3")
    lines.append("PARAMETER top_p 0.9")
    lines.append("PARAMETER num_ctx 4096")
    lines.append(f'SYSTEM """{sys_prompt}"""')
    return "\n".join(lines) + "\n"


def run_conversion(
    model_dir: Path,
    export_dir: Path,
    model_name: str = "doctune-model",
    quantization: str = "q4_k_m",
) -> Dict[str, Any]:
    """
    Convert merged Hugging Face model to GGUF format (two-stage: convert_hf_to_gguf.py -> llama-quantize)
    and generate an Ollama Modelfile. Returns status='error' if tools are missing or conversion fails.
    """
    model_dir = Path(model_dir)
    export_dir = Path(export_dir)
    quant_lower = quantization.lower()

    print("=" * 70, flush=True)
    print("EXPORT TO GGUF & OLLAMA MODELFILE", flush=True)
    print("=" * 70, flush=True)
    print(f"Source HF model : {model_dir}", flush=True)
    print(f"Target dir      : {export_dir}", flush=True)
    print(f"Model Tag       : {model_name}", flush=True)
    print(f"Quantization    : {quantization.upper()}", flush=True)
    print("=" * 70, flush=True)

    if not model_dir.exists():
        raise FileNotFoundError(f"Source model directory does not exist: {model_dir}")

    export_dir.mkdir(parents=True, exist_ok=True)
    gguf_filename = f"{model_name}-{quant_lower}.gguf"
    gguf_path = export_dir / gguf_filename

    # Stage 1: Locate convert_hf_to_gguf.py
    converter_script = _find_converter_script()
    if converter_script is None:
        msg = (
            "llama.cpp converter script 'convert_hf_to_gguf.py' was not found. "
            "Install llama.cpp (e.g., /app/llama.cpp or ~/llama.cpp) or ensure "
            "convert_hf_to_gguf.py is on PATH before exporting to GGUF."
        )
        print(f"[ERROR] {msg}", flush=True)
        return {
            "status": "error",
            "error": msg,
            "model_name": model_name,
            "quantization": quantization,
            "gguf_path": None,
        }

    needs_quantize = quant_lower not in ("f16", "bf16")
    quantizer_bin = _find_quantizer_binary() if needs_quantize else None
    if needs_quantize and quantizer_bin is None:
        msg = (
            f"Requested quantization '{quantization}' requires the native C++ 'llama-quantize' binary, "
            "which was not found on PATH or in llama.cpp build directories. "
            "Build llama.cpp with llama-quantize or export using --quantization f16."
        )
        print(f"[ERROR] {msg}", flush=True)
        return {
            "status": "error",
            "error": msg,
            "model_name": model_name,
            "quantization": quantization,
            "gguf_path": None,
        }

    stage1_outtype = "bf16" if quant_lower == "bf16" else "f16"
    stage1_path = gguf_path if not needs_quantize else (export_dir / f"{model_name}-{stage1_outtype}.tmp.gguf")

    # Execute Stage 1: Hugging Face -> f16/bf16 GGUF via Python converter
    try:
        print(f"Stage 1: Converting HF model to {stage1_outtype.upper()} GGUF using {converter_script}...", flush=True)
        cmd_stage1 = [
            sys.executable,
            str(converter_script),
            str(model_dir),
            "--outfile",
            str(stage1_path),
            "--outtype",
            stage1_outtype,
        ]
        res = subprocess.run(cmd_stage1, capture_output=True, text=True, check=True)
        if res.stdout:
            print(res.stdout, flush=True)
    except Exception as ex:
        stderr = getattr(ex, "stderr", "") or ""
        msg = f"Stage 1 GGUF conversion failed: {ex}. {stderr}".strip()
        print(f"[ERROR] {msg}", flush=True)
        if stage1_path.exists():
            stage1_path.unlink(missing_ok=True)
        return {
            "status": "error",
            "error": msg,
            "model_name": model_name,
            "quantization": quantization,
            "gguf_path": None,
        }

    if not _verify_gguf_magic(stage1_path):
        msg = f"Stage 1 output '{stage1_path}' failed GGUF magic header verification (expected b'GGUF')."
        print(f"[ERROR] {msg}", flush=True)
        stage1_path.unlink(missing_ok=True)
        return {
            "status": "error",
            "error": msg,
            "model_name": model_name,
            "quantization": quantization,
            "gguf_path": None,
        }

    # Execute Stage 2: f16/bf16 GGUF -> quantized GGUF via native llama-quantize binary
    if needs_quantize:
        try:
            print(f"Stage 2: Quantizing to {quant_lower.upper()} using {quantizer_bin}...", flush=True)
            cmd_stage2 = [
                str(quantizer_bin),
                str(stage1_path),
                str(gguf_path),
                quant_lower.upper(),
            ]
            res2 = subprocess.run(cmd_stage2, capture_output=True, text=True, check=True)
            if res2.stdout:
                print(res2.stdout, flush=True)
        except Exception as ex:
            stderr = getattr(ex, "stderr", "") or ""
            msg = f"Stage 2 llama-quantize failed: {ex}. {stderr}".strip()
            print(f"[ERROR] {msg}", flush=True)
            stage1_path.unlink(missing_ok=True)
            gguf_path.unlink(missing_ok=True)
            return {
                "status": "error",
                "error": msg,
                "model_name": model_name,
                "quantization": quantization,
                "gguf_path": None,
            }
        finally:
            stage1_path.unlink(missing_ok=True)

        if not _verify_gguf_magic(gguf_path):
            msg = f"Stage 2 quantized output '{gguf_path}' failed GGUF magic header verification."
            print(f"[ERROR] {msg}", flush=True)
            gguf_path.unlink(missing_ok=True)
            return {
                "status": "error",
                "error": msg,
                "model_name": model_name,
                "quantization": quantization,
                "gguf_path": None,
            }

    # 2. Build Ollama Modelfile
    tmpl_cfg = detect_chat_template(model_dir)
    modelfile_content = generate_ollama_modelfile(gguf_filename, tmpl_cfg)
    modelfile_path = export_dir / "Modelfile"

    with open(modelfile_path, "w", encoding="utf-8") as f:
        f.write(modelfile_content)

    # 3. Create run_ollama.sh convenience script with shell-safe quoting
    quoted_model = shlex.quote(model_name)
    run_script_path = export_dir / "run_ollama.sh"
    with open(run_script_path, "w", encoding="utf-8") as f:
        f.write(f"""#!/usr/bin/env bash
# Deploy {quoted_model} to local Ollama
set -euo pipefail

cd "$(dirname "$0")"
echo "Creating Ollama model {quoted_model} from Modelfile..."
ollama create {quoted_model} -f Modelfile
echo "Done! Run model with: ollama run {quoted_model}"
""")
    run_script_path.chmod(0o755)

    print("\nModelfile created:")
    print("-" * 50)
    print(modelfile_content)
    print("-" * 50)
    print(f"Export package created at: {export_dir}")
    print(f"GGUF Path: {gguf_path}")
    print(f"Modelfile: {modelfile_path}")
    print("=" * 70, flush=True)

    return {
        "status": "success",
        "model_name": model_name,
        "quantization": quantization,
        "gguf_path": str(gguf_path),
        "modelfile_path": str(modelfile_path),
        "run_script_path": str(run_script_path),
        "conversion_method": "llama_cpp",
    }


def main():
    cfg = Config.load()
    parser = argparse.ArgumentParser(description="Export Hugging Face Model to GGUF and Ollama")
    parser.add_argument("--model-dir", type=Path, default=cfg.output_merged)
    parser.add_argument("--export-dir", type=Path, default=OUTPUT_GGUF_DIR)
    parser.add_argument("--model-name", type=str, default="doctune-llama3-8b")
    parser.add_argument(
        "--quantization",
        type=str,
        default="q4_k_m",
        choices=["q4_k_m", "q5_k_m", "q8_0", "f16", "bf16"],
    )
    args = parser.parse_args()

    result = run_conversion(
        model_dir=args.model_dir,
        export_dir=args.export_dir,
        model_name=args.model_name,
        quantization=args.quantization,
    )
    if result.get("status") != "success":
        sys.exit(1)


if __name__ == "__main__":
    main()
