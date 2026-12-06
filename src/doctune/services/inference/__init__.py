"""
web/services/inference/__init__.py
----------------------------------
Modular LLM inference subsystem supporting llama.cpp (default), Ollama, and PyTorch backends.
"""

from doctune.services.inference.base import InferenceBackend
from doctune.services.inference.llamacpp_backend import LlamaCppBackend
from doctune.services.inference.ollama_backend import OllamaBackend
from doctune.services.inference.hf_backend import HuggingFaceBackend
from doctune.services.inference.manager import inference_manager, InferenceManager

__all__ = [
    "InferenceBackend",
    "LlamaCppBackend",
    "OllamaBackend",
    "HuggingFaceBackend",
    "InferenceManager",
    "inference_manager",
]
