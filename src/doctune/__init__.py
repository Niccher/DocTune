"""DocTune Studio — Enterprise LLM fine-tuning, data preparation, and evaluation platform."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("doctune-studio")
except PackageNotFoundError:
    __version__ = "1.4.0"

__all__ = ["__version__"]
