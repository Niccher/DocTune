# Local Engineering Development Setup

This document guides engineers and contributors who are editing code directly on their workstation without running the complete Docker stack.

---

## 1. Prerequisites

* **OS**: Linux (Ubuntu 22.04+ / Debian 12 / Arch), macOS, or WSL2.
* **Python**: 3.11 or 3.12 with `python3-venv` and `pip`.
* **C/C++ Compiler**: `gcc` / `g++` (required for native extensions such as `bitsandbytes` or `sentencepiece`).

---

## 2. Environment Setup

```bash
# Clone the repository and switch to the dev staging branch
git clone https://github.com/Niccher/DocTune.git
cd DocTune
git checkout dev

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install package in editable mode with web + dev dependencies
pip install -e ".[web,dev]"
# Optional: install ML worker dependencies for local fine-tuning
pip install -e ".[worker]"

# Copy environment template
cp .env.example .env

# Run the automated test suite
.venv/bin/pytest -q

# Launch development web server (hot reload enabled)
doctune-web --reload
```
