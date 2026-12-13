# MLX Foundry

[![PyPI version](https://img.shields.io/badge/pypi-v0.3.0-blue.svg)](https://pypi.org/project/mlx-foundry/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M1%20%7C%20M2%20%7C%20M3%20%7C%20M4-black.svg)]()

> A professional CLI pipeline for converting, benchmarking, and publishing HuggingFace models to Apple MLX format with publication-grade model cards.

---

## Features

- **Multi-Quantization in One Run**: Convert any HuggingFace model to 4-bit, 8-bit, and 16-bit MLX format.
- **Automated Benchmarking**: Profile tokens/second, time to first token (TTFT), and peak memory usage on Apple Silicon unified memory.
- **Professional Model Cards**: Generate publication-ready HuggingFace model cards featuring reproducible commands, benchmark tables, and hardware guides.
- **One-Command Hub Publishing**: Create repositories, assign appropriate tags (`mlx`, `safetensors`, `conversational`, etc.), and upload with automatic cleanup.
- **Social Post Generation**: Instantly create ready-to-share summaries formatted for X/Twitter and Reddit (`r/LocalLLaMA`).
- **Optional LiteRT-LM Export**: Compile Gemma, Llama, Qwen, and Phi checkpoints to Google AI Edge `.litertlm` flatbuffers when `ai-edge-torch` is installed. The backend fails closed if the compiler is absent; it never writes placeholder weights or invented benchmark numbers.
- **Built-in Cleanup and Optional Resource Governance**: Includes local output cleanup after Hub upload (`cleanup=True`, disable with `--no-cleanup`), Hugging Face source cache pruning (`--prune-source-cache` / `cleanup_model_cache`), and fallback `gc.collect()` memory reclamation out of the box. Optionally integrates `wardstone` (`ThermalResourceGovernor`, `SlotLease`, and accelerator cache flushing) when installed in the runtime environment.

---

## Requirements

- **macOS** with Apple Silicon (M1/M2/M3/M4)
- **Python >= 3.10**
- `mlx-lm` and HuggingFace credentials (`hf auth login`)
- Optional for LiteRT export: `ai-edge-torch` and `mediapipe-genai`

---

## Installation

```bash
pip install mlx-foundry
```

Or install from source for development:

```bash
git clone https://github.com/SirSahOl/mlx-foundry.git
cd mlx-foundry
pip install -e ".[dev]"
```

---

## Quick Start

Run the end-to-end pipeline to convert, benchmark, generate model cards, and publish:

```bash
mlx-foundry pipeline \
    --model Qwen/Qwen3-0.6B \
    --author SirSahOl \
    --quants 4,8,16
```

### Dry Run (Local only, skip publishing)

```bash
mlx-foundry pipeline \
    --model Qwen/Qwen3-0.6B \
    --author SirSahOl \
    --quants 4,8 \
    --skip-publish \
    --no-cleanup
```

---

## Backends

| Backend | Use | Notes |
|---|---|---|
| `auto` | Default | Detects `mlx_vlm` for multimodal models, `mflux` for diffusion, otherwise `mlx_lm` |
| `mlx_lm` | Causal LLMs | Apple MLX weights via `mlx-lm` |
| `mlx_vlm` | Multimodal models | Vision-language MLX weights |
| `mflux` | Diffusion transformers | Image generation models |
| `litert` | Google AI Edge | Explicit only; requires `ai-edge-torch`; benchmark is not implemented |

`litert` is never selected by `auto`. Convert with:

```bash
pip install ai-edge-torch mediapipe-genai
mlx-foundry convert --model google/gemma-4-e2b --quants 4,8 --backend litert
```

If the compiler is missing or fails, the command exits with an error and writes
no weights. A successful run writes the `.litertlm` artifact plus
`litert_manifest.json` with `"status": "compiled"`.

---

## Commands Reference

### 1. `pipeline`
Runs the complete workflow: conversion, benchmark, card generation, publish, and social posts.

```bash
mlx-foundry pipeline --model <HF_MODEL_ID> [OPTIONS]
```

Options:
- `-m, --model`: HuggingFace model ID (required).
- `-a, --author`: HuggingFace username/org (default: `SirSahOl`).
- `-q, --quants`: Comma-separated quantizations (default: `4,8,16`).
- `-o, --output`: Base output directory (default: `./output`).
- `--skip-benchmark`: Skip performance benchmarking.
- `--skip-publish`: Skip HuggingFace upload.
- `--skip-social`: Skip social post generation.
- `--no-cleanup`: Keep local converted weights after upload.
- `--private`: Mark HuggingFace repository as private.
- `-f, --force`: Overwrite existing output directories.

### 2. `convert`
Convert models to specified quantization levels.

```bash
mlx-foundry convert --model Qwen/Qwen3-0.6B --quants 4,8,16 --output ./output
```

Options:
- `-m, --model`: HuggingFace model ID (required).
- `-q, --quants`: Comma-separated quantization levels.
- `-o, --output`: Base output directory.
- `-b, --backend`: `auto`, `mlx_lm`, `mlx_vlm`, `mflux`, or `litert`.
- `-f, --force`: Overwrite existing outputs.

### 3. `benchmark`
Measure throughput (tokens/sec), first-token latency, and memory footprint.

```bash
mlx-foundry benchmark --model ./output/Qwen3-0.6B-mlx-4bit --runs 5
```

### 4. `card`
Generate a rich `README.md` model card using Jinja2 templates.

```bash
mlx-foundry card \
    --model ./output/Qwen3-0.6B-mlx-4bit \
    --source Qwen/Qwen3-0.6B \
    --repo SirSahOl/Qwen3-0.6B-chat-mlx-4bit
```

### 5. `publish`
Upload a converted model folder to HuggingFace Hub with complete tags and metadata.

```bash
mlx-foundry publish \
    --model ./output/Qwen3-0.6B-mlx-4bit \
    --repo SirSahOl/Qwen3-0.6B-chat-mlx-4bit \
    --source Qwen/Qwen3-0.6B \
    --quant 4
```

### 6. `social`
Generate formatted announcements for Twitter and Reddit.

```bash
mlx-foundry social \
    --model-name Qwen3-0.6B \
    --repo SirSahOl/Qwen3-0.6B-chat-mlx-4bit \
    --source Qwen/Qwen3-0.6B \
    --quant 4
```

---

## Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/SirSahOl/mlx-foundry/issues).

---

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for more information.

### Cleanup and governance

MLX Foundry includes built-in resource cleanup across its standalone workflows (`shutil.rmtree` cleanup of local converted weights after Hub upload unless `--no-cleanup` is passed, `prune_source_cache` / `cleanup_model_cache` for cached Hugging Face snapshots, and fallback `gc.collect()` cache flushing in `try/finally` blocks during conversion and benchmarking). Optional `wardstone` governance tooling (`ThermalResourceGovernor`, `SlotLease`, and accelerator cache flushing) can coordinate workstation-wide thermal and single-slot Metal GPU policies when installed, but is not required for standalone execution or built-in cleanup.
