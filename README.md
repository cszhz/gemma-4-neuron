# Gemma-4 on AWS Neuron

Run Google's Gemma-4 model family on AWS Trainium using [NeuronX Distributed Inference (NxDI)](https://github.com/aws-neuron/neuronx-distributed-inference).

## Supported Variants

| Variant | HuggingFace ID | Params | Architecture |
|---------|---------------|--------|-------------|
| E2B | `google/gemma-4-2b-it` | ~2B | Dense, PLE |
| E4B | `google/gemma-4-4b-it` | ~4B | Dense, PLE |
| 31B | `google/gemma-4-31B-it` | ~31B | Dense |
| 26B-A4B | `google/gemma-4-26B-A4B-it` | ~4B active / ~26B total | MoE (128 experts, top-8) |

## Directory Structure

```
gemma-4/                  # Core modeling code
  modeling_gemma4.py        # Main model (all 4 variants)
  gemma4_audio_encoder.py   # Conformer audio encoder
  gemma4_vision_encoder.py  # ViT vision encoder
  compile_*.py/sh           # Per-variant compile scripts
  verify_*.py               # Multimodal verification scripts
  example.py                # Quick-start example

samples/                  # Ready-to-run sample scripts
  compile_model.py          # Compile any variant
  text_generation.py        # Text generation
  audio_understanding.py    # Audio understanding
  image_understanding.py    # Image understanding
  video_understanding.py    # Video understanding
  benchmark.py              # Performance benchmark

web/                      # Demo website
  index.html                # Interactive demo page
```

## Quick Start

### 1. Prerequisites

- AWS Trainium instance (trn2.3xlarge or larger)
- NxDI environment activated:
  ```bash
  source /opt/aws_neuronx_venv_pytorch_2_9_nxd_inference/bin/activate
  ```
- Model weights downloaded to `~/models/`

### 2. Compile

```bash
# Compile E2B (fastest, ~2B params)
python samples/compile_model.py --variant e2b --tp_degree 2 --seq_len 512

# Compile 26B-A4B MoE
python samples/compile_model.py --variant 26b --tp_degree 4 --seq_len 2048
```

### 3. Run

```bash
# Text generation
python samples/text_generation.py --variant e2b --prompt "Explain quantum computing."

# Audio understanding
python samples/audio_understanding.py --variant e2b --audio /path/to/audio.wav

# Image understanding
python samples/image_understanding.py --variant e2b --image /path/to/image.jpg

# Video understanding
python samples/video_understanding.py --variant e2b --video /path/to/video.mp4
```

## Performance

Tested on trn2.3xlarge (4 Neuron cores, LNC=2), bfloat16:

| Variant | TP | Batch | Seq Len | Throughput |
|---------|-----|-------|---------|-----------|
| E2B | 2 | 1 | 512 | ~80-120 tok/s |
| E4B | 2 | 1 | 512 | ~70-80 tok/s |
| 31B | 4 | 1 | 2048 | ~13-23 tok/s |
| 26B-A4B | 4 | 1 | 2048 | ~43-60 tok/s |

## Notes

- `attn_kernel_enabled=False` is required (head_dim > 128).
- Audio encoder: fixed mel length 2048 (~30s max). Vision encoder: runs on CPU.
- Weights loaded from safetensors directly (requires transformers >= 5.5 for HF AutoModel).
