# PyTorch Serve LLM Deployment with vLLM

> Deploy large language models with a single command using TorchServe and vLLM for high-throughput inference with continuous batching.

## Overview

### What is this?

This workflow deploys any HuggingFace-hosted large language model (LLM) as a production-ready inference service. It combines TorchServe (model serving framework) with vLLM (high-performance inference engine) to provide an API endpoint that accepts text prompts and returns generated text.

### Why use this?

Setting up LLM serving typically requires writing custom inference handlers, managing model archives, configuring server parameters, and tuning memory for GPU utilization. This workflow automates all of that into a single launch command. vLLM's PagedAttention mechanism handles GPU memory efficiently, and continuous batching processes multiple requests concurrently without manual batch management.

### When to use this?

Use this when you need to serve an LLM for text generation and want:
- Quick deployment without writing custom serving code
- High throughput from continuous batching and PagedAttention
- Multi-GPU support via tensor parallelism
- OpenAI-compatible API endpoints

**Example use cases:**
- Deploying a chatbot backend with Llama 3 or Mistral
- Running a text completion API for internal tools
- Serving a fine-tuned model with LoRA adapters for multiple tasks
- Prototyping LLM-powered features before committing to a hosted solution

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with sufficient VRAM for your model (e.g., ~16 GB for 7-8B parameter models)
- CUDA drivers and a compatible PyTorch CUDA build
- Java 17+ (required by TorchServe frontend)
- HuggingFace account and token (for gated models like Llama)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-pytorch-serve-llm-deployment-vllm.git
cd workflow-pytorch-serve-llm-deployment-vllm
pip install -r requirements.txt
```

For gated models, authenticate with HuggingFace:

```bash
huggingface-cli login
```

### Basic Usage

```bash
# Deploy Meta-Llama-3.1-8B-Instruct (default model):
python scripts/launch.py --disable_token_auth

# Test the endpoint:
curl -X POST -d '{"prompt":"Hello, my name is", "max_tokens": 50}' \
    --header "Content-Type: application/json" \
    "http://localhost:8080/predictions/model"
```

### Docker

```bash
# Build the image:
docker build -t ts/vllm -f docker/Dockerfile .

# Run (pass HF token for gated models):
docker run --rm --gpus all -p 8080:8080 \
    -e HUGGING_FACE_HUB_TOKEN=$HF_TOKEN \
    -v model_cache:/data ts/vllm \
    --model_id meta-llama/Meta-Llama-3.1-8B-Instruct --disable_token_auth
```

---

## Project Structure

```
workflow-pytorch-serve-llm-deployment-vllm/
├── README.md
├── requirements.txt
├── .gitignore
├── docker/
│   └── Dockerfile              # GPU container for deployment
├── config/
│   ├── model-config.yaml       # Default model configuration
│   └── examples/
│       ├── llama3/             # Llama 3.1 8B config
│       ├── mistral/            # Mistral 7B with tensor parallelism
│       └── lora/               # Llama 3.1 8B with LoRA adapters
├── src/
│   ├── handler/
│   │   └── vllm_handler.py     # vLLM-backed TorchServe handler
│   ├── launcher/
│   │   └── llm_launcher.py     # Single-command deployment orchestrator
│   └── utils/
│       ├── config.py           # Config loading and validation
│       └── health.py           # Health checks and metrics retrieval
├── scripts/
│   ├── launch.py               # Main entry point: deploy a model
│   ├── test_inference.py       # Send test requests to the endpoint
│   └── check_status.py         # Check server health and metrics
└── tests/
    ├── test_config.py          # Config validation tests
    └── test_launcher.py        # Launcher configuration tests
```

**Why this structure?** This is an inference/serving workflow, so the code is organized around the serving lifecycle: the **handler** processes individual requests, the **launcher** orchestrates deployment, and **utils** provide operational tooling. Configuration is separated from code so model-specific settings can be swapped without code changes.

---

## Configuration

Model behavior is controlled via `model-config.yaml` files. The launcher generates one automatically from CLI flags, or you can write one manually for more control.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `handler.model_path` | HuggingFace model ID or local path | `meta-llama/Meta-Llama-3.1-8B-Instruct` |
| `handler.vllm_engine_config.max_num_seqs` | Max concurrent sequences in the engine | `256` |
| `handler.vllm_engine_config.max_model_len` | Context length (null = model default) | `null` |
| `handler.vllm_engine_config.tensor_parallel_size` | Number of GPUs for tensor parallelism | `1` (auto-detected) |
| `handler.vllm_engine_config.served_model_name` | Model names exposed via the API | Model ID |
| `handler.vllm_engine_config.enable_lora` | Enable LoRA adapter support | `false` |
| `minWorkers` / `maxWorkers` | TorchServe worker count (keep at 1 for vLLM) | `1` |
| `startupTimeout` | Seconds to wait for model loading | `1200` |

### Multi-GPU (Tensor Parallelism)

To distribute a model across multiple GPUs:

```bash
python scripts/launch.py --model_id mistralai/Mistral-7B-v0.1 \
    --vllm_engine.max_num_seqs 128 --disable_token_auth
```

The launcher automatically detects available GPUs and sets `tensor_parallel_size`. To restrict GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1 python scripts/launch.py --disable_token_auth
```

See `config/examples/mistral/model-config.yaml` for a manual multi-GPU config example.

---

## Detailed Usage

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

vLLM requires a CUDA GPU. Verify your setup:

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}, GPUs: {torch.cuda.device_count()}')"
```

### Step 2: Choose a Model

Any model supported by vLLM works. Tested models include:

| Model | HuggingFace ID | Min VRAM |
|-------|---------------|----------|
| Llama 3.1 8B Instruct | `meta-llama/Meta-Llama-3.1-8B-Instruct` | ~16 GB |
| Llama 2 7B Chat | `meta-llama/Llama-2-7b-chat-hf` | ~14 GB |
| Mistral 7B | `mistralai/Mistral-7B-v0.1` | ~14 GB |
| Mistral 7B Instruct | `mistralai/Mistral-7B-Instruct-v0.1` | ~14 GB |

See the full list of [vLLM supported models](https://docs.vllm.ai/en/latest/models/supported_models.html).

### Step 3: Launch the Server

```bash
python scripts/launch.py \
    --model_id meta-llama/Meta-Llama-3.1-8B-Instruct \
    --model_name llama3 \
    --disable_token_auth
```

The launcher will:
1. Create a `model_store/` directory
2. Generate a model-config.yaml with vLLM engine settings
3. Create a no-archive MAR directory via `torch-model-archiver`
4. Start TorchServe and register the model
5. Block until you press Ctrl+C

### Step 4: Send Requests

**Native TorchServe format:**

```bash
curl -X POST -d '{"prompt":"Hello, my name is", "max_tokens": 50, "temperature": 0.7}' \
    --header "Content-Type: application/json" \
    "http://localhost:8080/predictions/llama3"
```

**OpenAI-compatible chat format:**

```bash
curl -X POST "http://localhost:8080/predictions/llama3" \
    -H "Content-Type: application/json" \
    -H "url_path: v1/chat/completions" \
    -d '{
        "model": "llama3",
        "messages": [{"role": "user", "content": "Explain quantum computing in one sentence"}],
        "max_tokens": 100
    }'
```

**Using the test script:**

```bash
python scripts/test_inference.py --model_name llama3 --prompt "What is machine learning?"
python scripts/test_inference.py --model_name llama3 --mode chat --prompt "Write a haiku"
```

### Step 5: Monitor

```bash
# Check server health and list models:
python scripts/check_status.py

# Include Prometheus metrics:
python scripts/check_status.py --metrics

# Raw metrics endpoint:
curl http://localhost:8082/metrics
```

Key metrics to watch:
- `ts_inference_requests_total` — total requests processed
- `ts_inference_latency_microseconds` — per-request latency
- `GPUMemoryUtilization` — GPU memory usage
- `QueueTime` — time requests spend waiting

### CLI Reference

```
python scripts/launch.py --help
```

| Flag | Description |
|------|-------------|
| `--model_id` | HuggingFace model ID |
| `--model_name` | Endpoint name (`/predictions/{model_name}`) |
| `--model_store` | Directory for model archives |
| `--disable_token_auth` | Disable TorchServe auth tokens |
| `--vllm_engine.max_num_seqs` | Max concurrent sequences |
| `--vllm_engine.max_model_len` | Override model context length |
| `--vllm_engine.download_dir` | Model weight cache directory |
| `--startup_timeout` | Seconds to wait for model init |
| `--engine` | Backend engine (default: `vllm`) |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Validating Configuration

```python
from src.utils.config import load_model_config, validate_vllm_config

config = load_model_config("config/model-config.yaml")
validate_vllm_config(config)  # Raises ValueError on invalid config
```

---

## References

- [TorchServe Repository](https://github.com/pytorch/serve)
- [vLLM Documentation](https://docs.vllm.ai)
- [TorchServe LLM Deployment Guide](https://github.com/pytorch/serve/blob/master/docs/llm_deployment.md)
- [vLLM Supported Models](https://docs.vllm.ai/en/latest/models/supported_models.html)
- [TorchServe vLLM Examples](https://github.com/pytorch/serve/tree/master/examples/large_models/vllm)

---

## License

This project is licensed under the Apache License 2.0 — see the [TorchServe license](https://github.com/pytorch/serve/blob/master/LICENSE) for details.
