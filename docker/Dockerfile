# Dockerfile for TorchServe + vLLM LLM deployment.
#
# Build:
#   docker build -t ts/vllm -f docker/Dockerfile .
#
# Run:
#   docker run --rm --gpus all -p 8080:8080 -p 8081:8081 -p 8082:8082 \
#       -v model_cache:/data ts/vllm --model_id meta-llama/Meta-Llama-3.1-8B-Instruct \
#       --disable_token_auth
#
# For gated models (e.g. Llama), pass your HuggingFace token:
#   docker run --rm --gpus all -p 8080:8080 \
#       -e HUGGING_FACE_HUB_TOKEN=$HF_TOKEN \
#       -v model_cache:/data ts/vllm --model_id meta-llama/Meta-Llama-3.1-8B-Instruct \
#       --disable_token_auth

FROM pytorch/torchserve-nightly:latest-gpu AS server

USER root

# Install vLLM
RUN pip install --no-cache-dir vllm

# Create cache directory for model downloads
RUN mkdir /data && chown -R model-server /data

USER model-server

# Default: launch the LLM launcher with model cache in /data
ENTRYPOINT ["python", "-m", "ts.llm_launcher", "--vllm_engine.download_dir", "/data"]
