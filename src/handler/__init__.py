"""
vLLM request handler for TorchServe.

Provides VLLMHandler which integrates vLLM's AsyncLLMEngine with TorchServe's
handler interface, supporting OpenAI-compatible chat and completion endpoints.
"""

from src.handler.vllm_handler import VLLMHandler

__all__ = ["VLLMHandler"]
