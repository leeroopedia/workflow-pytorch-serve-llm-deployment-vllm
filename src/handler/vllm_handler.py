"""
vLLM Handler for TorchServe.

Implements the TorchServe handler interface using vLLM's AsyncLLMEngine,
providing OpenAI-compatible chat completion and text completion endpoints
with streaming support.

This handler is automatically registered when using the LLM launcher.
For custom deployments, it can be referenced directly in a model archive.

Usage:
    # Automatically used via the LLM launcher:
    python -m scripts.launch --model_id meta-llama/Meta-Llama-3.1-8B-Instruct

    # Or referenced in a model-config.yaml:
    handler:
        model_path: "meta-llama/Meta-Llama-3.1-8B-Instruct"
        vllm_engine_config:
            max_num_seqs: 256
"""

import asyncio
import logging
import os
import pathlib
import time
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

from vllm import AsyncEngineArgs, AsyncLLMEngine
from vllm.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    CompletionRequest,
    ErrorResponse,
)
from vllm.entrypoints.openai.serving_chat import OpenAIServingChat
from vllm.entrypoints.openai.serving_completion import OpenAIServingCompletion
from vllm.entrypoints.openai.serving_engine import LoRAModulePath

from ts.handler_utils.utils import send_intermediate_predict_response
from ts.service import PredictionException
from ts.torch_handler.base_handler import BaseHandler

logger = logging.getLogger(__name__)


class VLLMHandler(BaseHandler):
    """Async TorchServe handler backed by a vLLM engine.

    Supports three OpenAI-compatible API routes:
        - ``v1/completions``       - text completion
        - ``v1/chat/completions``  - chat completion
        - ``v1/models``            - list available models

    Streaming is supported for both completion endpoints when the
    ``stream`` field is set to ``True`` in the request body.

    Args:
        None. Configuration is read from the TorchServe ``Context``
        object passed to ``initialize``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.vllm_engine: Optional[AsyncLLMEngine] = None
        self.model_name: Optional[str] = None
        self.model_dir: Optional[str] = None
        self.lora_ids: Dict[str, str] = {}
        self.adapters: Optional[Dict[str, str]] = None
        self.chat_completion_service: Optional[OpenAIServingChat] = None
        self.completion_service: Optional[OpenAIServingCompletion] = None
        self.raw_request: Optional[MagicMock] = None
        self.initialized: bool = False

    def initialize(self, ctx: Any) -> None:
        """Initialize the vLLM engine and OpenAI-compatible serving layers.

        Reads engine configuration from ``ctx.model_yaml_config["handler"]``
        and creates the async engine, completion service, and chat service.

        Args:
            ctx: TorchServe Context containing ``system_properties`` and
                ``model_yaml_config``.
        """
        self.model_dir = ctx.system_properties.get("model_dir")
        vllm_engine_config = self._get_vllm_engine_config(
            ctx.model_yaml_config.get("handler", {})
        )

        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

        self.vllm_engine = AsyncLLMEngine.from_engine_args(vllm_engine_config)

        self.adapters = ctx.model_yaml_config.get("handler", {}).get("adapters", {})
        lora_modules = [LoRAModulePath(n, p) for n, p in self.adapters.items()]

        if vllm_engine_config.served_model_name:
            served_model_names = vllm_engine_config.served_model_name
        else:
            served_model_names = [vllm_engine_config.model]

        chat_template = ctx.model_yaml_config.get("handler", {}).get(
            "chat_template", None
        )

        loop = asyncio.get_event_loop()
        model_config = loop.run_until_complete(self.vllm_engine.get_model_config())

        self.completion_service = OpenAIServingCompletion(
            self.vllm_engine,
            model_config,
            served_model_names,
            lora_modules=lora_modules,
            prompt_adapters=None,
            request_logger=None,
        )

        self.chat_completion_service = OpenAIServingChat(
            self.vllm_engine,
            model_config,
            served_model_names,
            "assistant",
            lora_modules=lora_modules,
            prompt_adapters=None,
            request_logger=None,
            chat_template=chat_template,
        )

        async def is_disconnected() -> bool:
            return False

        self.raw_request = MagicMock()
        self.raw_request.headers = {}
        self.raw_request.is_disconnected = is_disconnected

        self.initialized = True
        logger.info(
            "VLLMHandler initialized with model(s): %s", served_model_names
        )

    async def handle(self, data: List[Dict], context: Any) -> List[Any]:
        """Process a single inference request through the vLLM engine.

        Args:
            data: List of request dictionaries (batch_size must be 1).
            context: TorchServe context with request metadata and metrics.

        Returns:
            List containing the model response dictionary.
        """
        start_time = time.time()
        metrics = context.metrics

        data_preprocess = await self.preprocess(data, context)
        output = await self.inference(data_preprocess, context)
        output = await self.postprocess(output)

        stop_time = time.time()
        metrics.add_time(
            "HandlerTime", round((stop_time - start_time) * 1000, 2), None, "ms"
        )
        return output

    async def preprocess(
        self, requests: List[Dict], context: Any
    ) -> List[Any]:
        """Extract and decode the request body.

        Args:
            requests: Batch of incoming requests (expects exactly one).
            context: TorchServe context (unused in preprocessing).

        Returns:
            Single-element list containing the decoded request data.

        Raises:
            AssertionError: If batch size is not 1.
        """
        assert len(requests) == 1, "Expecting batch_size = 1"
        req_data = requests[0]
        data = req_data.get("data") or req_data.get("body")
        if isinstance(data, (bytes, bytearray)):
            data = data.decode("utf-8")
        return [data]

    async def inference(
        self, input_batch: List[Any], context: Any
    ) -> List[Any]:
        """Route the request to the appropriate vLLM serving endpoint.

        Dispatches based on the ``url_path`` header:
            - ``v1/models``: returns available model list
            - ``v1/completions``: text completion
            - ``v1/chat/completions``: chat completion

        Streaming responses are sent via ``send_intermediate_predict_response``
        and the final chunk is returned normally.

        Args:
            input_batch: Preprocessed request data.
            context: TorchServe context with headers and request IDs.

        Returns:
            List containing the response dictionary.

        Raises:
            PredictionException: If the URL path is unrecognized.
        """
        url_path = context.get_request_header(0, "url_path")

        if url_path == "v1/models":
            models = await self.chat_completion_service.show_available_models()
            return [models.model_dump()]

        directory = {
            "v1/completions": (
                CompletionRequest,
                self.completion_service,
                "create_completion",
            ),
            "v1/chat/completions": (
                ChatCompletionRequest,
                self.chat_completion_service,
                "create_chat_completion",
            ),
        }

        RequestType, service, func = directory.get(url_path, (None, None, None))

        if RequestType is None:
            raise PredictionException(f"Unknown API endpoint: {url_path}", 404)

        request = RequestType.model_validate(input_batch[0])
        result = await getattr(service, func)(
            request,
            self.raw_request,
        )

        if isinstance(result, ErrorResponse):
            return [result.model_dump()]

        if request.stream:
            async for response in result:
                if response != "data: [DONE]\n\n":
                    send_intermediate_predict_response(
                        [response], context.request_ids, "Result", 200, context
                    )
            return [response]
        else:
            return [result.model_dump()]

    async def postprocess(self, inference_outputs: List[Any]) -> List[Any]:
        """Pass through inference outputs unchanged.

        Args:
            inference_outputs: Results from the inference step.

        Returns:
            The same list, unmodified.
        """
        return inference_outputs

    def _get_vllm_engine_config(self, handler_config: dict) -> AsyncEngineArgs:
        """Build vLLM AsyncEngineArgs from the handler configuration.

        Resolves the model path from either ``vllm_engine_config.model``
        or ``handler.model_path``, checking for a local path first.

        Args:
            handler_config: The ``handler`` section of model-config.yaml.

        Returns:
            Configured AsyncEngineArgs instance.
        """
        vllm_engine_params = handler_config.get("vllm_engine_config", {})
        model = vllm_engine_params.get("model", {})
        if len(model) == 0:
            model_path = handler_config.get("model_path", {})
            assert (
                len(model_path) > 0
            ), "Please define model in vllm_engine_config or model_path in handler"
            model = pathlib.Path(self.model_dir).joinpath(model_path)
            if not model.exists():
                logger.debug(
                    "Model path (%s) does not exist locally. "
                    "Trying without model_dir prefix.",
                    model,
                )
                model = model_path
            else:
                model = model.as_posix()
        logger.debug("EngineArgs model: %s", model)
        vllm_engine_config = AsyncEngineArgs(model=model)
        self._set_attr_value(vllm_engine_config, vllm_engine_params)
        return vllm_engine_config

    @staticmethod
    def _set_attr_value(obj: Any, config: dict) -> None:
        """Set attributes on an object from a configuration dictionary.

        Only sets values for keys that already exist as attributes on the
        target object, silently skipping unknown keys.

        Args:
            obj: Target object to configure.
            config: Dictionary of attribute names to values.
        """
        items = vars(obj)
        for k, v in config.items():
            if k in items:
                setattr(obj, k, v)
