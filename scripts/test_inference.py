#!/usr/bin/env python3
"""
Test inference against a running TorchServe vLLM deployment.

Sends sample requests to the TorchServe inference endpoint and prints
the responses. Supports both the native TorchServe prediction format
and OpenAI-compatible chat/completion formats.

Usage:
    # Test with default settings (localhost:8080, model name 'model'):
    python scripts/test_inference.py

    # Test a custom endpoint:
    python scripts/test_inference.py --url http://localhost:8080 --model_name llama3

    # Test with OpenAI-compatible chat format:
    python scripts/test_inference.py --mode chat --prompt "Explain quantum computing"

    # Test with custom generation parameters:
    python scripts/test_inference.py --prompt "Hello" --max_tokens 100 --temperature 0.7
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def test_native_prediction(
    url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
) -> None:
    """Send a prediction request using the native TorchServe format.

    Args:
        url: TorchServe inference base URL.
        model_name: Registered model name.
        prompt: Text prompt for generation.
        max_tokens: Maximum tokens to generate.
        temperature: Sampling temperature.
    """
    endpoint = f"{url}/predictions/{model_name}"
    payload = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    logger.info("Sending native prediction request to %s", endpoint)
    logger.info("Payload: %s", json.dumps(payload, indent=2))

    try:
        response = requests.post(
            endpoint,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=120,
        )
        logger.info("Status: %d", response.status_code)
        print(json.dumps(response.json(), indent=2))
    except requests.ConnectionError:
        logger.error("Cannot connect to %s. Is TorchServe running?", endpoint)
    except requests.Timeout:
        logger.error("Request timed out.")


def test_chat_completion(
    url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
) -> None:
    """Send a chat completion request using the OpenAI-compatible format.

    Args:
        url: TorchServe inference base URL.
        model_name: Registered model name (used in the endpoint path).
        prompt: User message for the chat.
        max_tokens: Maximum tokens to generate.
        temperature: Sampling temperature.
    """
    endpoint = f"{url}/predictions/{model_name}"
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    logger.info("Sending chat completion request to %s", endpoint)
    logger.info("Payload: %s", json.dumps(payload, indent=2))

    try:
        response = requests.post(
            endpoint,
            json=payload,
            headers={
                "Content-Type": "application/json",
                "url_path": "v1/chat/completions",
            },
            timeout=120,
        )
        logger.info("Status: %d", response.status_code)
        print(json.dumps(response.json(), indent=2))
    except requests.ConnectionError:
        logger.error("Cannot connect to %s. Is TorchServe running?", endpoint)
    except requests.Timeout:
        logger.error("Request timed out.")


def test_completion(
    url: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
) -> None:
    """Send a text completion request using the OpenAI-compatible format.

    Args:
        url: TorchServe inference base URL.
        model_name: Registered model name (used in the endpoint path).
        prompt: Text prompt for completion.
        max_tokens: Maximum tokens to generate.
        temperature: Sampling temperature.
    """
    endpoint = f"{url}/predictions/{model_name}"
    payload = {
        "model": model_name,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    logger.info("Sending text completion request to %s", endpoint)
    logger.info("Payload: %s", json.dumps(payload, indent=2))

    try:
        response = requests.post(
            endpoint,
            json=payload,
            headers={
                "Content-Type": "application/json",
                "url_path": "v1/completions",
            },
            timeout=120,
        )
        logger.info("Status: %d", response.status_code)
        print(json.dumps(response.json(), indent=2))
    except requests.ConnectionError:
        logger.error("Cannot connect to %s. Is TorchServe running?", endpoint)
    except requests.Timeout:
        logger.error("Request timed out.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:8080",
        help="TorchServe inference URL (default: http://localhost:8080)",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="model",
        help="Registered model name (default: 'model')",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Hello, my name is",
        help="Text prompt for generation",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=50,
        help="Maximum tokens to generate (default: 50)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["native", "chat", "completion"],
        default="native",
        help="Request format: native, chat (OpenAI), or completion (OpenAI)",
    )

    args = parser.parse_args()

    dispatch = {
        "native": test_native_prediction,
        "chat": test_chat_completion,
        "completion": test_completion,
    }

    dispatch[args.mode](
        url=args.url,
        model_name=args.model_name,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )


if __name__ == "__main__":
    main()
