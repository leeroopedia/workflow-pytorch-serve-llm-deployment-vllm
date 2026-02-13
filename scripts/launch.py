#!/usr/bin/env python3
"""
Launch an LLM with TorchServe and vLLM in a single command.

This is the main entry point for deploying a model. It handles model archive
creation, TorchServe startup, and model registration automatically.

Usage:
    # Deploy with defaults (Meta-Llama-3.1-8B-Instruct):
    python scripts/launch.py --disable_token_auth

    # Deploy a specific model:
    python scripts/launch.py --model_id mistralai/Mistral-7B-v0.1 --disable_token_auth

    # Custom endpoint name and max sequences:
    python scripts/launch.py --model_id meta-llama/Meta-Llama-3.1-8B-Instruct \\
        --model_name llama3 --vllm_engine.max_num_seqs 128 --disable_token_auth

    # Show all options:
    python scripts/launch.py --help
"""

import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.launcher.llm_launcher import build_arg_parser, main

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


if __name__ == "__main__":
    parser = build_arg_parser()
    args = parser.parse_args()

    logger.info("Starting LLM deployment with model: %s", args.model_id)
    main(args)
