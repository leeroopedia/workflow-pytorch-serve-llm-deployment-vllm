"""
Configuration utilities for loading and validating model configs.

Provides helpers for reading model-config.yaml files and validating
the vLLM engine configuration section.

Usage:
    from src.utils.config import load_model_config, validate_vllm_config

    config = load_model_config("config/model-config.yaml")
    validate_vllm_config(config)
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

REQUIRED_VLLM_FIELDS = {"model_path"}

VALID_DEVICE_TYPES = {"gpu", "cpu"}


def load_model_config(config_path: str) -> Dict[str, Any]:
    """Load a model-config.yaml file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with path.open("r") as f:
        config = yaml.safe_load(f)

    logger.info("Loaded model config from %s", config_path)
    return config


def validate_vllm_config(config: Dict[str, Any]) -> None:
    """Validate a model configuration for vLLM deployment.

    Checks that required handler fields and vLLM engine configuration
    parameters are present and have valid types.

    Args:
        config: Model configuration dictionary (from model-config.yaml).

    Raises:
        ValueError: If required fields are missing or have invalid values.
    """
    handler = config.get("handler", {})
    if not handler:
        raise ValueError("Config must include a 'handler' section")

    model_path = handler.get("model_path", "")
    if not model_path:
        vllm_config = handler.get("vllm_engine_config", {})
        if not vllm_config.get("model"):
            raise ValueError(
                "Config must specify either 'handler.model_path' or "
                "'handler.vllm_engine_config.model'"
            )

    device_type = config.get("deviceType", "gpu")
    if device_type not in VALID_DEVICE_TYPES:
        raise ValueError(
            f"Invalid deviceType '{device_type}'. Must be one of: {VALID_DEVICE_TYPES}"
        )

    vllm_config = handler.get("vllm_engine_config", {})
    tp_size = vllm_config.get("tensor_parallel_size")
    if tp_size is not None and (not isinstance(tp_size, int) or tp_size < 1):
        raise ValueError(
            f"tensor_parallel_size must be a positive integer, got: {tp_size}"
        )

    max_num_seqs = vllm_config.get("max_num_seqs")
    if max_num_seqs is not None and (
        not isinstance(max_num_seqs, int) or max_num_seqs < 1
    ):
        raise ValueError(
            f"max_num_seqs must be a positive integer, got: {max_num_seqs}"
        )

    logger.info("Config validation passed")
