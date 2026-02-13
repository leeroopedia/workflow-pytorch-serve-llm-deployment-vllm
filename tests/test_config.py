"""Tests for configuration loading and validation utilities."""

import os
import tempfile

import pytest
import yaml

from src.utils.config import load_model_config, validate_vllm_config


@pytest.fixture
def valid_config():
    """Return a minimal valid vLLM model configuration."""
    return {
        "minWorkers": 1,
        "maxWorkers": 1,
        "deviceType": "gpu",
        "handler": {
            "model_path": "meta-llama/Meta-Llama-3.1-8B-Instruct",
            "vllm_engine_config": {
                "max_num_seqs": 256,
                "tensor_parallel_size": 1,
            },
        },
    }


@pytest.fixture
def config_file(valid_config):
    """Write a valid config to a temp file and return its path."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False
    ) as f:
        yaml.dump(valid_config, f)
        path = f.name
    yield path
    os.unlink(path)


class TestLoadModelConfig:
    def test_load_valid_config(self, config_file, valid_config):
        config = load_model_config(config_file)
        assert config["minWorkers"] == valid_config["minWorkers"]
        assert config["handler"]["model_path"] == valid_config["handler"]["model_path"]

    def test_load_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_model_config("/nonexistent/path/config.yaml")


class TestValidateVllmConfig:
    def test_valid_config(self, valid_config):
        validate_vllm_config(valid_config)

    def test_missing_handler(self):
        with pytest.raises(ValueError, match="handler"):
            validate_vllm_config({})

    def test_missing_model_path(self):
        config = {
            "handler": {
                "vllm_engine_config": {},
            },
        }
        with pytest.raises(ValueError, match="model_path"):
            validate_vllm_config(config)

    def test_model_in_engine_config(self):
        config = {
            "handler": {
                "vllm_engine_config": {
                    "model": "meta-llama/Meta-Llama-3.1-8B-Instruct",
                },
            },
        }
        validate_vllm_config(config)

    def test_invalid_device_type(self, valid_config):
        valid_config["deviceType"] = "tpu"
        with pytest.raises(ValueError, match="deviceType"):
            validate_vllm_config(valid_config)

    def test_invalid_tensor_parallel_size(self, valid_config):
        valid_config["handler"]["vllm_engine_config"]["tensor_parallel_size"] = -1
        with pytest.raises(ValueError, match="tensor_parallel_size"):
            validate_vllm_config(valid_config)

    def test_invalid_max_num_seqs(self, valid_config):
        valid_config["handler"]["vllm_engine_config"]["max_num_seqs"] = 0
        with pytest.raises(ValueError, match="max_num_seqs"):
            validate_vllm_config(valid_config)
