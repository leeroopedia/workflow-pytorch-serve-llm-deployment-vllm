"""Tests for the LLM launcher configuration generation."""

import argparse
from unittest.mock import patch

import pytest

from src.launcher.llm_launcher import build_arg_parser, get_model_config


@pytest.fixture
def default_args():
    """Return default parsed CLI arguments."""
    parser = build_arg_parser()
    return parser.parse_args([])


@pytest.fixture
def custom_args():
    """Return custom parsed CLI arguments."""
    parser = build_arg_parser()
    return parser.parse_args([
        "--model_id", "mistralai/Mistral-7B-v0.1",
        "--model_name", "mistral",
        "--vllm_engine.max_num_seqs", "128",
        "--startup_timeout", "600",
        "--disable_token_auth",
    ])


class TestBuildArgParser:
    def test_default_values(self, default_args):
        assert default_args.model_id == "meta-llama/Meta-Llama-3.1-8B-Instruct"
        assert default_args.model_name == "model"
        assert default_args.model_store == "model_store"
        assert default_args.engine == "vllm"
        assert default_args.startup_timeout == 1200
        assert default_args.disable_token_auth is False
        assert getattr(default_args, "vllm_engine.max_num_seqs") == 256
        assert getattr(default_args, "vllm_engine.max_model_len") is None
        assert getattr(default_args, "vllm_engine.download_dir") is None

    def test_custom_values(self, custom_args):
        assert custom_args.model_id == "mistralai/Mistral-7B-v0.1"
        assert custom_args.model_name == "mistral"
        assert getattr(custom_args, "vllm_engine.max_num_seqs") == 128
        assert custom_args.startup_timeout == 600
        assert custom_args.disable_token_auth is True


class TestGetModelConfig:
    @patch("src.launcher.llm_launcher.torch")
    def test_default_config(self, mock_torch, default_args):
        mock_torch.cuda.is_available.return_value = False
        mock_torch.cuda.device_count.return_value = 0

        config = get_model_config(default_args)

        assert config["minWorkers"] == 1
        assert config["maxWorkers"] == 1
        assert config["batchSize"] == 1
        assert config["asyncCommunication"] is True
        assert config["deviceType"] == "gpu"
        assert config["handler"]["model_path"] == "meta-llama/Meta-Llama-3.1-8B-Instruct"
        assert config["handler"]["vllm_engine_config"]["max_num_seqs"] == 256

    @patch("src.launcher.llm_launcher.torch")
    def test_gpu_detection(self, mock_torch, default_args):
        mock_torch.cuda.is_available.return_value = True
        mock_torch.cuda.device_count.return_value = 4

        config = get_model_config(default_args)

        assert config["parallelLevel"] == 4
        assert config["handler"]["vllm_engine_config"]["tensor_parallel_size"] == 4

    def test_unsupported_engine(self, default_args):
        default_args.engine = "unsupported"
        with pytest.raises(RuntimeError, match="Unsupported"):
            get_model_config(default_args)
