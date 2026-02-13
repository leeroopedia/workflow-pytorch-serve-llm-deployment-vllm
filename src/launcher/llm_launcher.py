"""
Single-command LLM deployment launcher for TorchServe with vLLM.

Orchestrates the full deployment lifecycle:
  1. Generates a model-config.yaml from CLI arguments
  2. Creates a no-archive MAR (Model ARchive) directory
  3. Starts TorchServe with the model registered
  4. Blocks until interrupted (Ctrl+C)

Usage:
    python -m scripts.launch --model_id meta-llama/Meta-Llama-3.1-8B-Instruct
    python -m scripts.launch --model_id mistralai/Mistral-7B-v0.1 \\
        --vllm_engine.max_num_seqs 128 --disable_token_auth
"""

import argparse
import contextlib
import logging
import shutil
from pathlib import Path
from signal import pause
from typing import Any, Dict, Generator, Optional

import torch
import yaml
from model_archiver import ModelArchiverConfig
from model_archiver.model_packaging import generate_model_archive

from ts.launcher import start, stop

logger = logging.getLogger(__name__)


def get_model_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Build a TorchServe model configuration dictionary from CLI args.

    Generates the YAML-serializable config used by both the TorchServe
    frontend (worker scaling, timeouts) and the vLLM handler backend
    (engine parameters, model path).

    Args:
        args: Parsed CLI arguments containing model_id, engine settings,
            and vLLM engine configuration parameters.

    Returns:
        Dictionary suitable for serialization to model-config.yaml.

    Raises:
        RuntimeError: If ``args.engine`` is not ``"vllm"``.
    """
    model_config: Dict[str, Any] = {
        "minWorkers": 1,
        "maxWorkers": 1,
        "batchSize": 1,
        "maxBatchDelay": 100,
        "responseTimeout": 1200,
        "startupTimeout": args.startup_timeout,
        "deviceType": "gpu",
        "asyncCommunication": True,
    }

    if args.engine != "vllm":
        raise RuntimeError(
            f"Unsupported LLM engine: {args.engine}. Only 'vllm' is supported."
        )

    download_dir = getattr(args, "vllm_engine.download_dir")
    download_dir = (
        Path(download_dir).resolve().as_posix() if download_dir else download_dir
    )

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 1

    model_config.update(
        {
            "parallelLevel": gpu_count,
            "handler": {
                "model_path": args.model_id,
                "vllm_engine_config": {
                    "max_num_seqs": getattr(args, "vllm_engine.max_num_seqs"),
                    "max_model_len": getattr(args, "vllm_engine.max_model_len"),
                    "download_dir": download_dir,
                    "tensor_parallel_size": gpu_count,
                },
            },
        }
    )

    return model_config


@contextlib.contextmanager
def create_mar_file(
    args: argparse.Namespace,
) -> Generator[str, None, None]:
    """Create a no-archive MAR directory for the vLLM model.

    Generates a model-config.yaml, creates the MAR directory via
    torch-model-archiver, and cleans up on exit.

    Args:
        args: Parsed CLI arguments with model_store, model_name, and engine.

    Yields:
        Path to the created MAR directory.
    """
    mar_file_path = Path(args.model_store) / args.model_name

    model_config_yaml = Path(args.model_store) / "model-config.yaml"
    with model_config_yaml.open("w") as f:
        yaml.dump(get_model_config(args), f)

    config = ModelArchiverConfig(
        model_name=args.model_name,
        version="1.0",
        handler="vllm_handler",
        serialized_file=None,
        export_path=args.model_store,
        requirements_file=None,
        runtime="python",
        force=True,
        config_file=model_config_yaml.as_posix(),
        archive_format="no-archive",
    )

    if not mar_file_path.exists():
        generate_model_archive(config)

    model_config_yaml.unlink()

    assert mar_file_path.exists(), (
        f"MAR directory was not created at {mar_file_path}"
    )

    yield mar_file_path.as_posix()

    shutil.rmtree(mar_file_path, ignore_errors=True)


def main(args: argparse.Namespace) -> None:
    """Deploy an LLM with TorchServe and vLLM.

    Creates the model store directory, generates the model archive,
    starts TorchServe, and blocks until the process is interrupted.

    Args:
        args: Parsed CLI arguments.
    """
    model_store_path = Path(args.model_store)
    model_store_path.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Deploying model '%s' with vLLM engine...", args.model_id
    )

    with create_mar_file(args):
        try:
            start(
                model_store=args.model_store,
                no_config_snapshots=True,
                models=args.model_name,
                disable_token=args.disable_token_auth,
            )

            logger.info(
                "TorchServe started. Inference endpoint: "
                "http://localhost:8080/predictions/%s",
                args.model_name,
            )
            pause()

        except KeyboardInterrupt:
            logger.info("Received interrupt, shutting down...")
        finally:
            stop(wait=False)
            logger.info("TorchServe stopped.")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the LLM launcher CLI.

    Returns:
        Configured ArgumentParser instance.
    """
    parser = argparse.ArgumentParser(
        description="Deploy an LLM with TorchServe and vLLM in a single command.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Deploy Llama 3.1 8B (default):
  python -m scripts.launch --disable_token_auth

  # Deploy Mistral 7B with custom max sequences:
  python -m scripts.launch --model_id mistralai/Mistral-7B-v0.1 \\
      --vllm_engine.max_num_seqs 128 --disable_token_auth

  # Deploy with a custom model name endpoint:
  python -m scripts.launch --model_id meta-llama/Meta-Llama-3.1-8B-Instruct \\
      --model_name llama3 --disable_token_auth
        """,
    )

    parser.add_argument(
        "--model_name",
        type=str,
        default="model",
        help="Name for the model endpoint (default: 'model')",
    )
    parser.add_argument(
        "--model_store",
        type=str,
        default="model_store",
        help="Directory to store model archives (default: 'model_store')",
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default="meta-llama/Meta-Llama-3.1-8B-Instruct",
        help="HuggingFace model identifier (default: 'meta-llama/Meta-Llama-3.1-8B-Instruct')",
    )
    parser.add_argument(
        "--disable_token_auth",
        action="store_true",
        help="Disable TorchServe token authentication",
    )
    parser.add_argument(
        "--vllm_engine.max_num_seqs",
        type=int,
        default=256,
        help="Maximum concurrent sequences in the vLLM engine (default: 256)",
    )
    parser.add_argument(
        "--vllm_engine.max_model_len",
        type=int,
        default=None,
        help="Maximum model context length (default: model's native length)",
    )
    parser.add_argument(
        "--vllm_engine.download_dir",
        type=str,
        default=None,
        help="Directory to cache downloaded model weights",
    )
    parser.add_argument(
        "--startup_timeout",
        type=int,
        default=1200,
        help="Model startup timeout in seconds (default: 1200)",
    )
    parser.add_argument(
        "--engine",
        type=str,
        default="vllm",
        help="LLM engine backend (default: 'vllm')",
    )

    return parser
