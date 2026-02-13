"""
Health check and metrics utilities for monitoring a running TorchServe instance.

Provides convenience functions to verify server readiness and retrieve
Prometheus-format metrics from the TorchServe metrics endpoint.

Usage:
    from src.utils.health import check_health, get_metrics

    if check_health():
        metrics = get_metrics()
"""

import logging
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger(__name__)

DEFAULT_INFERENCE_URL = "http://localhost:8080"
DEFAULT_MANAGEMENT_URL = "http://localhost:8081"
DEFAULT_METRICS_URL = "http://localhost:8082"


def check_health(
    management_url: str = DEFAULT_MANAGEMENT_URL,
    timeout: int = 5,
) -> bool:
    """Check if TorchServe is running and healthy.

    Args:
        management_url: TorchServe management API base URL.
        timeout: Request timeout in seconds.

    Returns:
        True if the server responds with a healthy status.
    """
    try:
        response = requests.get(f"{management_url}/ping", timeout=timeout)
        healthy = response.status_code == 200
        if healthy:
            logger.info("TorchServe is healthy")
        else:
            logger.warning(
                "TorchServe health check returned status %d", response.status_code
            )
        return healthy
    except requests.ConnectionError:
        logger.warning("Cannot connect to TorchServe at %s", management_url)
        return False
    except requests.Timeout:
        logger.warning("Health check timed out after %ds", timeout)
        return False


def get_metrics(
    metrics_url: str = DEFAULT_METRICS_URL,
    timeout: int = 5,
) -> Optional[str]:
    """Retrieve Prometheus-format metrics from TorchServe.

    Args:
        metrics_url: TorchServe metrics API base URL (default port 8082).
        timeout: Request timeout in seconds.

    Returns:
        Raw Prometheus metrics text, or None if unavailable.
    """
    try:
        response = requests.get(f"{metrics_url}/metrics", timeout=timeout)
        if response.status_code == 200:
            return response.text
        logger.warning("Metrics endpoint returned status %d", response.status_code)
        return None
    except requests.ConnectionError:
        logger.warning("Cannot connect to metrics endpoint at %s", metrics_url)
        return None
    except requests.Timeout:
        logger.warning("Metrics request timed out after %ds", timeout)
        return None


def list_models(
    management_url: str = DEFAULT_MANAGEMENT_URL,
    timeout: int = 5,
) -> Optional[Dict[str, Any]]:
    """List all registered models on the TorchServe instance.

    Args:
        management_url: TorchServe management API base URL.
        timeout: Request timeout in seconds.

    Returns:
        Dictionary of registered models, or None on failure.
    """
    try:
        response = requests.get(f"{management_url}/models", timeout=timeout)
        if response.status_code == 200:
            return response.json()
        logger.warning("Model list request returned status %d", response.status_code)
        return None
    except (requests.ConnectionError, requests.Timeout) as e:
        logger.warning("Failed to list models: %s", e)
        return None
