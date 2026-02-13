#!/usr/bin/env python3
"""
Check the status of a running TorchServe deployment.

Reports server health, registered models, and optionally fetches
Prometheus-format metrics.

Usage:
    python scripts/check_status.py
    python scripts/check_status.py --metrics
    python scripts/check_status.py --management_url http://localhost:8081
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.health import check_health, get_metrics, list_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--management_url",
        type=str,
        default="http://localhost:8081",
        help="TorchServe management API URL (default: http://localhost:8081)",
    )
    parser.add_argument(
        "--metrics_url",
        type=str,
        default="http://localhost:8082",
        help="TorchServe metrics API URL (default: http://localhost:8082)",
    )
    parser.add_argument(
        "--metrics",
        action="store_true",
        help="Also fetch and display Prometheus metrics",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("TorchServe Status Check")
    print("=" * 60)

    # Health check
    healthy = check_health(management_url=args.management_url)
    print(f"\nServer Health: {'OK' if healthy else 'UNREACHABLE'}")

    if not healthy:
        print("\nTorchServe does not appear to be running.")
        print("Start it with: python scripts/launch.py --disable_token_auth")
        sys.exit(1)

    # List models
    models = list_models(management_url=args.management_url)
    if models:
        print(f"\nRegistered Models:")
        print(json.dumps(models, indent=2))
    else:
        print("\nNo models registered or unable to retrieve model list.")

    # Metrics
    if args.metrics:
        print(f"\n{'=' * 60}")
        print("Prometheus Metrics")
        print("=" * 60)
        metrics_text = get_metrics(metrics_url=args.metrics_url)
        if metrics_text:
            print(metrics_text)
        else:
            print("Unable to retrieve metrics.")

    print()


if __name__ == "__main__":
    main()
