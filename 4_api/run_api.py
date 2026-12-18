"""Launcher for the inference service.

The importable package lives in ``2_code/``, whose name cannot be a Python
identifier, so this launcher puts it on ``sys.path`` and then starts uvicorn.
It lets the service be started from the repository root without changing
directory:

    python 4_api/run_api.py
    python 4_api/run_api.py --enable-blocking   # adds the control endpoint

Equivalent to running ``python -m uvicorn src.api.main:app`` from ``2_code/``.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1] / "2_code"
sys.path.insert(0, str(CODE_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the oil palm inference API")
    parser.add_argument("--host", default=None, help="overrides api.host from the configuration")
    parser.add_argument("--port", type=int, default=None, help="overrides api.port")
    parser.add_argument("--enable-blocking", action="store_true",
                        help="expose /predict_blocking, the deliberately blocking control endpoint")
    args = parser.parse_args()

    if args.enable_blocking:
        os.environ["OILPALM_ENABLE_BLOCKING"] = "1"

    import uvicorn

    from src.utils.common import load_config

    cfg = load_config()["api"]
    uvicorn.run(
        "src.api.main:app",
        host=args.host or cfg["host"],
        port=args.port or int(cfg["port"]),
        workers=1,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
