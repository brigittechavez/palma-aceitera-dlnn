"""Shared utilities: configuration, seeding, path resolution and logging."""
from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

def _find_project_root(start: Path) -> Path:
    """Walk upwards until the directory that holds the configuration is found.

    The repository is laid out as numbered top-level sections (``1_data``,
    ``2_code``, ...), so the root cannot be reached by a fixed number of
    ``parents`` hops without breaking as soon as a module is moved.
    """
    marker = Path("2_code") / "configs" / "config.yaml"
    for candidate in (start, *start.parents):
        if (candidate / marker).exists():
            return candidate
    return start.parents[3]


PROJECT_ROOT = _find_project_root(Path(__file__).resolve())

#: Top-level sections that hold generated output. They are redirected together
#: when :data:`ARTIFACTS_ENV` is set, so trained weights and their metrics stay
#: side by side on persistent storage.
GENERATED_ROOTS = ("5_models", "6_results")

#: Environment variable that relocates the generated output (checkpoints, ONNX
#: models, logs). On Colab it points to a Google Drive folder so that trained
#: weights survive the end of the runtime and are reused by the next session.
ARTIFACTS_ENV = "OILPALM_ARTIFACTS"


def load_config(path: str | Path = "2_code/configs/config.yaml") -> dict[str, Any]:
    """Load the YAML configuration, resolving relative paths against the repository root."""
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with open(cfg_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed ``random``, ``numpy`` and ``torch`` (CPU and all CUDA devices).

    Args:
        seed: global seed.
        deterministic: if True, force deterministic cuDNN kernels (slower); otherwise
            enable the cuDNN autotuner, which is the usual choice for training.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def artifacts_root() -> Path:
    """Return the directory under which generated output is written."""
    override = os.environ.get(ARTIFACTS_ENV)
    return Path(override) if override else PROJECT_ROOT


def resolve(path: str | Path) -> Path:
    """Turn a repository-relative path into an absolute one.

    Paths under :data:`GENERATED_ROOTS` are redirected to :func:`artifacts_root`,
    so every module transparently reads and writes the persistent location when
    ``OILPALM_ARTIFACTS`` is set.
    """
    p = Path(path)
    if p.is_absolute():
        return p
    parts = p.parts
    if parts and parts[0] in GENERATED_ROOTS:
        return artifacts_root().joinpath(*parts)
    return PROJECT_ROOT / p


def under(root: str | Path, relative: str | Path) -> Path:
    """Join a path read from a manifest to its root, whatever separator it was written with.

    The manifests record paths relative to the image root. A path written on Windows
    carries backslashes, which are ordinary filename characters on Linux, so the file is
    then looked for under a name that cannot exist. The manifests are now written with
    forward slashes, and this keeps an older copy of one working on either platform.
    """
    parts = str(relative).replace("\\", "/").split("/")
    return Path(root).joinpath(*parts)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and its parents) and return its absolute path."""
    p = resolve(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: str | Path) -> Path:
    """Write ``obj`` as indented UTF-8 JSON."""
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)
    return p


def read_json(path: str | Path) -> Any:
    """Read a JSON file; return ``None`` when it does not exist."""
    p = resolve(path)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def get_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    """Logger with a uniform format on stdout and, optionally, a log file.

    Args:
        name: logger name (normally ``__name__``).
        log_file: optional path; the same records are appended to it, which keeps
            a persistent record of every run under ``6_results/logs``.
    """
    logger = logging.getLogger(name)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        # Without this, every record is printed twice as soon as a third-party library
        # (e.g. onnxruntime.quantization) calls logging.basicConfig on the root logger.
        logger.propagate = False
    if log_file is not None:
        target = resolve(log_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        already = any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == target
                      for h in logger.handlers)
        if not already:
            file_handler = logging.FileHandler(target, encoding="utf-8")
            file_handler.setFormatter(fmt)
            logger.addHandler(file_handler)
    return logger


def device_info() -> dict[str, Any]:
    """Describe the hardware and library versions, so every benchmark is reproducible."""
    import platform

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    return info
