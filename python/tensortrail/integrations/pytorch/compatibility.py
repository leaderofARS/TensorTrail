"""Lazy PyTorch availability checks.

This module must be importable without PyTorch. Only :func:`require_torch`
imports the framework, and it does so on demand.
"""

from __future__ import annotations

import importlib.util
import re
from typing import Any

from .exceptions import PyTorchIntegrationError, PyTorchUnavailableError

__all__ = ["MIN_TORCH_VERSION", "is_available", "require_torch", "torch_version"]

MIN_TORCH_VERSION: tuple[int, int] = (2, 0)
_VERSION_PATTERN = re.compile(r"^(\d+)\.(\d+)")


def _validate_torch_version(raw_version: object) -> str:
    if not isinstance(raw_version, str) or not raw_version.strip():
        raise PyTorchIntegrationError(
            "installed PyTorch does not expose a valid __version__ string; "
            f"received {raw_version!r}"
        )
    version = raw_version.strip()
    match = _VERSION_PATTERN.match(version)
    if match is None:
        raise PyTorchIntegrationError(
            f"could not parse installed PyTorch version {version!r}; "
            f"TensorTrail requires PyTorch >= {MIN_TORCH_VERSION[0]}.{MIN_TORCH_VERSION[1]}"
        )
    parsed = (int(match.group(1)), int(match.group(2)))
    if parsed < MIN_TORCH_VERSION:
        raise PyTorchIntegrationError(
            f"installed PyTorch version {version!r} is unsupported; "
            f"TensorTrail requires PyTorch >= {MIN_TORCH_VERSION[0]}.{MIN_TORCH_VERSION[1]}. "
            'Upgrade with `python -m pip install "torch>=2.0"`.'
        )
    return version


def is_available() -> bool:
    """Return whether PyTorch can be imported, without importing it."""
    return importlib.util.find_spec("torch") is not None


def require_torch() -> Any:
    """Import and return PyTorch, or raise an actionable error.

    Raises
    ------
    PyTorchUnavailableError
        If PyTorch is not installed.
    PyTorchIntegrationError
        If the installed PyTorch version is below :data:`MIN_TORCH_VERSION` or
        cannot be parsed.
    """
    try:
        import torch
    except ImportError as error:  # pragma: no cover - depends on environment
        raise PyTorchUnavailableError(
            "the TensorTrail PyTorch integration requires PyTorch; install it with "
            '`python -m pip install "tensortrail[torch]"` or install `torch` directly'
        ) from error
    _validate_torch_version(getattr(torch, "__version__", None))
    return torch


def torch_version() -> str | None:
    """Return the installed PyTorch version, or ``None`` when it is absent."""
    if not is_available():
        return None
    torch = require_torch()
    return str(torch.__version__)
