"""Lazy PyTorch availability checks.

This module must be importable without PyTorch. Only :func:`require_torch`
imports the framework, and it does so on demand.
"""

from __future__ import annotations

import importlib.util
from typing import Any

from .exceptions import PyTorchUnavailableError

__all__ = ["is_available", "require_torch", "torch_version"]


def is_available() -> bool:
    """Return whether PyTorch can be imported, without importing it."""
    return importlib.util.find_spec("torch") is not None


def require_torch() -> Any:
    """Import and return PyTorch, or raise an actionable error.

    Raises
    ------
    PyTorchUnavailableError
        If PyTorch is not installed.
    """
    try:
        import torch
    except ImportError as error:  # pragma: no cover - depends on environment
        raise PyTorchUnavailableError(
            "the TensorTrail PyTorch integration requires PyTorch; install it with "
            '`python -m pip install "tensortrail[torch]"` or install `torch` directly'
        ) from error
    return torch


def torch_version() -> str | None:
    """Return the installed PyTorch version, or ``None`` when it is absent."""
    if not is_available():
        return None
    torch = require_torch()
    return str(torch.__version__)
