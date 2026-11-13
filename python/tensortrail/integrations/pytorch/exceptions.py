"""Exceptions raised by the optional PyTorch integration."""

from __future__ import annotations

from ...exceptions import TensorTrailError

__all__ = [
    "CaptureLifecycleError",
    "CaptureRegistrationError",
    "InvalidModuleSelectionError",
    "PyTorchIntegrationError",
    "PyTorchUnavailableError",
    "UnsupportedOutputError",
]


class PyTorchIntegrationError(TensorTrailError):
    """Base class for PyTorch integration failures."""


class PyTorchUnavailableError(PyTorchIntegrationError, ImportError):
    """A PyTorch integration feature was requested without PyTorch installed."""


class InvalidModuleSelectionError(PyTorchIntegrationError, ValueError):
    """A module selection is malformed, unresolved, or ambiguous."""


class UnsupportedOutputError(PyTorchIntegrationError, TypeError):
    """A selected module produced an output the integration cannot describe."""


class CaptureLifecycleError(PyTorchIntegrationError, RuntimeError):
    """A hook lifecycle transition is not legal in the current state."""


class CaptureRegistrationError(PyTorchIntegrationError, RuntimeError):
    """Hook registration failed or conflicts with another active lifecycle."""
