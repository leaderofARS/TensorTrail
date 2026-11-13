"""PyTorch execution-capture foundation (0.3.0).

This package establishes configuration, module resolution, metadata, and hook
lifecycle contracts. It does **not** capture tensors or register checkpoints
automatically; that public API is scheduled for 0.3.1.

Importing this package does not import PyTorch. Framework-dependent operations
import it lazily and raise :class:`PyTorchUnavailableError` when it is absent.
"""

from __future__ import annotations

from .compatibility import is_available, require_torch, torch_version
from .config import CaptureConfig
from .exceptions import (
    CaptureLifecycleError,
    CaptureRegistrationError,
    InvalidModuleSelectionError,
    PyTorchIntegrationError,
    PyTorchUnavailableError,
    UnsupportedOutputError,
)
from .lifecycle import CaptureState, HookLifecycle
from .metadata import (
    ModuleOutputMetadata,
    TorchTensorMetadata,
    describe_module_output,
    describe_tensor,
)
from .registry import (
    ModuleRegistry,
    ModuleSelection,
    ResolvedModule,
    resolve_modules,
)

__all__ = [
    "CaptureConfig",
    "CaptureLifecycleError",
    "CaptureRegistrationError",
    "CaptureState",
    "HookLifecycle",
    "InvalidModuleSelectionError",
    "ModuleOutputMetadata",
    "ModuleRegistry",
    "ModuleSelection",
    "PyTorchIntegrationError",
    "PyTorchUnavailableError",
    "ResolvedModule",
    "TorchTensorMetadata",
    "UnsupportedOutputError",
    "describe_module_output",
    "describe_tensor",
    "is_available",
    "require_torch",
    "resolve_modules",
    "torch_version",
]
