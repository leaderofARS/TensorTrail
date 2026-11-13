"""Metadata-only description of PyTorch module outputs.

No function in this module clones, detaches, converts, or moves a tensor. It
reads public tensor attributes and returns immutable, JSON-compatible records.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .compatibility import require_torch
from .exceptions import PyTorchIntegrationError, UnsupportedOutputError
from .registry import ResolvedModule

__all__ = [
    "ModuleOutputMetadata",
    "TorchTensorMetadata",
    "describe_module_output",
    "describe_tensor",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class TorchTensorMetadata:
    """Shape, dtype, device, and autograd state read from one tensor."""

    shape: tuple[int, ...]
    dtype: str
    device: str
    device_type: str
    requires_grad: bool
    is_contiguous: bool

    def __post_init__(self) -> None:
        shape = self.shape
        if not isinstance(shape, tuple):
            raise PyTorchIntegrationError("shape must be a tuple of dimensions")
        for dimension in shape:
            if isinstance(dimension, bool) or not isinstance(dimension, int):
                raise PyTorchIntegrationError("shape dimensions must be integers")
            if dimension < 0:
                raise PyTorchIntegrationError("shape dimensions must be >= 0")

        for field_name in ("dtype", "device", "device_type"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise PyTorchIntegrationError(f"{field_name} must be a non-empty string")
        for field_name in ("requires_grad", "is_contiguous"):
            if not isinstance(getattr(self, field_name), bool):
                raise PyTorchIntegrationError(f"{field_name} must be a bool")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible metadata document."""
        return {
            "shape": list(self.shape),
            "dtype": self.dtype,
            "device": self.device,
            "device_type": self.device_type,
            "requires_grad": self.requires_grad,
            "is_contiguous": self.is_contiguous,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class ModuleOutputMetadata:
    """Module identity plus metadata for one observed output tensor."""

    module_name: str
    module_identity: str
    invocation_index: int
    tensor: TorchTensorMetadata

    def __post_init__(self) -> None:
        for field_name in ("module_name", "module_identity"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise PyTorchIntegrationError(f"{field_name} must be a non-empty string")
            if value != value.strip():
                raise PyTorchIntegrationError(f"{field_name} must not have surrounding whitespace")
        if isinstance(self.invocation_index, bool) or not isinstance(self.invocation_index, int):
            raise PyTorchIntegrationError("invocation_index must be an integer")
        if self.invocation_index < 0:
            raise PyTorchIntegrationError("invocation_index must be >= 0")
        if not isinstance(self.tensor, TorchTensorMetadata):
            raise PyTorchIntegrationError(
                f"tensor must be TorchTensorMetadata, received {type(self.tensor).__name__}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a flat, JSON-compatible metadata document."""
        document: dict[str, Any] = {
            "module_name": self.module_name,
            "module_identity": self.module_identity,
            "invocation_index": self.invocation_index,
        }
        document.update(self.tensor.to_dict())
        return document


def describe_tensor(tensor: object) -> TorchTensorMetadata:
    """Describe a PyTorch tensor without copying or moving it.

    Raises
    ------
    PyTorchUnavailableError
        If PyTorch is not installed.
    UnsupportedOutputError
        If ``tensor`` is not a ``torch.Tensor``.
    """
    torch = require_torch()
    if not isinstance(tensor, torch.Tensor):
        raise UnsupportedOutputError(
            "expected a torch.Tensor, received "
            f"{type(tensor).__module__}.{type(tensor).__qualname__}; structured and "
            "non-tensor module outputs are not supported in 0.3.0"
        )

    return TorchTensorMetadata(
        shape=tuple(int(dimension) for dimension in tensor.shape),
        dtype=str(tensor.dtype),
        device=str(tensor.device),
        device_type=str(tensor.device.type),
        requires_grad=bool(tensor.requires_grad),
        is_contiguous=bool(tensor.is_contiguous()),
    )


def describe_module_output(
    module: ResolvedModule,
    output: object,
    *,
    invocation_index: int = 0,
) -> ModuleOutputMetadata:
    """Describe one output of a resolved module without capturing it."""
    if not isinstance(module, ResolvedModule):
        raise PyTorchIntegrationError(
            f"module must be ResolvedModule, received {type(module).__name__}"
        )
    return ModuleOutputMetadata(
        module_name=module.module_path,
        module_identity=module.module_identity,
        invocation_index=invocation_index,
        tensor=describe_tensor(output),
    )
