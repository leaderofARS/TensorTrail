"""Capture configuration contracts for the PyTorch integration.

The 0.3.0 foundation validates *which* modules may participate in a future
capture. It does not attach hooks or register checkpoints by itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .exceptions import InvalidModuleSelectionError, PyTorchIntegrationError

__all__ = ["CaptureConfig", "validate_module_path"]


def validate_module_path(value: object) -> str:
    """Validate one dotted PyTorch module path.

    Paths must be non-empty, must not refer to the root module, and must not
    contain empty segments, surrounding whitespace, or embedded whitespace.
    Selection is explicit: the path is returned unchanged.
    """
    if not isinstance(value, str):
        raise InvalidModuleSelectionError(
            f"module path must be a string, received {type(value).__name__}"
        )
    if not value:
        raise InvalidModuleSelectionError(
            "module path must not be empty; selecting the root model is not supported"
        )
    if value != value.strip():
        raise InvalidModuleSelectionError(
            f"module path {value!r} must not have surrounding whitespace"
        )
    if value.startswith(".") or value.endswith(".") or ".." in value:
        raise InvalidModuleSelectionError(f"module path {value!r} contains an empty segment")
    if any(character.isspace() or ord(character) < 32 for character in value):
        raise InvalidModuleSelectionError(
            f"module path {value!r} must not contain whitespace or control characters"
        )
    if any(not segment for segment in value.split(".")):
        raise InvalidModuleSelectionError(f"module path {value!r} contains an empty segment")
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class CaptureConfig:
    """Which modules may participate in future execution capture.

    The 0.3.0 foundation supports output selection only. ``capture_inputs`` and
    disabling ``capture_outputs`` are rejected explicitly rather than accepted
    as configuration that would have no effect.

    ``strict_selection`` controls unresolved paths during module resolution.
    ``modules`` preserves caller order and must not contain duplicates.
    """

    modules: Sequence[str]
    capture_outputs: bool = True
    capture_inputs: bool = False
    strict_selection: bool = True

    def __post_init__(self) -> None:
        for field_name in ("capture_outputs", "capture_inputs", "strict_selection"):
            value = getattr(self, field_name)
            if not isinstance(value, bool):
                raise PyTorchIntegrationError(
                    f"{field_name} must be a bool, received {type(value).__name__}"
                )

        modules = self.modules
        if isinstance(modules, (str, bytes)) or not isinstance(modules, Sequence):
            raise InvalidModuleSelectionError("modules must be a sequence of dotted module paths")

        normalized: list[str] = []
        seen: set[str] = set()
        for item in modules:
            path = validate_module_path(item)
            if path in seen:
                raise InvalidModuleSelectionError(
                    f"module path {path!r} is selected more than once"
                )
            seen.add(path)
            normalized.append(path)

        if not normalized:
            raise InvalidModuleSelectionError("modules must contain at least one module path")
        if not self.capture_outputs:
            raise PyTorchIntegrationError(
                "capture_outputs=False is not supported in 0.3.0; output metadata is the "
                "only implemented capture surface"
            )
        if self.capture_inputs:
            raise PyTorchIntegrationError(
                "module-input capture is not implemented in 0.3.0; keep capture_inputs=False"
            )

        object.__setattr__(self, "modules", tuple(normalized))
