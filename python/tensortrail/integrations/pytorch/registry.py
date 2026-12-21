"""Deterministic PyTorch module resolution and identity metadata.

Module identity in 0.3.0 is the resolved dotted path. Shared module instances
selected through two different paths are rejected because invocation-level
identity is not implemented yet.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .compatibility import require_torch
from .config import CaptureConfig, validate_module_path
from .exceptions import InvalidModuleSelectionError, PyTorchIntegrationError

__all__ = [
    "ModuleRegistry",
    "ModuleSelection",
    "ResolvedModule",
    "resolve_modules",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class ResolvedModule:
    """Metadata for one selected module.

    ``module_identity`` is the stable identity used within a session. In 0.3.0
    it equals ``module_path``; invocation identity is deferred to 0.3.2/0.3.3.
    The module object itself is owned by :class:`ModuleRegistry`, not by this
    record.
    """

    module_path: str
    module_identity: str
    module_type: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "module_path",
            validate_module_path(self.module_path),
        )
        if not isinstance(self.module_identity, str) or not self.module_identity.strip():
            raise InvalidModuleSelectionError("module_identity must be a non-empty string")
        if self.module_identity != self.module_identity.strip():
            raise InvalidModuleSelectionError(
                "module_identity must not have surrounding whitespace"
            )
        if not isinstance(self.module_type, str) or not self.module_type.strip():
            raise InvalidModuleSelectionError("module_type must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible metadata document."""
        return {
            "module_path": self.module_path,
            "module_identity": self.module_identity,
            "module_type": self.module_type,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class ModuleSelection:
    """Resolved modules and explicitly unresolved paths, in caller order."""

    entries: tuple[ResolvedModule, ...]
    unresolved: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        entries = self.entries
        if not isinstance(entries, tuple):
            raise InvalidModuleSelectionError("entries must be a tuple of ResolvedModule")
        if not entries:
            raise InvalidModuleSelectionError("selection must contain at least one module")
        if not all(isinstance(entry, ResolvedModule) for entry in entries):
            raise InvalidModuleSelectionError("entries must contain only ResolvedModule records")

        unresolved = self.unresolved
        if not isinstance(unresolved, tuple):
            raise InvalidModuleSelectionError("unresolved must be a tuple of module paths")
        checked_unresolved = tuple(validate_module_path(path) for path in unresolved)
        if len(set(checked_unresolved)) != len(checked_unresolved):
            raise InvalidModuleSelectionError("unresolved module paths must be unique")

        paths = tuple(entry.module_path for entry in entries)
        identities = tuple(entry.module_identity for entry in entries)
        if len(set(paths)) != len(paths):
            raise InvalidModuleSelectionError("resolved module paths must be unique")
        if len(set(identities)) != len(identities):
            raise InvalidModuleSelectionError("module identities must be unique")
        overlap = set(paths) & set(checked_unresolved)
        if overlap:
            raise InvalidModuleSelectionError(
                "module path(s) cannot be both resolved and unresolved: "
                + ", ".join(sorted(overlap))
            )
        object.__setattr__(self, "unresolved", checked_unresolved)

    @property
    def module_paths(self) -> tuple[str, ...]:
        """Resolved paths in caller order."""
        return tuple(entry.module_path for entry in self.entries)

    def entry_for(self, module_path: str) -> ResolvedModule:
        """Return the record for one resolved path."""
        for entry in self.entries:
            if entry.module_path == module_path:
                return entry
        raise InvalidModuleSelectionError(
            f"module path {module_path!r} is not resolved; "
            f"available paths: {', '.join(self.module_paths)}"
        )

    def __iter__(self) -> Iterator[ResolvedModule]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible metadata document."""
        return {
            "entries": [entry.to_dict() for entry in self.entries],
            "unresolved": list(self.unresolved),
        }


def resolve_modules(model: object, config: CaptureConfig) -> ModuleSelection:
    """Resolve configured paths against a PyTorch model.

    Order follows ``config.modules``. In strict mode an unresolved path raises
    immediately. In non-strict mode unresolved paths are returned in
    ``ModuleSelection.unresolved`` and must leave at least one resolved module.

    Raises
    ------
    PyTorchIntegrationError
        If PyTorch is unavailable or ``model`` is not a module.
    InvalidModuleSelectionError
        For unresolved paths in strict mode, ambiguous shared instances, or an
        empty result.
    """
    torch = require_torch()
    if not isinstance(model, torch.nn.Module):
        raise PyTorchIntegrationError(
            f"model must be a torch.nn.Module, received {type(model).__name__}"
        )
    if not isinstance(config, CaptureConfig):
        raise PyTorchIntegrationError(
            f"config must be CaptureConfig, received {type(config).__name__}"
        )

    entries: list[ResolvedModule] = []
    unresolved: list[str] = []
    instance_paths: dict[int, str] = {}

    for module_path in config.modules:
        try:
            module = model.get_submodule(module_path)
        except (AttributeError, KeyError) as error:
            if config.strict_selection:
                raise InvalidModuleSelectionError(
                    f"module path {module_path!r} is not present in "
                    f"{type(model).__module__}.{type(model).__qualname__}"
                ) from error
            unresolved.append(module_path)
            continue

        if not isinstance(module, torch.nn.Module):  # pragma: no cover - defensive
            raise InvalidModuleSelectionError(
                f"module path {module_path!r} did not resolve to a torch.nn.Module"
            )

        existing_path = instance_paths.get(id(module))
        if existing_path is not None:
            raise InvalidModuleSelectionError(
                f"module paths {existing_path!r} and {module_path!r} refer to the same "
                "module instance; shared-instance capture requires invocation identity "
                "and is not supported in 0.3.0"
            )
        instance_paths[id(module)] = module_path

        module_type = f"{type(module).__module__}.{type(module).__qualname__}"
        entries.append(
            ResolvedModule(
                module_path=module_path,
                module_identity=module_path,
                module_type=module_type,
            )
        )

    if not entries:
        raise InvalidModuleSelectionError(
            "none of the selected module paths could be resolved: " + ", ".join(unresolved)
        )

    return ModuleSelection(entries=tuple(entries), unresolved=tuple(unresolved))


class ModuleRegistry:
    """Owns the resolved module objects for one model selection.

    The registry is a resolution and lookup boundary. It does not attach hooks,
    capture tensors, or modify the model.
    """

    __slots__ = ("_model", "_modules", "_selection")

    def __init__(
        self,
        *,
        model: Any,
        selection: ModuleSelection,
        modules: Mapping[str, Any],
    ) -> None:
        if not isinstance(selection, ModuleSelection):
            raise PyTorchIntegrationError(
                f"selection must be ModuleSelection, received {type(selection).__name__}"
            )
        expected = selection.module_paths
        if set(modules) != set(expected):
            raise InvalidModuleSelectionError("resolved module objects do not match the selection")
        instance_paths: dict[int, str] = {}
        for module_path in expected:
            module = modules[module_path]
            existing_path = instance_paths.get(id(module))
            if existing_path is not None:
                raise InvalidModuleSelectionError(
                    f"module paths {existing_path!r} and {module_path!r} refer to the same "
                    "module instance; shared-instance capture requires invocation identity "
                    "and is not supported in 0.3.0"
                )
            instance_paths[id(module)] = module_path
        self._model = model
        self._selection = selection
        self._modules = MappingProxyType(dict(modules))

    @classmethod
    def from_model(cls, model: object, config: CaptureConfig) -> ModuleRegistry:
        """Resolve ``config`` against ``model`` and retain the module objects."""
        selection = resolve_modules(model, config)
        modules = {
            entry.module_path: model.get_submodule(entry.module_path)  # type: ignore[attr-defined]
            for entry in selection.entries
        }
        return cls(model=model, selection=selection, modules=modules)

    @property
    def selection(self) -> ModuleSelection:
        """Resolved metadata in caller order."""
        return self._selection

    @property
    def module_paths(self) -> tuple[str, ...]:
        """Resolved paths in caller order."""
        return self._selection.module_paths

    @property
    def unresolved(self) -> tuple[str, ...]:
        """Configured paths that were skipped in non-strict mode."""
        return self._selection.unresolved

    def get_module(self, module_path: str) -> Any:
        """Return the selected module object for one path."""
        try:
            return self._modules[module_path]
        except KeyError as error:
            raise InvalidModuleSelectionError(
                f"module path {module_path!r} is not part of this registry; "
                f"available paths: {', '.join(self.module_paths)}"
            ) from error

    def __contains__(self, module_path: object) -> bool:
        return module_path in self._modules

    def __len__(self) -> int:
        return len(self._modules)

    def __repr__(self) -> str:
        return f"ModuleRegistry(paths={self.module_paths!r}, unresolved={self.unresolved!r})"
