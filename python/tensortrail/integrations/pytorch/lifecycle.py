"""Hook ownership and lifecycle management for the PyTorch integration.

The 0.3.0 lifecycle attaches inert forward hooks that count invocations and
track state. It deliberately does not retain tensor inputs or outputs; payload
capture is a later milestone. Every hook handle is owned by one lifecycle and is
removed by :meth:`HookLifecycle.cleanup`.
"""

from __future__ import annotations

import weakref
from collections.abc import Mapping, Sequence
from threading import Lock
from types import MappingProxyType, TracebackType
from typing import Any, Literal

from .exceptions import (
    CaptureLifecycleError,
    CaptureRegistrationError,
    PyTorchIntegrationError,
)
from .registry import ModuleRegistry, ModuleSelection

__all__ = ["CaptureState", "HookLifecycle"]

CaptureState = Literal[
    "created",
    "registered",
    "active",
    "completed",
    "failed",
    "cleaned_up",
]

_ACTIVE_STATES: tuple[CaptureState, ...] = ("registered", "active")
_OWNERSHIP_LOCK = Lock()
# Module -> weak reference to the lifecycle that currently owns its hooks.
# Values are weak so the registry never extends a lifecycle's lifetime.
_OWNERS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()


class HookLifecycle:
    """Owns forward hooks for one resolved module selection.

    States move ``created -> registered -> active -> completed`` or ``failed``,
    then to ``cleaned_up``. The context-manager form registers on entry and
    always cleans up on exit. State mutation is not thread-safe; simultaneous
    lifecycles for overlapping modules are rejected explicitly.

    The hooks never read or retain tensor inputs or outputs. This class is a
    lifecycle primitive, not the 0.3.1 capture API.
    """

    __slots__ = (
        "__weakref__",
        "_counts",
        "_failure_reason",
        "_handles",
        "_modules",
        "_path_by_id",
        "_registry",
        "_state",
    )

    def __init__(self, registry: ModuleRegistry) -> None:
        if not isinstance(registry, ModuleRegistry):
            raise PyTorchIntegrationError(
                f"registry must be ModuleRegistry, received {type(registry).__name__}"
            )
        self._registry = registry
        self._state: CaptureState = "created"
        self._handles: tuple[Any, ...] = ()
        self._modules: tuple[Any, ...] = ()
        self._path_by_id: dict[int, str] = {}
        self._counts: dict[str, int] = {}
        self._failure_reason: str | None = None

    @property
    def state(self) -> CaptureState:
        """Current lifecycle state."""
        return self._state

    @property
    def failure_reason(self) -> str | None:
        """Reason recorded by :meth:`fail`, if any."""
        return self._failure_reason

    @property
    def registered_hook_count(self) -> int:
        """Number of hooks currently owned by this lifecycle."""
        return len(self._handles)

    @property
    def invocation_counts(self) -> Mapping[str, int]:
        """Per-module invocation counts observed while hooks were active."""
        return MappingProxyType(dict(self._counts))

    @property
    def selection(self) -> ModuleSelection:
        """The resolved selection this lifecycle observes."""
        return self._registry.selection

    def register(self) -> HookLifecycle:
        """Attach one forward hook per selected module.

        Raises
        ------
        CaptureLifecycleError
            If the lifecycle is not in ``created``.
        CaptureRegistrationError
            If a module already belongs to another lifecycle or hook
            registration fails. Partial registration is rolled back.
        """
        if self._state != "created":
            raise CaptureLifecycleError(
                f"cannot register hooks in state {self._state!r}; "
                "create a new lifecycle for a new execution"
            )

        entries = self._registry.selection.entries
        modules = tuple(self._registry.get_module(entry.module_path) for entry in entries)
        self._claim_modules(modules)

        handles: list[Any] = []
        try:
            for module in modules:
                handles.append(module.register_forward_hook(self._hook))
        except Exception as error:
            _remove_handles(handles)
            self._release_modules(modules)
            self._state = "failed"
            self._failure_reason = f"hook registration failed: {error}"
            raise CaptureRegistrationError(f"could not register a forward hook: {error}") from error

        self._handles = tuple(handles)
        self._modules = modules
        self._path_by_id = {
            id(module): entry.module_path for module, entry in zip(modules, entries, strict=True)
        }
        self._state = "registered"
        return self

    def complete(self) -> None:
        """Mark a normal execution as complete without removing hooks."""
        if self._state not in _ACTIVE_STATES:
            raise CaptureLifecycleError(f"cannot complete a lifecycle in state {self._state!r}")
        self._state = "completed"

    def fail(self, reason: str) -> None:
        """Mark a failed execution without removing hooks."""
        if self._state not in _ACTIVE_STATES:
            raise CaptureLifecycleError(f"cannot fail a lifecycle in state {self._state!r}")
        if not isinstance(reason, str) or not reason.strip():
            raise CaptureLifecycleError("failure reason must be a non-empty string")
        self._state = "failed"
        self._failure_reason = reason.strip()

    def cleanup(self) -> None:
        """Remove every owned hook and release module ownership.

        Cleanup is idempotent and safe to call after completion or failure.
        Hooks not owned by this lifecycle are never removed.
        """
        if self._state == "cleaned_up":
            return

        handles = self._handles
        self._handles = ()
        removal_error: Exception | None = None
        for handle in handles:
            try:
                handle.remove()
            except Exception as error:  # pragma: no cover - defensive
                if removal_error is None:
                    removal_error = error

        self._release_modules(self._modules)
        self._modules = ()
        self._path_by_id = {}
        self._state = "cleaned_up"
        if removal_error is not None:  # pragma: no cover - defensive
            raise CaptureLifecycleError(
                f"one or more registered hooks could not be removed: {removal_error}"
            ) from removal_error

    def _hook(self, module: Any, _inputs: Any, _output: Any) -> None:
        # Deliberately ignores inputs/output: no tensor reference is retained.
        if self._state not in _ACTIVE_STATES:
            return
        if self._state == "registered":
            self._state = "active"
        module_path = self._path_by_id.get(id(module))
        if module_path is not None:
            self._counts[module_path] = self._counts.get(module_path, 0) + 1

    def _claim_modules(self, modules: Sequence[Any]) -> None:
        with _OWNERSHIP_LOCK:
            for module in modules:
                owner_reference = _OWNERS.get(module)
                owner = owner_reference() if owner_reference is not None else None
                if owner is not None and owner is not self:
                    raise CaptureRegistrationError(
                        "another HookLifecycle is already registered on "
                        f"{type(module).__module__}.{type(module).__qualname__}; "
                        "simultaneous lifecycles for overlapping modules are not supported"
                    )
            for module in modules:
                _OWNERS[module] = weakref.ref(self)

    def _release_modules(self, modules: Sequence[Any]) -> None:
        if not modules:
            return
        with _OWNERSHIP_LOCK:
            for module in modules:
                owner_reference = _OWNERS.get(module)
                if owner_reference is None:
                    continue
                owner = owner_reference()
                if owner is self:
                    del _OWNERS[module]

    def __enter__(self) -> HookLifecycle:
        if self._state != "created":
            raise CaptureLifecycleError(f"cannot enter a lifecycle in state {self._state!r}")
        return self.register()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del traceback
        try:
            if exc_type is not None:
                if self._state in _ACTIVE_STATES:
                    reason = (
                        (str(exc_value).strip() or exc_type.__name__)
                        if exc_value is not None
                        else exc_type.__name__
                    )
                    self.fail(reason)
            elif self._state in _ACTIVE_STATES:
                self.complete()
        finally:
            self.cleanup()

    def __repr__(self) -> str:
        return (
            f"HookLifecycle(state={self._state!r}, "
            f"paths={self._registry.module_paths!r}, hooks={self.registered_hook_count})"
        )


def _remove_handles(handles: Sequence[Any]) -> None:
    for handle in handles:
        try:
            handle.remove()
        except Exception:  # pragma: no cover - defensive cleanup path
            continue
