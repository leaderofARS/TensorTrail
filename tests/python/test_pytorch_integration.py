"""PyTorch integration foundation: configuration, identity, metadata, lifecycle."""

from __future__ import annotations

import copy
import gc
import json
import subprocess
import sys
import weakref

import pytest

import tensortrail as tt
import tensortrail.integrations.pytorch as ttp
from tests.conftest import requires_torch


class _Network:
    """Factory mixin kept separate so torch is imported inside tests."""

    @staticmethod
    def build(torch: object) -> object:
        class Network(torch.nn.Module):  # type: ignore[name-defined]
            def __init__(self) -> None:
                super().__init__()
                self.encoder = torch.nn.Sequential(  # type: ignore[attr-defined]
                    torch.nn.Linear(4, 8),  # type: ignore[attr-defined]
                    torch.nn.ReLU(),  # type: ignore[attr-defined]
                    torch.nn.Linear(8, 2),  # type: ignore[attr-defined]
                )
                self.classifier = torch.nn.Linear(2, 1)  # type: ignore[attr-defined]

            def forward(self, inputs: object) -> object:
                return self.classifier(self.encoder(inputs))

        return Network()


def _network(torch: object) -> object:
    return _Network.build(torch)


def _registry(
    torch: object, model: object, modules: list[str], **kwargs: object
) -> ttp.ModuleRegistry:
    config = ttp.CaptureConfig(modules=modules, **kwargs)  # type: ignore[arg-type]
    return ttp.ModuleRegistry.from_model(model, config)


def test_public_namespace_does_not_expose_a_capture_api() -> None:
    assert not hasattr(tt, "capture")


def test_integration_import_does_not_load_torch() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import tensortrail.integrations.pytorch as ttp\n"
            "print(ttp.is_available())\n"
            "print('torch' in sys.modules)\n",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    lines = completed.stdout.strip().splitlines()
    assert lines[1] == "False"


def test_capture_config_defaults_and_order() -> None:
    config = ttp.CaptureConfig(modules=["encoder", "classifier"])
    assert config.modules == ("encoder", "classifier")
    assert config.capture_outputs is True
    assert config.capture_inputs is False
    assert config.strict_selection is True


def test_capture_config_rejects_empty_selection() -> None:
    with pytest.raises(ttp.InvalidModuleSelectionError, match="at least one"):
        ttp.CaptureConfig(modules=[])


def test_capture_config_rejects_duplicate_paths() -> None:
    with pytest.raises(ttp.InvalidModuleSelectionError, match="more than once"):
        ttp.CaptureConfig(modules=["encoder", "encoder"])


@pytest.mark.parametrize(
    "path",
    ["", " encoder", "encoder ", ".encoder", "encoder.", "encoder..layer", "encoder layer"],
)
def test_capture_config_rejects_malformed_paths(path: str) -> None:
    with pytest.raises(ttp.InvalidModuleSelectionError):
        ttp.CaptureConfig(modules=[path])


def test_capture_config_rejects_string_as_module_sequence() -> None:
    with pytest.raises(ttp.InvalidModuleSelectionError, match="sequence"):
        ttp.CaptureConfig(modules="encoder")  # type: ignore[arg-type]


def test_capture_config_rejects_unimplemented_input_capture() -> None:
    with pytest.raises(ttp.PyTorchIntegrationError, match="not implemented"):
        ttp.CaptureConfig(modules=["encoder"], capture_inputs=True)


def test_capture_config_rejects_disabled_output_capture() -> None:
    with pytest.raises(ttp.PyTorchIntegrationError, match="not supported"):
        ttp.CaptureConfig(modules=["encoder"], capture_outputs=False)


def test_capture_config_rejects_non_bool_flags() -> None:
    with pytest.raises(ttp.PyTorchIntegrationError, match="bool"):
        ttp.CaptureConfig(modules=["encoder"], strict_selection=1)  # type: ignore[arg-type]


@requires_torch
def test_module_registry_resolves_paths_in_caller_order() -> None:
    import torch

    model = _network(torch)
    registry = _registry(torch, model, ["classifier", "encoder.0", "encoder.2"])

    assert registry.module_paths == ("classifier", "encoder.0", "encoder.2")
    assert registry.unresolved == ()
    assert registry.selection.entries[0].module_identity == "classifier"
    assert registry.selection.entries[0].module_type.endswith("Linear")
    assert isinstance(registry.get_module("classifier"), torch.nn.Linear)
    assert "classifier" in registry
    assert len(registry) == 3


@requires_torch
def test_strict_selection_rejects_unknown_path() -> None:
    import torch

    model = _network(torch)
    with pytest.raises(ttp.InvalidModuleSelectionError, match="not present"):
        _registry(torch, model, ["classifier", "missing"])


@requires_torch
def test_non_strict_selection_records_unresolved_paths() -> None:
    import torch

    model = _network(torch)
    registry = _registry(
        torch,
        model,
        ["classifier", "missing"],
        strict_selection=False,
    )
    assert registry.module_paths == ("classifier",)
    assert registry.unresolved == ("missing",)
    with pytest.raises(ttp.InvalidModuleSelectionError, match="not part of"):
        registry.get_module("missing")


@requires_torch
def test_non_strict_selection_requires_one_resolved_path() -> None:
    import torch

    model = _network(torch)
    with pytest.raises(ttp.InvalidModuleSelectionError, match="none"):
        _registry(torch, model, ["missing"], strict_selection=False)


@requires_torch
def test_shared_module_instance_is_rejected_as_ambiguous() -> None:
    import torch

    class SharedModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.shared = torch.nn.Linear(4, 4)
            self.alias = self.shared

        def forward(self, inputs: object) -> object:
            return self.alias(self.shared(inputs))

    model = SharedModel()
    with pytest.raises(ttp.InvalidModuleSelectionError, match="same module instance"):
        _registry(torch, model, ["shared", "alias"])


@requires_torch
def test_tensor_metadata_is_read_without_copy_and_preserves_properties() -> None:
    import torch

    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3).requires_grad_(True)
    pointer = tensor.data_ptr()
    metadata = ttp.describe_tensor(tensor)

    assert metadata.shape == (2, 3)
    assert metadata.dtype == "torch.float32"
    assert metadata.device == "cpu"
    assert metadata.device_type == "cpu"
    assert metadata.requires_grad is True
    assert metadata.is_contiguous is True
    assert tensor.data_ptr() == pointer
    assert tensor.dtype == torch.float32
    assert tensor.device.type == "cpu"
    json.dumps(metadata.to_dict())


@requires_torch
def test_non_contiguous_tensor_is_described_accurately() -> None:
    import torch

    tensor = torch.arange(12, dtype=torch.float64).reshape(3, 4).t()
    metadata = ttp.describe_tensor(tensor)

    assert metadata.shape == (4, 3)
    assert metadata.is_contiguous is False
    assert metadata.dtype == "torch.float64"


@requires_torch
def test_non_tensor_output_is_rejected() -> None:
    import torch

    with pytest.raises(ttp.UnsupportedOutputError, match=r"torch\.Tensor"):
        ttp.describe_tensor((torch.ones(1), torch.ones(1)))


@requires_torch
def test_module_output_metadata_flattens_json_document() -> None:
    import torch

    model = _network(torch)
    registry = _registry(torch, model, ["classifier"])
    entry = registry.selection.entries[0]
    output = registry.get_module("classifier")(torch.ones(2, 2))

    metadata = ttp.describe_module_output(entry, output, invocation_index=3)
    document = metadata.to_dict()

    assert document["module_name"] == "classifier"
    assert document["module_identity"] == "classifier"
    assert document["invocation_index"] == 3
    assert document["shape"] == [2, 1]
    assert document["dtype"] == "torch.float32"
    json.dumps(document)


@requires_torch
def test_module_output_metadata_rejects_invalid_index() -> None:
    import torch

    model = _network(torch)
    entry = _registry(torch, model, ["classifier"]).selection.entries[0]
    output = torch.ones(1, 2)
    with pytest.raises(ttp.PyTorchIntegrationError, match="invocation_index"):
        ttp.describe_module_output(entry, output, invocation_index=-1)


@requires_torch
def test_hook_lifecycle_context_tracks_invocations_and_cleans_up() -> None:
    import torch

    model = _network(torch)
    registry = _registry(torch, model, ["encoder.0", "classifier"])
    lifecycle = ttp.HookLifecycle(registry)

    with lifecycle:
        assert lifecycle.state == "registered"
        model(torch.ones(2, 4))
        assert lifecycle.state == "active"
        assert dict(lifecycle.invocation_counts) == {
            "encoder.0": 1,
            "classifier": 1,
        }

    assert lifecycle.state == "cleaned_up"
    assert lifecycle.registered_hook_count == 0
    model(torch.ones(2, 4))
    assert dict(lifecycle.invocation_counts) == {
        "encoder.0": 1,
        "classifier": 1,
    }


@requires_torch
def test_hook_lifecycle_explicit_transitions_and_idempotent_cleanup() -> None:
    import torch

    model = _network(torch)
    registry = _registry(torch, model, ["classifier"])
    lifecycle = ttp.HookLifecycle(registry)

    lifecycle.register()
    assert lifecycle.state == "registered"
    lifecycle.complete()
    assert lifecycle.state == "completed"
    lifecycle.cleanup()
    assert lifecycle.state == "cleaned_up"
    lifecycle.cleanup()
    assert lifecycle.state == "cleaned_up"

    with pytest.raises(ttp.CaptureLifecycleError, match="cannot complete"):
        lifecycle.complete()


@requires_torch
def test_hook_lifecycle_can_complete_without_an_invocation() -> None:
    import torch

    model = _network(torch)
    lifecycle = ttp.HookLifecycle(_registry(torch, model, ["classifier"]))
    lifecycle.register()
    lifecycle.complete()
    assert lifecycle.state == "completed"
    lifecycle.cleanup()


@requires_torch
def test_hook_lifecycle_records_failure_reason() -> None:
    import torch

    model = _network(torch)
    lifecycle = ttp.HookLifecycle(_registry(torch, model, ["classifier"]))
    lifecycle.register()
    lifecycle.fail("forward raised")
    assert lifecycle.state == "failed"
    assert lifecycle.failure_reason == "forward raised"
    lifecycle.cleanup()
    assert lifecycle.state == "cleaned_up"


@requires_torch
def test_hook_lifecycle_cleans_up_when_model_forward_raises() -> None:
    import torch

    class Boom(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

        def forward(self, _inputs: object) -> object:
            raise RuntimeError("forward failed")

    model = Boom()
    lifecycle = ttp.HookLifecycle(_registry(torch, model, ["linear"]))
    with pytest.raises(RuntimeError, match="forward failed"), lifecycle:
        model(torch.ones(2, 2))

    assert lifecycle.state == "cleaned_up"
    assert lifecycle.failure_reason == "forward failed"
    assert lifecycle.registered_hook_count == 0


@requires_torch
def test_hook_lifecycle_does_not_remove_external_hooks() -> None:
    import torch

    model = _network(torch)
    calls: list[int] = []
    external = model.classifier.register_forward_hook(
        lambda _module, _inputs, _output: calls.append(1)
    )
    try:
        with ttp.HookLifecycle(_registry(torch, model, ["classifier"])):
            model(torch.ones(1, 4))
        assert len(calls) == 1
        model(torch.ones(1, 4))
        assert len(calls) == 2
    finally:
        external.remove()


@requires_torch
def test_partial_registration_failure_rolls_back_owned_hooks() -> None:
    import torch

    class RefusingHookModule(torch.nn.Module):
        def register_forward_hook(  # type: ignore[override]
            self,
            _hook: object,
            *,
            _prepend: bool = False,
            _with_kwargs: bool = False,
            _always_call: bool = False,
        ) -> object:
            raise RuntimeError("registration refused")

    class PartialModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.first = torch.nn.Linear(2, 2)
            self.refusing = RefusingHookModule()

        def forward(self, inputs: object) -> object:
            return self.first(inputs)

    model = PartialModel()
    registry = _registry(torch, model, ["first", "refusing"])
    lifecycle = ttp.HookLifecycle(registry)

    with pytest.raises(ttp.CaptureRegistrationError, match="registration refused"):
        lifecycle.register()
    assert lifecycle.state == "failed"
    assert lifecycle.registered_hook_count == 0

    # The successfully registered first hook has been removed and ownership
    # released, so a fresh lifecycle can claim the module.
    replacement = ttp.HookLifecycle(_registry(torch, model, ["first"]))
    replacement.register()
    model(torch.ones(1, 2))
    assert dict(replacement.invocation_counts) == {"first": 1}
    replacement.cleanup()


@requires_torch
def test_overlapping_lifecycles_on_the_same_module_are_rejected() -> None:
    import torch

    model = _network(torch)
    registry = _registry(torch, model, ["classifier"])
    first = ttp.HookLifecycle(registry)
    second = ttp.HookLifecycle(registry)

    first.register()
    try:
        with pytest.raises(ttp.CaptureRegistrationError, match="another HookLifecycle"):
            second.register()
        assert second.state == "created"
    finally:
        first.cleanup()

    second.register()
    second.cleanup()


@requires_torch
def test_hook_lifecycle_preserves_forward_and_backward_results() -> None:
    import torch

    torch.manual_seed(1234)
    reference_model = _network(torch)
    candidate_model = copy.deepcopy(reference_model)
    inputs = torch.randn(3, 4)

    reference_output = reference_model(inputs)
    reference_output.square().sum().backward()

    with ttp.HookLifecycle(_registry(torch, candidate_model, ["encoder.0", "classifier"])):
        candidate_output = candidate_model(inputs)
        candidate_output.square().sum().backward()

    assert torch.equal(reference_output, candidate_output)
    assert candidate_output.requires_grad is True
    assert candidate_output.dtype == reference_output.dtype
    assert candidate_output.device == reference_output.device

    for reference_parameter, candidate_parameter in zip(
        reference_model.parameters(),
        candidate_model.parameters(),
        strict=True,
    ):
        assert reference_parameter.grad is not None
        assert candidate_parameter.grad is not None
        assert torch.equal(reference_parameter.grad, candidate_parameter.grad)


@requires_torch
def test_hook_lifecycle_retains_no_output_reference() -> None:
    import torch

    model = _network(torch)
    lifecycle = ttp.HookLifecycle(_registry(torch, model, ["classifier"]))
    with lifecycle:
        output = model(torch.ones(1, 4))
        reference = weakref.ref(output)
    del output
    gc.collect()
    assert reference() is None


@requires_torch
def test_execution_session_accepts_manual_module_output_metadata() -> None:
    import torch

    torch.manual_seed(7)
    model = _network(torch)
    registry = _registry(torch, model, ["classifier"])
    entry = registry.selection.entries[0]
    inputs = torch.randn(2, 4)
    output = registry.get_module("classifier")(model.encoder(inputs))
    metadata = ttp.describe_module_output(entry, output)

    session = tt.ExecutionSession.create(
        model_id="pytorch-foundation",
        model_version="1.0",
        framework="pytorch",
        precision="float32",
        framework_version=torch.__version__,
    )
    checkpoint = session.add_checkpoint(
        name=entry.module_identity,
        tensor=output,
        stage_name="classifier",
        operation_type="module_output",
        metadata=metadata.to_dict(),
    )
    session.finalize()

    assert checkpoint.tensor_source == "torch"
    assert checkpoint.tensor_shape == (2, 1)
    assert checkpoint.metadata["module_identity"] == "classifier"
    assert session.status == "completed"


@requires_torch
def test_manual_module_output_sessions_validate_end_to_end() -> None:
    import torch

    torch.manual_seed(11)
    model = _network(torch)
    registry = _registry(torch, model, ["classifier"])
    entry = registry.selection.entries[0]
    inputs = torch.randn(2, 4)
    output = registry.get_module("classifier")(model.encoder(inputs))

    sessions = [
        tt.ExecutionSession.create(
            model_id="pytorch-foundation",
            model_version=version,
            framework="pytorch",
            precision="float32",
        )
        for version in ("1.0", "1.1")
    ]
    for session in sessions:
        session.add_checkpoint(
            name=entry.module_identity,
            tensor=output.clone(),
            metadata=ttp.describe_module_output(entry, output).to_dict(),
        )
        session.finalize()

    result = tt.validate(
        sessions[0],
        sessions[1],
        policy=tt.ValidationPolicy(backend="numpy"),
    )
    assert result.status == "passed"
    assert result.alignment.matched_count == 1


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: RuntimeError(),
        lambda: ValueError("   "),
    ],
)
@requires_torch
def test_hook_lifecycle_empty_exception_message_is_not_masked(
    exc_factory: object,
) -> None:
    import torch

    model = _network(torch)
    lifecycle = ttp.HookLifecycle(_registry(torch, model, ["classifier"]))
    raised = exc_factory()  # type: ignore[operator]
    with pytest.raises(type(raised)), lifecycle:
        model(torch.ones(1, 4))
        raise raised

    assert lifecycle.state == "cleaned_up"
    assert lifecycle.failure_reason == type(raised).__name__
    assert lifecycle.registered_hook_count == 0


def test_require_torch_raises_actionable_error_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch":
            raise ModuleNotFoundError("No module named 'torch'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ttp.PyTorchUnavailableError, match=r"tensortrail\[torch\]"):
        ttp.require_torch()


def test_torch_version_returns_none_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    assert ttp.is_available() is False
    assert ttp.torch_version() is None


@pytest.mark.parametrize(
    "bad_version",
    ["1.13.1+cpu", "1.0.0", "invalid", "", None],
)
def test_require_torch_rejects_unsupported_and_unparseable_versions(
    monkeypatch: pytest.MonkeyPatch,
    bad_version: object,
) -> None:
    import sys
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(__version__=bad_version))
    with pytest.raises(ttp.PyTorchIntegrationError, match="PyTorch"):
        ttp.require_torch()


@pytest.mark.parametrize("good_version", ["2.0.0", "2.9.1+cpu"])
def test_require_torch_accepts_supported_versions(
    monkeypatch: pytest.MonkeyPatch,
    good_version: str,
) -> None:
    import sys
    from types import SimpleNamespace

    fake_torch = SimpleNamespace(__version__=good_version)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert ttp.require_torch() is fake_torch


@requires_torch
def test_module_registry_rejects_duplicate_module_instances_directly() -> None:
    import torch

    shared = torch.nn.Linear(2, 2)
    selection = ttp.ModuleSelection(
        entries=(
            ttp.ResolvedModule(
                module_path="first",
                module_identity="first",
                module_type="torch.nn.modules.linear.Linear",
            ),
            ttp.ResolvedModule(
                module_path="second",
                module_identity="second",
                module_type="torch.nn.modules.linear.Linear",
            ),
        )
    )
    with pytest.raises(ttp.InvalidModuleSelectionError, match="same module instance"):
        ttp.ModuleRegistry(
            model=shared,
            selection=selection,
            modules={"first": shared, "second": shared},
        )


@requires_torch
def test_hook_lifecycle_rejects_illegal_transitions() -> None:
    import torch

    model = _network(torch)
    lifecycle = ttp.HookLifecycle(_registry(torch, model, ["classifier"]))

    with pytest.raises(ttp.CaptureLifecycleError, match="created"):
        lifecycle.complete()
    with pytest.raises(ttp.CaptureLifecycleError, match="created"):
        lifecycle.fail("too early")

    lifecycle.register()
    try:
        with pytest.raises(ttp.CaptureLifecycleError, match="registered"):
            lifecycle.register()
        with pytest.raises(ttp.CaptureLifecycleError, match="registered"):
            lifecycle.__enter__()
        with pytest.raises(ttp.CaptureLifecycleError, match="non-empty"):
            lifecycle.fail("   ")
    finally:
        lifecycle.cleanup()

    with pytest.raises(ttp.CaptureLifecycleError, match="cleaned_up"):
        lifecycle.complete()
    with pytest.raises(ttp.CaptureLifecycleError, match="cleaned_up"):
        lifecycle.fail("too late")
    with pytest.raises(ttp.CaptureLifecycleError, match="cleaned_up"):
        lifecycle.register()


@pytest.mark.parametrize("training", [True, False])
@requires_torch
def test_hook_lifecycle_preserves_model_state_and_post_cleanup_execution(
    training: bool,
) -> None:
    import torch

    torch.manual_seed(99)
    reference_model = _network(torch)
    reference_model.train(training)
    candidate_model = copy.deepcopy(reference_model)
    candidate_model.train(training)
    initial_params = [param.detach().clone() for param in candidate_model.parameters()]
    inputs = torch.randn(3, 4)

    grad_enabled_before = torch.is_grad_enabled()
    reference_output = reference_model(inputs)
    reference_output.square().sum().backward()

    lifecycle = ttp.HookLifecycle(_registry(torch, candidate_model, ["encoder.0", "classifier"]))
    with lifecycle:
        assert candidate_model.training is training
        assert torch.is_grad_enabled() is grad_enabled_before
        candidate_output = candidate_model(inputs)
        candidate_output.square().sum().backward()

    assert candidate_model.training is training
    assert torch.is_grad_enabled() is grad_enabled_before
    assert torch.equal(reference_output, candidate_output)
    assert candidate_output.dtype == reference_output.dtype
    assert candidate_output.device == reference_output.device
    assert candidate_output.requires_grad == reference_output.requires_grad
    for before, after in zip(initial_params, candidate_model.parameters(), strict=True):
        assert torch.equal(before, after)

    counts_after_cleanup = dict(lifecycle.invocation_counts)
    candidate_model.zero_grad()
    post_output = candidate_model(inputs)
    post_output.square().sum().backward()
    assert torch.equal(reference_output, post_output)
    assert dict(lifecycle.invocation_counts) == counts_after_cleanup
    for reference_param, candidate_param in zip(
        reference_model.parameters(),
        candidate_model.parameters(),
        strict=True,
    ):
        assert reference_param.grad is not None
        assert candidate_param.grad is not None
        assert torch.equal(reference_param.grad, candidate_param.grad)
