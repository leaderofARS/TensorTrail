# PyTorch execution capture

This document is the contract for the PyTorch execution-capture subsystem. It
describes what version 0.3.0 implements, what it deliberately does not implement,
and which guarantees later releases must preserve.

> **Status: foundation only.** TensorTrail 0.3.0 establishes configuration,
> module resolution, tensor metadata, hook lifecycle and ownership, and manual
> `ExecutionSession` integration points. It does **not** capture tensor payloads.
> There is no `tt.capture` attribute, no automatic checkpoint registration, and no
> public capture function. Selected module-output capture is scheduled for 0.3.1.

## Boundary

PyTorch-specific execution belongs to the integration layer. Numerical comparison
belongs to the existing engine.

```text
user model + inputs
        |
        v
tensortrail.integrations.pytorch
  CaptureConfig -> module resolution -> ModuleRegistry
        |
        v
  HookLifecycle (owned forward hooks, no payload retention)
        |
        v
  TorchTensorMetadata / ModuleOutputMetadata (attribute reads only)
        |
        v
  ExecutionSession.add_checkpoint(...)     [explicit caller action]
        |
        v
  tt.validate(...) -> tt.compare(...) -> Rust / NumPy backend
```

Responsibilities:

| Component | Owns |
| --- | --- |
| `CaptureConfig` | Which module paths are selected and how resolution behaves |
| `resolve_modules`, `ModuleRegistry` | Selected module objects, resolved paths, identity records |
| `describe_tensor`, `describe_module_output` | Immutable metadata read from tensor attributes |
| `HookLifecycle` | Hook registration, ownership, state, invocation counts, cleanup |
| `ExecutionSession` | Checkpoint records and lifecycle (existing 0.2.0 contract) |
| Comparison engine | Numerical metrics and tolerances (unchanged) |

The integration package is `tensortrail.integrations.pytorch`. It is not
re-exported from the top-level `tensortrail` namespace, and importing it does not
import PyTorch.

## Capture configuration

```python
from tensortrail.integrations.pytorch import CaptureConfig, ModuleRegistry

config = CaptureConfig(
    modules=["encoder.0", "encoder.2", "classifier"],
    capture_outputs=True,
    capture_inputs=False,
    strict_selection=True,
)
registry = ModuleRegistry.from_model(model, config)
```

`CaptureConfig` is a frozen, slotted dataclass with these fields only:

| Field | Default | 0.3.0 behavior |
| --- | --- | --- |
| `modules` | required | Non-empty sequence of dotted paths; caller order preserved and normalized to a tuple |
| `capture_outputs` | `True` | Must be `True`; `False` is rejected because no other capture surface exists |
| `capture_inputs` | `False` | Must be `False`; input capture is not implemented |
| `strict_selection` | `True` | Unknown paths raise when `True`; are recorded in `selection.unresolved` when `False` |

Validation is explicit and never silently repairs a selection:

- an empty sequence, a bare string, or a non-sequence is rejected;
- duplicate paths are rejected;
- paths must not be empty, must not have surrounding or embedded whitespace or
  control characters, and must not contain empty segments (`.`, `..`, leading or
  trailing dots);
- selecting the root model with `""` is rejected;
- non-`bool` flag values are rejected;
- `capture_inputs=True` and `capture_outputs=False` raise
  `PyTorchIntegrationError` instead of being accepted as inert configuration.

`allow_repeated_calls`, `max_captures`, and `CaptureLimitExceededError` are not
exposed in 0.3.0. A configuration field is only added when it has implemented
behavior and tests.

## Module resolution and identity

`resolve_modules(model, config)` resolves each configured path with
`model.get_submodule(path)` against a `torch.nn.Module`. `ModuleRegistry.from_model`
performs the same resolution and retains the resolved module objects for the
lifecycle.

- Resolution order is the order of `config.modules`, not model registration order.
- In strict mode, the first unresolved path raises
  `InvalidModuleSelectionError`. Non-strict mode collects unresolved paths in
  `ModuleSelection.unresolved` and requires at least one resolved module.
- A resolved path records `module_path`, `module_identity`, and the fully
  qualified `module_type` (for example
  `torch.nn.modules.linear.Linear`).
- `module_identity` equals `module_path` in 0.3.0. Invocation identity and
  cross-execution identity are not implemented.
- Two selected paths that resolve to the same module instance are rejected as
  ambiguous. Alias attributes and tied weights therefore cannot both be selected
  until invocation-level identity exists.
- Model traversal, parameter discovery, and `named_modules()` are not used to
  infer implicit selections.
- `resolve_modules()` and `ModuleRegistry.__init__()` both reject duplicate
  module instances selected through different paths.

`ModuleSelection` enforces unique resolved paths, unique identities, unique
unresolved paths, no overlap between resolved and unresolved paths, and a
non-empty resolved set. `ModuleRegistry` exposes `selection`, `module_paths`,
`unresolved`, `get_module(path)`, `__contains__`, and `__len__`; it never attaches
hooks or alters the model.

## Tensor metadata

Metadata extraction reads public tensor attributes only. It does not clone,
detach, convert dtype, move devices, serialize, or modify the tensor.

```python
from tensortrail.integrations.pytorch import describe_module_output, describe_tensor

metadata = describe_tensor(output)
module_output = describe_module_output(entry, output, invocation_index=0)
```

`TorchTensorMetadata` contains:

| Field | Source | Example |
| --- | --- | --- |
| `shape` | `tuple(tensor.shape)` | `(1, 128, 768)` |
| `dtype` | `str(tensor.dtype)` | `"torch.float32"` |
| `device` | `str(tensor.device)` | `"cpu"`, `"cuda:0"` |
| `device_type` | `str(tensor.device.type)` | `"cpu"`, `"cuda"` |
| `requires_grad` | `tensor.requires_grad` | `True` |
| `is_contiguous` | `tensor.is_contiguous()` | `True` |

`ModuleOutputMetadata` adds `module_name`, `module_identity`, and a
**caller-supplied** `invocation_index`. The integration does not derive the
invocation index in 0.3.0, and the metadata object does not retain the tensor.
`to_dict()` returns a flat JSON-compatible document; `shape` becomes a list.

Non-tensor outputs, including tuples and dictionaries, raise
`UnsupportedOutputError`. Structured output handling is deferred to 0.3.5.
`describe_tensor` describes any `torch.Tensor` it is given; that does not imply the
comparison engine or persistence layer accepts that dtype or layout. Those checks
remain where they already live.

## Hook lifecycle and ownership

`HookLifecycle` is a low-level lifecycle primitive. Its hooks are intentionally
inert: they count invocations and drive state transitions, but they ignore both
inputs and outputs and retain no tensor reference. It is not the 0.3.1 capture
API.

```python
from tensortrail.integrations.pytorch import HookLifecycle

with HookLifecycle(registry) as lifecycle:
    output = model(inputs)
    counts = lifecycle.invocation_counts
```

States:

```text
created -> registered -> active -> completed
                    \-> failed
completed / failed / registered / active -> cleaned_up
```

- `register()` requires `created`, claims every selected module, and attaches one
  `register_forward_hook` handle per module. The first hook invocation moves
  `registered` to `active`; each invocation increments the per-path count.
- `complete()` and `fail(reason)` are legal only from `registered` or `active`.
  They record the outcome but do not remove hooks.
- `cleanup()` removes every handle owned by the lifecycle, releases module
  ownership, and is idempotent. It is legal from any state. A second call is a
  no-op.
- The context manager registers on entry, marks `failed` with the exception text
  (falling back to the exception class name when the message is empty or
  whitespace-only) if the body raises, marks `completed` otherwise, and always
  cleans up.
- If registration fails partway through, already-registered owned handles are
  removed, ownership is released, the state becomes `failed`, and
  `CaptureRegistrationError` is raised. A later lifecycle can claim the modules
  again.
- A process-wide weak ownership registry rejects a second lifecycle that would
  overlap a selected module. Ownership is released on cleanup. The registry uses
  weak references, so it never extends a lifecycle's lifetime.
- Only handles created by the lifecycle are removed. Hooks registered by user
  code continue to run.
- Overlapping lifecycles on disjoint module sets are allowed. Nested contexts
  that select the same module are rejected.
- State mutation is not thread-safe. Concurrent forward passes that increment the
  same counter are not a supported concurrency contract. Do not infer thread
  safety from the ownership lock, which only serializes claim/release checks.
- Capture limits are not implemented, so no limit exception exists.

## ExecutionSession integration

The integration does not introduce a second session type. `ExecutionSession`
remains authoritative for checkpoint registration and lifecycle. In 0.3.0 the
caller performs the bridge explicitly:

```python
session = tt.ExecutionSession.create(
    model_id="classifier",
    model_version="1.0",
    framework="pytorch",
    precision="float32",
    framework_version=torch.__version__,
)

metadata = describe_module_output(entry, output)
checkpoint = session.add_checkpoint(
    name=entry.module_identity,
    tensor=output,
    stage_name=entry.module_path,
    operation_type="module_output",
    metadata=metadata.to_dict(),
)
session.finalize()
```

What this does:

- registers a checkpoint whose payload is the original tensor object; the
  session owns an in-memory reference until it is discarded;
- stores the module metadata as a JSON-compatible mapping;
- leaves hooks and module selection entirely under the integration's lifecycle.

What it does not do:

- no hook automatically registers a checkpoint;
- no tensor is cloned, detached, converted, or moved;
- no PyTorch payload is persisted. `FilesystemStorage` still requires an explicit
  NumPy payload, and saving a torch tensor raises rather than converting it;
- no checkpoint identity or invocation index is derived automatically. Callers
  must keep names unique within a session.

This manual bridge is demonstrated in
`tests/python/test_pytorch_integration.py`, including a full
`tt.validate()` run over two sessions.

## Autograd and execution preservation

The lifecycle hooks return `None`, which leaves the module output unchanged. They
do not detach, clone, replace, or move anything, and they do not read or write
model parameters, training/evaluation mode, global gradient settings, or the
backward graph.

The foundation test compares two deep-copied models on the same input:

- forward outputs are exactly equal (`torch.equal`);
- parameter gradients are exactly equal;
- output `requires_grad`, dtype, and device are unchanged.

This verifies that attaching and cleaning up inert hooks does not alter forward or
backward results. It does not claim that retaining tensor payloads is free: a
caller who registers an output in a session keeps that tensor and potentially its
graph alive.

## Tensor ownership and memory

Rules for 0.3.0:

1. No implicit cloning.
2. No implicit detachment.
3. No implicit host/device transfer.
4. No implicit serialization.
5. No modification of the original output.
6. Captured references are owned by whoever stores them; `HookLifecycle` stores
   none.
7. `cleanup()` removes hooks and ownership records; it does not clear
   `ExecutionSession` payloads.
8. Metadata records are small, immutable, and contain no tensor storage.

Retaining an intermediate tensor can extend the lifetime of its storage and,
when it participates in autograd, graph-related objects. In-memory session
payloads are therefore a deliberate caller choice. Persisted artifacts are a
separate path and remain NumPy-only. The benchmark records that no output
reference survives `HookLifecycle` cleanup; it does not measure user-held session
payloads.

## Exceptions

All integration exceptions derive from `TensorTrailError` through
`PyTorchIntegrationError`:

| Exception | Raised when |
| --- | --- |
| `PyTorchIntegrationError` | Invalid integration input or unsupported configuration |
| `PyTorchUnavailableError` | A framework operation runs without PyTorch installed; also an `ImportError` |
| `InvalidModuleSelectionError` | Malformed, unresolved, empty, or ambiguous module selection |
| `UnsupportedOutputError` | A module output is not a `torch.Tensor` |
| `CaptureLifecycleError` | An illegal lifecycle transition or cleanup failure |
| `CaptureRegistrationError` | Hook registration fails or a module is already owned |

`CaptureLimitExceededError` is intentionally absent: no capture limit is
implemented, so an exception class for it would have no meaningful use. A capture
or registration failure is never converted into a successful validation result.

## Optional dependency and compatibility

- PyTorch remains optional. The NumPy-only installation path is unchanged.
- `import tensortrail` and `import tensortrail.integrations.pytorch` do not import
  torch. `is_available()` uses `importlib.util.find_spec`; `require_torch()`
  imports on demand, raises an actionable `PyTorchUnavailableError` if the
  dependency is missing, and validates `torch.__version__` against
  `MIN_TORCH_VERSION` (`2.0`); `torch_version()` returns `None` when torch is
  absent.
- Unsupported (`<2.0`) or unparseable PyTorch versions raise
  `PyTorchIntegrationError` with upgrade guidance.
- No other TensorTrail module imports the integration package.
- Tested locally with CPython 3.13.5 and torch 2.9.1+cpu on Windows 11. The
  project supports Python 3.11–3.14, but the PyTorch integration test matrix has
  not been expanded beyond the verified environment. CI does not install torch,
  so integration tests skip there rather than claiming unverified coverage.
- The Rust numerical core is unchanged and remains framework-independent.

## Performance baseline

`benchmarks/capture_foundation.py` measures the inert-hook foundation, not
payload capture. Recorded on Windows 11 (`Windows-11-10.0.26200-SP0`), CPython
3.13.5, torch 2.9.1+cpu, one thread, batch 8 × 64 features, three selected
modules, 300 forward repetitions and 100 registration repetitions:

| Measurement | Median |
| --- | ---: |
| Forward without hooks | 68.85 µs |
| Forward with three hooks | 74.05 µs |
| Forward overhead | 5.20 µs |
| Hook registration (three hooks) | 32.65 µs |
| Hook cleanup | 12.55 µs |
| Output reference retained after cleanup | no |

These are single-machine medians for an inert lifecycle. They are not a capture
throughput claim, not a GPU measurement, and not comparable across machines or
build profiles. Raw output is in
`benchmarks/results/capture-foundation-windows.json`.

## Unsupported in 0.3.0

The following are explicitly absent and must not be advertised:

- `tt.capture` or any public capture function;
- capture of module inputs or arbitrary output structures;
- tensor payload capture, storage, or checkpoint registration from hooks;
- gradient capture, graph tracing, Torch FX, or model patching;
- automatic capture of every operation;
- repeated-invocation identity (`#invocation=N` serialization);
- shared-module-instance selection;
- root-module selection;
- capture limits and `CaptureLimitExceededError`;
- GPU instrumentation, distributed execution, training, or optimization;
- PyTorch artifact persistence;
- thread-safety or concurrent-capture guarantees.

## Version boundary

| Capability | Target |
| --- | --- |
| Integration architecture, configuration, metadata, lifecycle | 0.3.0 |
| Basic selected module-output capture | 0.3.1 |
| Stable checkpoint identity | 0.3.2 |
| Repeated module invocation | 0.3.3 |
| Exception-safe hook lifecycle hardening | 0.3.4 |
| Structured output handling | 0.3.5 |
| Capture alignment | 0.3.6 |
| Earliest observed divergence | 0.3.7 |
| Downstream divergence analysis | 0.3.8 |
| Diagnostic reporting and performance | 0.3.9 |
| Integration stabilization | 0.3.10 |
| Integrated PyTorch regression diagnostics | 0.4.0 |

Later releases must preserve the contracts in this document unless a change is
explicitly documented and tested.
