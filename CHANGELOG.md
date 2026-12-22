# Changelog

All notable changes to TensorTrail are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
TensorTrail uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
The project is currently in the `0.x` series: public APIs may change in a minor
release, and such changes will be called out here.

## [0.3.0] - 2026-12-22

Published to PyPI on 2026-12-22 from the `v0.3.0` tag through the
release-triggered OIDC workflow (`run 50955688335`).

PyTorch execution-capture foundation. Establishes configuration, module
resolution, metadata, hook lifecycle, and test infrastructure only. It does not
capture tensor payloads and does not add a public capture API.

### Added

- `tensortrail.integrations.pytorch`, an optional, import-light integration
  boundary. Importing it does not import PyTorch; framework operations import it
  lazily and raise `PyTorchUnavailableError` with install guidance.
- `CaptureConfig` with explicit module paths, output-only selection, strict or
  non-strict resolution, and rejection of empty selections, duplicates,
  malformed paths, root selection, input capture, and disabled output capture.
- `resolve_modules`, `ResolvedModule`, `ModuleSelection`, and `ModuleRegistry`
  for deterministic path resolution in caller order, fully qualified module
  types, path-based module identity, unresolved-path tracking, and rejection of
  shared module instances selected through different paths.
- `TorchTensorMetadata`, `ModuleOutputMetadata`, `describe_tensor`, and
  `describe_module_output` for immutable JSON-compatible metadata read from
  tensor attributes without cloning, detaching, converting, or moving data.
- `HookLifecycle` with `created`, `registered`, `active`, `completed`, `failed`,
  and `cleaned_up` states; owned-handle tracking; per-module invocation counts;
  idempotent cleanup; partial-registration rollback; exception-safe context
  management; external-hook preservation; and process-wide rejection of
  overlapping lifecycles on the same module.
- Integration exceptions: `PyTorchIntegrationError`, `PyTorchUnavailableError`,
  `InvalidModuleSelectionError`, `UnsupportedOutputError`,
  `CaptureLifecycleError`, and `CaptureRegistrationError`.
- Foundation tests for configuration, resolution, identity, metadata, lifecycle,
  ownership, partial registration, cleanup after exceptions, autograd
  preservation, tensor-reference retention, and a manual
  `ExecutionSession`/`tt.validate()` bridge.
- `benchmarks/capture_foundation.py` and recorded results for inert-hook
  overhead, registration, cleanup, and post-cleanup reference retention.
- `docs/execution_capture.md`, the contract for the implemented foundation and
  its explicit limitations.

### Changed

- `tensortrail.reporting` re-exports `report_from_dict`.
- `require_torch()` validates `torch.__version__` against `MIN_TORCH_VERSION`
  (`2.0`), rejecting unsupported or unparseable versions with
  `PyTorchIntegrationError`.
- `ModuleRegistry.__init__()` rejects duplicate module instances selected
  through different paths even when constructed directly.
- `HookLifecycle.__exit__()` falls back to the exception class name when an
  exception has an empty or whitespace-only message so it cannot mask the
  original exception.
- Package, native crate, and lockfile versions are now `0.3.0`.
- Architecture and development documentation describe the integration boundary,
  optional dependency, test isolation, and foundation benchmark.
- README distinguishes the 0.3.0 source foundation from the published 0.2.0
  release and does not advertise capture.

### Not included

- `tt.capture` or any public capture function; tensor payload capture.
- Module-input capture, recursive or structured output capture, gradient
  capture, graph tracing, Torch FX, and model patching.
- Repeated-invocation identity, shared-instance selection, capture limits, and
  `CaptureLimitExceededError`.
- Automatic checkpoint registration or PyTorch artifact persistence.
- GPU instrumentation, distributed execution, and new Rust kernels.
- Thread-safety or concurrent-capture guarantees.

### Verification

- Rust: `cargo fmt --check` passes, Clippy with `-D warnings` passes, and 57
  tests pass with `--release --all-features` on Windows.
- Python: Ruff passes; strict mypy passes on 37 source files; the full suite
  reports **455 passed, 2 skipped** on Windows with CPython 3.13.5 and torch
  2.9.1+cpu installed.
- Regression coverage added for empty exception-message handling, missing
  PyTorch and minimum-version validation, duplicate module instances passed to
  `ModuleRegistry`, illegal lifecycle transitions, model-state/parameter/grad
  preservation and post-cleanup equivalence, and `tensortrail.reporting.report_from_dict`.
- The rebuilt native extension reports `0.3.0` and matches the Python version.
- Foundation benchmark medians on Windows 11, CPython 3.13.5, torch 2.9.1+cpu,
  one thread: baseline forward 68.85 µs, three inert hooks 74.05 µs (5.20 µs
  overhead), registration 32.65 µs, cleanup 12.55 µs, no output reference
  retained after cleanup.
- `maturin build --release --sdist` produces the `0.3.0` wheel and sdist. The
  wheel contains the integration modules, native extension, `py.typed`, license,
  and SBOM; the sdist contains the Rust crate, Python package, tests, and
  documentation.
- Clean virtual-environment installs of both the wheel and the sdist import
  `tensortrail.integrations.pytorch` without torch installed, report version
  `0.3.0` from Python and the native extension, reject `require_torch()` with an
  actionable error, run native `tt.compare()`, and pass a persisted-compatible
  `tt.validate()` smoke check.
- `twine check` passed for the initial `9425ba6` build and in the GitHub
  Actions `v0.3.0` release workflow (`run 50955688335`); `twine` was not
  installed in the local verification environment.
- The `v0.3.0` release workflow built and validated the Linux wheel and sdist,
  passed the native smoke test, and uploaded both to PyPI.
- A clean `pip install tensortrail==0.3.0` from PyPI built the native extension
  and passed native comparison, `report_from_dict`, lazy PyTorch import checks
  without `torch`, and persisted execution validation.

### Known limitations

- The hooks are inert. They count invocations and exercise lifecycle and
  ownership only; they do not read or retain tensor inputs or outputs.
- Module identity is the resolved dotted path. Invocation identity and stable
  cross-execution matching do not exist yet.
- Shared module instances selected through multiple paths are rejected rather
  than assigned ambiguous identities.
- Structured or non-tensor outputs are rejected.
- `ExecutionSession` integration is manual; no checkpoint or session lifecycle is
  automated.
- Metadata describes any tensor it is given but does not expand comparison or
  persistence support for unsupported dtypes and layouts.
- Concurrent lifecycle state mutation is not thread-safe; overlapping lifecycles
  on the same module are rejected.

## [0.2.0] - 2026-11-13

Published to PyPI on 2026-11-13 from the `v0.2.0` tag through the release-triggered
OIDC workflow. The uploaded artifacts are a CPython 3.13
`manylinux_2_34_x86_64` wheel and an sdist.

Execution-aware inference validation is added on top of the 0.1.0 numerical
engine. The comparison engine itself is unchanged, and every checkpoint pair is
still evaluated by `tt.compare()`.

### Added

- `ExecutionMetadata` for immutable execution provenance: model identity and
  version, framework, precision, device, input/dataset identifiers, timestamps,
  and JSON-compatible configuration/custom metadata.
- `TensorCheckpoint` for tensor metadata separate from payloads, plus
  metadata-only description of NumPy and CPU PyTorch tensors without conversion.
- `CheckpointRegistry` with unique IDs, names, and indices; deterministic
  iteration by execution order; structured lookup errors.
- `ExecutionSession` with explicit `created -> recording -> completed` and
  `created/recording -> failed` lifecycles, payload access by checkpoint ID, and
  no implicit tensor copies or accelerator transfers.
- `ValidationPolicy`, reusing `ComparisonConfig` for metrics, tolerances,
  epsilon, backend, and dtype normalization policy. It adds checkpoint
  selection, required-checkpoint handling, shape/dtype failure policy, and
  `all`/`any` aggregation.
- `align_checkpoints()` and `CheckpointAlignment` with explicit ID/name
  mappings, unique-name matching, metadata mismatch reporting, and structured
  missing-reference/missing-candidate entries. Position is never an alignment
  rule.
- `tt.validate()` and `ValidationResult` with per-checkpoint outcomes
  (`passed`, `failed`, `missing_reference`, `missing_candidate`,
  `shape_mismatch`, `dtype_mismatch`, `unsupported_dtype`, `invalid_tensor`,
  `backend_error`), overall `passed`/`failed`/`incomplete` status, derived
  counts, highest observed deviation, and a text summary.
- `FilesystemStorage` and the `ExecutionStorage` protocol for local execution
  and validation artifacts. Artifacts use versioned manifests, SHA-256
  checksums, safe path segments, atomic directory publication, and
  `np.load(..., allow_pickle=False)`.
- Validation JSON serialization/reload (`ValidationResult.save/load/to_dict/
  to_json/from_dict`) with strict schema checks and non-finite sentinels.
- `report_from_dict()` for reloading comparison reports embedded in validation
  artifacts.
- New exceptions: `ExecutionStateError`, `CheckpointError`,
  `CheckpointNotFoundError`, `AlignmentError`, `ArtifactError`, and
  `ArtifactIntegrityError`.
- `docs/execution_model.md`, the public contract for lifecycle, alignment,
  status semantics, persistence, errors, compatibility, and limitations.
- Tests for metadata, checkpoints, registries, sessions, persistence and
  tamper detection, policy, alignment, validation engine, reporting, an
  end-to-end persisted workflow, and optional PyTorch payloads.

### Changed

- The package version is now `0.2.0`; the native extension reports the same
  version and the Python loader continues to reject a mismatch.
- Validation requires completed sessions and rejects partial explicit
  alignments unless a checkpoint selection is configured.
- `CheckpointValidationResult` rejects outcomes that disagree with the status of
  their attached comparison report.
- The public namespace exports the execution/validation types alongside the
  complete 0.1.0 API.

### Verification

- Rust: `cargo fmt --check`, Clippy with `-D warnings`, and 57 tests pass.
- Python: Ruff passes; strict mypy passes on 29 source files; the full suite
  reports **399 passed, 2 skipped** on Windows with CPython 3.13 and torch
  installed.
- `maturin build --release --sdist` produces `0.2.0` wheel and sdist artifacts;
  both install into clean virtual environments, and the installed package runs
  native comparison and persisted validation.
- The built extension reports version `0.2.0`.
- The `v0.2.0` release workflow built and validated the Linux wheel and sdist,
  passed the native smoke test, and uploaded both to PyPI.
- A clean `pip install tensortrail==0.2.0` from PyPI built the native extension
  and ran native comparison plus persisted execution validation.
- Hosted CI passed on the publication follow-up commit `a1e1ff1` (16 of 16
  jobs, including the Linux, Windows, and macOS matrices).

### Known limitations

- Activation capture is manual; there are no framework hooks, graph tracing, or
  model-patching APIs.
- In-memory validation accepts CPU PyTorch tensors, but artifact persistence
  requires an explicitly converted NumPy payload. PyTorch payloads are rejected
  for persistence rather than transferred or converted implicitly.
- Checkpoint names must be unique within a session; repeated stage/name pairs
  must be distinguished by the caller.
- Only local filesystem persistence is implemented; cloud/object storage is not.
- Alignment matches names or explicit mappings; it does not infer graph
  topology or compare by list position.
- The result reports per-checkpoint measurements and the largest observed
  deviation. It does not claim to identify the internal operation that caused a
  difference.
- GPU, distributed execution, explicit SIMD, complex, quantized, sparse, and
  masked-array support remain out of scope.

## [0.1.0] - 2026-10-31

Initial alpha release. The numerical core, Python package, reports, tests, and
benchmarks described below are implemented and verified on the documented
development platform. Explicit SIMD, GPU execution, and activation capture are
not included; see [Scope and non-goals](README.md#scope-and-non-goals).

### Added

- Rust numerical engine with fused MAE, MSE, RMSE, relative error, cosine
  similarity, maximum absolute error, tolerance mismatch counts, non-finite
  counts, and optional Welford statistics.
- Deterministic Rayon chunk reduction with fixed chunk boundaries, ordered
  partial merges, cached thread pools, and a sequential path.
- PyO3/numpy bindings exposed as the optional `tensortrail._core` extension, with
  lazy loading, a native/Python version check, and explicit `BackendError` when
  the extension is unavailable.
- NumPy reference backend implementing the same numerical and tolerance policy,
  used as a parity oracle.
- Public Python API: `tt.compare`, `tt.mae`, `tt.mse`, `tt.rmse`,
  `tt.relative_error`, `tt.cosine_similarity`, `tt.statistics`,
  `tt.is_native_available`, `tt.available_backends`, and `tt.native_info`.
- Typed, immutable report objects with metrics, counts, tolerances, tensor
  provenance, conversion notes, execution metadata, and schema version `1.0`.
- Human-readable `report.summary()`, strict JSON serialization with non-finite
  sentinels, self-contained HTML reports, and atomic report writes.
- Explicit input normalization for float16/bfloat16, integers, bools, mixed
  dtypes, non-contiguous and negative-stride arrays, unaligned buffers, and
  non-native byte order. Complex, object, string, datetime, masked, and extended
  precision arrays are rejected with actionable errors.
- Optional CPU PyTorch input support with lazy import, explicit conversion notes,
  autograd detachment, and rejection of CUDA, MPS, meta, quantized, sparse, and
  complex tensors.
- Test suite covering hand-calculated values, NumPy/Rust parity, parallel
  determinism, chunk tails, dtype and layout handling, configuration validation,
  report serialization and escaping, import isolation, missing-extension
  behavior, and an end-to-end workflow.
- End-to-end Python benchmarks and Criterion kernel benchmarks, with raw results
  and methodology recorded in `benchmarks/results/` and
  [docs/benchmarking.md](docs/benchmarking.md).
- Documentation for architecture, numerical policy, development, benchmarking,
  contribution, and release verification.
- GitHub Actions CI for Rust checks, Python lint/type checks, a Python/OS test
  matrix, and wheel/sdist packaging smoke tests.
- Apache-2.0 license, `py.typed`, Maturin build configuration, wheel and sdist
  build support.
- Separate OIDC-based GitHub Actions publishing workflow for TestPyPI and PyPI,
  with version/tag checks, a build-only validation path, and wheel smoke testing
  before upload.

### Known limitations

- No GPU, CUDA, MPS, multi-device, or distributed execution.
- No activation capture, hooks, graph tracing, or model patching.
- No explicit SIMD intrinsics or runtime CPU feature dispatch. The native build
  reports `simd: "scalar"`.
- No complex-valued, quantized, sparse, or masked-array support.
- Non-finite values are excluded from metric sums and statistics rather than
  propagated; non-finite pattern differences still fail the comparison.
- Metrics over empty or entirely non-finite comparisons are `None`, not zero.
- Cross-backend results can differ in the last bits because summation orders
  differ; parity tests use justified tolerances.
- The 0.1.0 wheel targets CPython 3.13 on Linux x86_64; other platforms build
  from source. The package is published on PyPI.

[0.3.0]: https://github.com/leaderofARS/tensortrail/releases/tag/v0.3.0
[0.2.0]: https://github.com/leaderofARS/tensortrail/releases/tag/v0.2.0
[0.1.0]: https://github.com/leaderofARS/tensortrail/releases/tag/v0.1.0
