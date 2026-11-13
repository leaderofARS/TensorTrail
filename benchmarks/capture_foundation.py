"""Measure the PyTorch hook-lifecycle foundation.

This benchmark covers configuration resolution, hook registration, inert forward
hooks, cleanup, and tensor-reference retention. It does not measure tensor
capture because 0.3.0 does not implement payload capture.

Run from the repository root:

    python benchmarks/capture_foundation.py \\
        --json benchmarks/results/capture-foundation-windows.json
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import sys
import time
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from tensortrail.integrations.pytorch import (
    CaptureConfig,
    HookLifecycle,
    ModuleRegistry,
)

FORWARD_REPEATS = 300
REGISTRATION_REPEATS = 100


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(64, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 64),
        )
        self.classifier = torch.nn.Linear(64, 10)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(inputs))


def _median_microseconds(function: Callable[[], None], repeats: int) -> float:
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        function()
        samples.append((time.perf_counter_ns() - start) / 1_000.0)
    return statistics.median(samples)


def measure() -> dict[str, Any]:
    torch.set_num_threads(1)
    torch.manual_seed(20261113)
    model = _Model().eval()
    inputs = torch.randn(8, 64)

    registry = ModuleRegistry.from_model(
        model,
        CaptureConfig(modules=["encoder.0", "encoder.2", "classifier"]),
    )

    with torch.no_grad():
        for _ in range(20):
            model(inputs)

        baseline = _median_microseconds(lambda: model(inputs), FORWARD_REPEATS)

        lifecycle = HookLifecycle(registry)
        lifecycle.register()
        try:
            with torch.no_grad():
                for _ in range(20):
                    model(inputs)
                hooked = _median_microseconds(lambda: model(inputs), FORWARD_REPEATS)
            invocation_counts = dict(lifecycle.invocation_counts)
        finally:
            lifecycle.complete()
            lifecycle.cleanup()

    registration_samples: list[float] = []
    cleanup_samples: list[float] = []
    for _ in range(REGISTRATION_REPEATS):
        current = HookLifecycle(registry)
        start = time.perf_counter_ns()
        current.register()
        registration_samples.append((time.perf_counter_ns() - start) / 1_000.0)
        start = time.perf_counter_ns()
        current.cleanup()
        cleanup_samples.append((time.perf_counter_ns() - start) / 1_000.0)

    retained: bool
    with torch.no_grad(), HookLifecycle(registry):
        output = model(inputs)
        reference = weakref.ref(output)
    del output
    gc.collect()
    retained = reference() is not None

    forward_overhead = hooked - baseline
    return {
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
        },
        "model": {
            "batch_size": 8,
            "input_features": 64,
            "selected_modules": list(registry.module_paths),
            "registered_hooks": len(registry),
        },
        "measurements_microseconds": {
            "forward_baseline_median": round(baseline, 3),
            "forward_with_hooks_median": round(hooked, 3),
            "forward_overhead_median": round(forward_overhead, 3),
            "hook_registration_median": round(statistics.median(registration_samples), 3),
            "hook_cleanup_median": round(statistics.median(cleanup_samples), 3),
        },
        "repeats": {
            "forward": FORWARD_REPEATS,
            "registration": REGISTRATION_REPEATS,
        },
        "invocation_counts": invocation_counts,
        "output_reference_retained_after_cleanup": retained,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=None, help="write results as JSON")
    arguments = parser.parse_args()

    document = measure()
    rendered = json.dumps(document, indent=2) + "\n"
    if arguments.json is not None:
        arguments.json.parent.mkdir(parents=True, exist_ok=True)
        arguments.json.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
