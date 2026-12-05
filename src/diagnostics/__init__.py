"""Component-level staleness diagnostics (Eqs. 10-16) and stability metrics (Section IV-C)."""

from .hooks import CSV_FIELDNAMES, ComponentDiagnosticsHook, build_diagnostic_steps
from .stability import (
    compute_stability_metrics,
    is_diverged,
    sd10_val_mae,
    spike_count,
    updates_to_target,
)

__all__ = [
    "CSV_FIELDNAMES",
    "ComponentDiagnosticsHook",
    "build_diagnostic_steps",
    "compute_stability_metrics",
    "is_diverged",
    "sd10_val_mae",
    "spike_count",
    "updates_to_target",
]
