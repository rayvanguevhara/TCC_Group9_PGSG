"""Optimization stability and update-efficiency metrics (Section IV-C).

Pure functions operating on per-epoch validation MAE history and cumulative
server update counts:
- ``sd10_val_mae``: standard deviation of ``val_mae`` over the final 10 epochs.
- ``spike_count``: count of epochs ``e`` with ``val_mae[e] > 1.10 * median(val_mae[e-5:e])``.
- ``is_diverged``: True if any ``NaN/Inf`` occurs or ``final_val_mae > 2.0 * sync_baseline_val_mae``.
- ``updates_to_target``: minimum server updates to first reach ``val_mae <= 1.05 * sync_baseline_val_mae``.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np


def sd10_val_mae(
    val_mae_history: Sequence[float],
    window: int = 10,
    ddof: int = 1,
) -> float:
    """Compute standard deviation of ``val_mae`` over the final ``window`` (default 10) epochs."""
    if len(val_mae_history) == 0:
        raise ValueError("val_mae_history must not be empty.")
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")

    tail = np.asarray(val_mae_history[-window:], dtype=np.float64)
    if not np.all(np.isfinite(tail)):
        return float("nan")
    if tail.size <= ddof:
        return 0.0
    return float(np.std(tail, ddof=ddof))


def spike_count(
    val_mae_history: Sequence[float],
    window: int = 5,
    threshold_ratio: float = 1.10,
) -> int:
    """Count epochs ``e`` where ``val_mae[e] > threshold_ratio * median(val_mae[e - window : e])``."""
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    if threshold_ratio <= 0.0:
        raise ValueError(f"threshold_ratio must be positive, got {threshold_ratio}")

    arr = np.asarray(val_mae_history, dtype=np.float64)
    if arr.size <= window:
        return 0

    count = 0
    for e in range(window, arr.size):
        prev = arr[e - window : e]
        if not np.all(np.isfinite(prev)):
            continue
        cur = arr[e]
        if np.isnan(cur):
            continue
        med = float(np.median(prev))
        if cur > threshold_ratio * med:
            count += 1
    return count


def is_diverged(
    val_mae_history: Sequence[float],
    sync_baseline_val_mae: float,
    factor: float = 2.0,
) -> bool:
    """Return True if any ``NaN/Inf`` occurs or ``final_val_mae > factor * sync_baseline_val_mae``."""
    if len(val_mae_history) == 0:
        raise ValueError("val_mae_history must not be empty.")
    if sync_baseline_val_mae <= 0.0 or not np.isfinite(sync_baseline_val_mae):
        raise ValueError(
            f"sync_baseline_val_mae must be finite and > 0, got {sync_baseline_val_mae}"
        )

    arr = np.asarray(val_mae_history, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return True
    return bool(float(arr[-1]) > float(factor) * float(sync_baseline_val_mae))


def updates_to_target(
    val_mae_history: Sequence[float],
    server_updates: Sequence[int],
    sync_baseline_val_mae: float,
    tolerance_factor: float = 1.05,
) -> Optional[int]:
    """Return minimum server updates to first reach ``val_mae <= sync_baseline_val_mae * tolerance_factor``."""
    if len(val_mae_history) != len(server_updates):
        raise ValueError(
            f"Mismatched lengths: len(val_mae_history)={len(val_mae_history)} "
            f"vs len(server_updates)={len(server_updates)}"
        )
    if sync_baseline_val_mae <= 0.0 or not np.isfinite(sync_baseline_val_mae):
        raise ValueError(
            f"sync_baseline_val_mae must be finite and > 0, got {sync_baseline_val_mae}"
        )

    target = float(sync_baseline_val_mae) * float(tolerance_factor)
    candidates = [
        int(upd)
        for val, upd in zip(val_mae_history, server_updates)
        if np.isfinite(val) and float(val) <= target
    ]
    return min(candidates) if candidates else None


def compute_stability_metrics(
    val_mae_history: Sequence[float],
    server_updates: Sequence[int],
    sync_baseline_val_mae: float,
) -> dict[str, Any]:
    """Compute all 4 optimization stability and update-efficiency metrics (Section IV-C)."""
    return {
        "sd10_val_mae": sd10_val_mae(val_mae_history),
        "spike_count": spike_count(val_mae_history),
        "is_diverged": is_diverged(val_mae_history, sync_baseline_val_mae),
        "updates_to_target": updates_to_target(
            val_mae_history, server_updates, sync_baseline_val_mae
        ),
    }
