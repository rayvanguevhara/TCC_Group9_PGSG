"""Fixed-delay FIFO staleness schedule and shared snapshot/packet structures."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn


ALLOWED_FIXED_TAUS: tuple[int, ...] = (0, 1, 2, 4, 8, 16)


@dataclass
class ModelSnapshot:
    """Detached copy of trainable model parameters and BatchNorm running buffers."""

    version: int
    params: dict[str, torch.Tensor]
    bn_buffers: dict[str, dict[str, torch.Tensor]]


@dataclass
class GradientPacket:
    """Complete worker gradient packet submitted to the parameter server."""

    worker_id: int
    snapshot_version: int
    grads: dict[str, torch.Tensor]
    bn_stats: dict[str, tuple[torch.Tensor, torch.Tensor]]
    loss: Optional[float] = None
    snapshot_params: Optional[dict[str, torch.Tensor]] = None
    batch_x: Optional[torch.Tensor] = None
    batch_y: Optional[torch.Tensor] = None
    arrival_time: Optional[float] = None
    rng_state: Optional[dict[str, torch.Tensor]] = None


def capture_model_snapshot(model: nn.Module, version: int) -> ModelSnapshot:
    """Capture detached clones of all trainable parameters and BatchNorm2d buffers."""
    params: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            params[name] = param.detach().clone()

    bn_buffers: dict[str, dict[str, torch.Tensor]] = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            bufs: dict[str, torch.Tensor] = {}
            if module.running_mean is not None:
                bufs["running_mean"] = module.running_mean.detach().clone()
            if module.running_var is not None:
                bufs["running_var"] = module.running_var.detach().clone()
            if module.num_batches_tracked is not None:
                bufs["num_batches_tracked"] = module.num_batches_tracked.detach().clone()
            bn_buffers[name] = bufs

    return ModelSnapshot(version=int(version), params=params, bn_buffers=bn_buffers)


def summarize_staleness(values: Sequence[int]) -> dict[str, Any]:
    """Compute summary statistics, sorted histogram, and lag-1 autocorrelation."""
    arr = np.asarray(values, dtype=np.float64)
    count = int(arr.size)
    if count == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0,
            "max": 0,
            "histogram": {},
            "lag1_autocorr": 0.0,
        }

    unique_vals, counts = np.unique(arr.astype(np.int64), return_counts=True)
    histogram = {int(k): int(v) for k, v in zip(unique_vals.tolist(), counts.tolist())}

    lag1_autocorr = 0.0
    if count >= 2:
        x0 = arr[:-1]
        x1 = arr[1:]
        std0 = float(np.std(x0))
        std1 = float(np.std(x1))
        if std0 > 0.0 and std1 > 0.0:
            cov = float(np.mean((x0 - np.mean(x0)) * (x1 - np.mean(x1))))
            lag1_autocorr = cov / (std0 * std1)

    return {
        "count": count,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": int(np.min(arr)),
        "max": int(np.max(arr)),
        "histogram": histogram,
        "lag1_autocorr": float(lag1_autocorr),
    }


class FixedDelayFIFOSchedule:
    """Fixed-delay FIFO staleness schedule for ``tau in {0, 1, 2, 4, 8, 16}`` (``W = tau + 1``).

    Maintains a bounded snapshot ring buffer of up to ``tau + 1`` parameter + BN copies
    and a FIFO packet queue of up to ``tau`` packets. When ``tau == 0``, packets are
    returned immediately for application with ``staleness = 0``.
    """

    def __init__(
        self,
        tau: int,
        allowed_taus: Sequence[int] = ALLOWED_FIXED_TAUS,
    ) -> None:
        tau_int = int(tau)
        if tau_int not in allowed_taus:
            raise ValueError(
                f"Invalid fixed delay tau={tau_int}. Allowed values: {tuple(allowed_taus)}."
            )
        self.tau: int = tau_int
        self.num_workers: int = self.tau + 1
        self._snapshots: deque[ModelSnapshot] = deque(maxlen=self.tau + 1)
        self._packet_queue: deque[GradientPacket] = deque()
        self._worker_cursor: int = 0
        self._applied_staleness: list[int] = []

    @property
    def is_async(self) -> bool:
        return self.tau > 0

    @property
    def num_queued(self) -> int:
        return len(self._packet_queue)

    @property
    def num_snapshots(self) -> int:
        return len(self._snapshots)

    @property
    def applied_staleness(self) -> list[int]:
        return list(self._applied_staleness)

    def next_worker_id(self) -> int:
        """Return next logical worker ID in round-robin order over ``0 .. W - 1``."""
        worker_id = self._worker_cursor
        self._worker_cursor = (self._worker_cursor + 1) % self.num_workers
        return worker_id

    def record_snapshot(
        self,
        model_or_snapshot: Union[nn.Module, ModelSnapshot],
        version: Optional[int] = None,
    ) -> ModelSnapshot:
        """Store a parameter + BN snapshot in the bounded ``tau + 1`` ring buffer."""
        if isinstance(model_or_snapshot, ModelSnapshot):
            snapshot = model_or_snapshot
        else:
            if version is None:
                raise ValueError("version must be provided when recording from an nn.Module.")
            snapshot = capture_model_snapshot(model_or_snapshot, version=version)

        if self._snapshots and self._snapshots[-1].version == snapshot.version:
            self._snapshots[-1] = snapshot
        else:
            self._snapshots.append(snapshot)
        return snapshot

    def get_snapshot(self, version: int) -> Optional[ModelSnapshot]:
        """Look up a stored snapshot by version number."""
        for snap in self._snapshots:
            if snap.version == version:
                return snap
        return None

    def latest_snapshot(self) -> Optional[ModelSnapshot]:
        """Return the most recently recorded snapshot, or None if empty."""
        return self._snapshots[-1] if self._snapshots else None

    def submit(self, packet: GradientPacket) -> Optional[GradientPacket]:
        """Submit a worker gradient packet and return the oldest ready packet if queue is full.

        - If ``tau == 0``: returns ``packet`` immediately (queue stays length 0).
        - If ``len(queue) < tau``: enqueues ``packet`` and returns ``None``.
        - If ``len(queue) == tau``: pops oldest ready packet, enqueues ``packet``, and
          returns the ready packet (queue length never exceeds ``tau``).
        """
        if self.tau == 0:
            return packet

        if len(self._packet_queue) < self.tau:
            self._packet_queue.append(packet)
            return None

        ready = self._packet_queue.popleft()
        self._packet_queue.append(packet)
        return ready

    def flush(self) -> list[GradientPacket]:
        """Drain and return all remaining queued packets in FIFO order."""
        drained = list(self._packet_queue)
        self._packet_queue.clear()
        return drained

    def record_applied(self, staleness: int, worker_id: Optional[int] = None) -> None:
        """Record actual applied staleness ``v_s - v_{w,s}`` for summary statistics."""
        del worker_id
        self._applied_staleness.append(int(staleness))

    def stats(self) -> dict[str, Any]:
        """Return staleness summary statistics across all applied packets."""
        summary = summarize_staleness(self._applied_staleness)
        summary["tau"] = self.tau
        summary["num_workers"] = self.num_workers
        return summary
