"""Event-driven heterogeneous-worker staleness simulator (W = 4 default)."""

from __future__ import annotations

import heapq
import math
from collections import deque
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch.nn as nn

from .fifo import (
    GradientPacket,
    ModelSnapshot,
    capture_model_snapshot,
    summarize_staleness,
)


VALID_DISTRIBUTIONS: tuple[str, ...] = ("lognormal", "gamma", "exponential")


def _default_speed_ratios(num_workers: int) -> tuple[float, ...]:
    if num_workers == 1:
        return (1.0,)
    if num_workers == 4:
        return (1.0, 0.85, 0.70, 0.55)
    return tuple(float(x) for x in np.linspace(1.0, 0.55, num_workers))


class EventDrivenSchedule:
    """Discrete-event asynchronous schedule for ``W`` heterogeneous logical workers.

    Each worker ``w`` runs concurrently in continuous simulated time with mean compute
    time ``base_compute_time / speed_ratios[w]`` (higher ``speed_ratios[w]`` = faster
    worker). By Little's Law / renewal theory, steady-state expected staleness converges
    to ``E[tau] ≈ W - 1`` with natural serial correlation across consecutive arrivals.
    ``speed_ratios`` and ``jitter_cv`` are configurable for calibration against empirical
    multi-GPU (e.g. Kaggle 2xT4) staleness histograms.
    """

    def __init__(
        self,
        num_workers: int = 4,
        speed_ratios: Optional[Sequence[float]] = None,
        jitter_cv: float = 0.25,
        base_compute_time: float = 1.0,
        distribution: str = "lognormal",
        seed: int = 42,
    ) -> None:
        if int(num_workers) < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        if float(jitter_cv) < 0.0:
            raise ValueError(f"jitter_cv must be >= 0.0, got {jitter_cv}")
        if float(base_compute_time) <= 0.0:
            raise ValueError(f"base_compute_time must be > 0.0, got {base_compute_time}")
        if distribution not in VALID_DISTRIBUTIONS:
            raise ValueError(
                f"Unknown distribution '{distribution}'. Expected one of {VALID_DISTRIBUTIONS}."
            )

        self.num_workers: int = int(num_workers)
        ratios = (
            _default_speed_ratios(self.num_workers)
            if speed_ratios is None
            else tuple(float(r) for r in speed_ratios)
        )
        if len(ratios) != self.num_workers:
            raise ValueError(
                f"len(speed_ratios) ({len(ratios)}) must equal num_workers ({self.num_workers})."
            )
        if any(r <= 0.0 or not math.isfinite(r) for r in ratios):
            raise ValueError(f"All speed_ratios must be finite and > 0, got {ratios}")

        self.speed_ratios: tuple[float, ...] = ratios
        self.jitter_cv: float = float(jitter_cv)
        self.base_compute_time: float = float(base_compute_time)
        self.distribution: str = distribution
        self.seed: int = int(seed)

        self.rng = np.random.default_rng(self.seed)
        self.current_time: float = 0.0
        self._event_heap: list[tuple[float, int, int, GradientPacket]] = []
        self._event_seq: int = 0
        self._idle_workers: deque[int] = deque(range(self.num_workers))
        self._snapshots: dict[int, ModelSnapshot] = {}
        self._applied_staleness: list[int] = []
        self._worker_staleness: dict[int, list[int]] = {w: [] for w in range(self.num_workers)}

    @property
    def is_async(self) -> bool:
        return self.num_workers > 1

    @property
    def num_queued(self) -> int:
        return len(self._event_heap)

    @property
    def num_snapshots(self) -> int:
        return len(self._snapshots)

    @property
    def applied_staleness(self) -> list[int]:
        return list(self._applied_staleness)

    def _sample_duration_with_rng(self, worker_id: int, rng: np.random.Generator) -> float:
        mean_t = self.base_compute_time / self.speed_ratios[worker_id]
        if self.distribution == "exponential":
            return float(rng.exponential(mean_t))
        if self.jitter_cv == 0.0:
            return float(mean_t)
        if self.distribution == "lognormal":
            sigma = math.sqrt(math.log(1.0 + self.jitter_cv * self.jitter_cv))
            mu = math.log(mean_t) - 0.5 * sigma * sigma
            return float(rng.lognormal(mu, sigma))
        # gamma
        shape = 1.0 / (self.jitter_cv * self.jitter_cv)
        scale = mean_t / shape
        return float(rng.gamma(shape, scale))

    def sample_compute_time(self, worker_id: int) -> float:
        """Sample a strictly positive compute duration for ``worker_id``."""
        if not (0 <= worker_id < self.num_workers):
            raise ValueError(f"worker_id {worker_id} out of range [0, {self.num_workers - 1}]")
        return self._sample_duration_with_rng(worker_id, self.rng)

    def next_worker_id(self) -> int:
        """Pop the next idle worker ID ready to pull a snapshot and compute a gradient."""
        if not self._idle_workers:
            raise RuntimeError("No idle workers available; pop or flush pending events first.")
        return self._idle_workers.popleft()

    def _prune_snapshots(self) -> None:
        if not self._snapshots or not self._event_heap:
            return
        min_active_ver = min(item[3].snapshot_version for item in self._event_heap)
        obsolete = [ver for ver in self._snapshots if ver < min_active_ver]
        for ver in obsolete:
            del self._snapshots[ver]

    def record_snapshot(
        self,
        model_or_snapshot: Union[nn.Module, ModelSnapshot],
        version: Optional[int] = None,
    ) -> ModelSnapshot:
        """Record a model snapshot by version and prune versions no longer in flight."""
        if isinstance(model_or_snapshot, ModelSnapshot):
            snapshot = model_or_snapshot
        else:
            if version is None:
                raise ValueError("version must be provided when recording from an nn.Module.")
            snapshot = capture_model_snapshot(model_or_snapshot, version=version)

        self._snapshots[snapshot.version] = snapshot
        self._prune_snapshots()
        return snapshot

    def get_snapshot(self, version: int) -> Optional[ModelSnapshot]:
        return self._snapshots.get(int(version))

    def submit(self, packet: GradientPacket) -> Optional[GradientPacket]:
        """Schedule a worker's packet completion and pop the earliest arrival when all W workers are active."""
        dt = self.sample_compute_time(packet.worker_id)
        finish_time = self.current_time + dt
        packet.arrival_time = finish_time
        heapq.heappush(self._event_heap, (finish_time, self._event_seq, packet.worker_id, packet))
        self._event_seq += 1

        if len(self._event_heap) < self.num_workers:
            return None

        ready_time, _, ready_worker, ready_pkt = heapq.heappop(self._event_heap)
        self.current_time = ready_time
        self._idle_workers.append(ready_worker)
        self._prune_snapshots()
        return ready_pkt

    def flush(self) -> list[GradientPacket]:
        """Drain remaining in-flight packets in ascending simulated arrival-time order."""
        drained: list[GradientPacket] = []
        while self._event_heap:
            ready_time, _, ready_worker, ready_pkt = heapq.heappop(self._event_heap)
            self.current_time = ready_time
            self._idle_workers.append(ready_worker)
            drained.append(ready_pkt)
        self._prune_snapshots()
        return drained

    def record_applied(self, staleness: int, worker_id: Optional[int] = None) -> None:
        """Record applied packet staleness globally and per worker."""
        tau_val = int(staleness)
        self._applied_staleness.append(tau_val)
        if worker_id is not None and worker_id in self._worker_staleness:
            self._worker_staleness[worker_id].append(tau_val)

    def stats(self) -> dict[str, Any]:
        """Return summary statistics (mean, std, max, histogram, lag-1 autocorr, per-worker mean)."""
        summary = summarize_staleness(self._applied_staleness)
        summary["num_workers"] = self.num_workers
        summary["speed_ratios"] = list(self.speed_ratios)
        summary["expected_staleness"] = float(self.num_workers - 1)
        summary["per_worker_mean"] = {
            w: (float(np.mean(vals)) if vals else 0.0)
            for w, vals in self._worker_staleness.items()
        }
        return summary

    def simulate_staleness_trace(
        self,
        num_steps: int,
        warmup_steps: int = 0,
        seed: Optional[int] = None,
    ) -> list[int]:
        """Run a lightweight pure-DES trace for fast histogram calibration without PyTorch."""
        if num_steps <= 0:
            return []
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")

        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        sim_time = 0.0
        server_version = 0
        seq = 0
        heap: list[tuple[float, int, int, int]] = []  # (finish_time, seq, worker_id, snap_ver)

        for w in range(self.num_workers):
            dt = self._sample_duration_with_rng(w, rng)
            heapq.heappush(heap, (sim_time + dt, seq, w, server_version))
            seq += 1

        trace: list[int] = []
        total_events = num_steps + warmup_steps
        for step_idx in range(total_events):
            finish_time, _, w_id, snap_ver = heapq.heappop(heap)
            sim_time = finish_time
            staleness = server_version - snap_ver
            if step_idx >= warmup_steps:
                trace.append(int(staleness))
            server_version += 1
            dt = self._sample_duration_with_rng(w_id, rng)
            heapq.heappush(heap, (sim_time + dt, seq, w_id, server_version))
            seq += 1

        return trace
