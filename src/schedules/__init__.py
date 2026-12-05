"""Staleness schedule simulators for controlled asynchronous training.

Includes:
- ``FixedDelayFIFOSchedule``: FIFO fixed-delay queue for ``tau in {0, 1, 2, 4, 8, 16}`` (``W = tau + 1``).
- ``EventDrivenSchedule``: Discrete-event heterogeneous-worker simulator (``W = 4`` default, ``E[tau] ≈ W - 1``).
"""

from .event_driven import EventDrivenSchedule, VALID_DISTRIBUTIONS
from .fifo import (
    ALLOWED_FIXED_TAUS,
    FixedDelayFIFOSchedule,
    GradientPacket,
    ModelSnapshot,
    capture_model_snapshot,
    summarize_staleness,
)

__all__ = [
    "ALLOWED_FIXED_TAUS",
    "VALID_DISTRIBUTIONS",
    "EventDrivenSchedule",
    "FixedDelayFIFOSchedule",
    "GradientPacket",
    "ModelSnapshot",
    "capture_model_snapshot",
    "summarize_staleness",
]
