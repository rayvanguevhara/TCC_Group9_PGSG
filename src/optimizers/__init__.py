"""Server-side asynchronous optimizers and staleness mitigation methods (Phase 2).

Planned modules:
- Server-side Adam (shared moments, bias correction with server step s + 1)
- PGSG-Adam (group-specific exponential gating h_k(tau) = exp(-lambda_k * tau))
- Globally staleness-scaled Adam, Adam-GA, inverse-age baseline, dynamic adjustment,
  and constant per-group multiplier ablations
"""

__all__: list[str] = []
