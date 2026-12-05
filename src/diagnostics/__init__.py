"""Component-level staleness diagnostics (Phase 2).

Planned modules:
- Gradient alignment: cosine similarity (CS, Eq. 10) and relative gradient error (RGE, Eq. 11)
- Functional drift: layer-wise G2/G3 drift (Eq. 12) and G1 adjacency/propagation drift (DA/DP, Eqs. 13a-13b)
- Parameter displacement: group-level relative displacement (PD, Eq. 15) and Gap-Aware GAP (Eq. 16)
- One-step counterfactual validation-loss impact (delta_L_val, Eq. 14)
"""

__all__: list[str] = []
