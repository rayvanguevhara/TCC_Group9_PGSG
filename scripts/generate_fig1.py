#!/usr/bin/env python3
"""Compact publication-quality IEEE Fig. 1 generator (300 DPI PNG + PDF) for 8-page paper.

Addresses all 5 reviewer requirements while targeting compact ~2.0 in height at 6.6 in width:
1. Closed training loop with explicit return arrow from (4) Parameter Server to (1) Worker Snapshot.
2. Internal Graph WaveNet functional decomposition (G1, G2, G3, C) and per-group gate eta * h_k(tau).
3. Explicit dashed diagnostic tap arrows into non-mutating Gradient Alignment (Eqs. 6-7),
   Functional/Param Drift (Eqs. 8-9, 11-12), and Counterfactual Loss Impact (Eq. 10).
4. Consistent colorblind-safe Okabe-Ito palette with explicit legend.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.lines import Line2D

ROOT_DIR = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT_DIR / "results" / "figures"

C_G1 = "#0072B2"
C_G2 = "#D55E00"
C_G3 = "#009E73"
C_CTRL = "#5F6368"
C_DIAG = "#475569"
C_LOOP_BG = "#F8FAFC"
C_DIAG_BG = "#F3F4F6"
C_BORDER = "#1F2937"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 7.6,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = "#FFFFFF",
    ec: str = C_BORDER,
    lw: float = 0.85,
    ls: str = "-",
    pad: float = 0.03,
    rounding: float = 0.11,
    zorder: int = 2,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#111827",
    lw: float = 1.05,
    ls: str = "-",
    zorder: int = 4,
    mutation: float = 8.5,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>",
        mutation_scale=mutation,
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def draw_ortho_dashed_arrow(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str = C_DIAG,
    lw: float = 0.85,
    zorder: int = 3,
    mutation: float = 7.5,
) -> None:
    if len(pts) >= 3:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=color, lw=lw, ls="--", zorder=zorder, solid_capstyle="butt")
    draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls="--", zorder=zorder, mutation=mutation)


def generate_fig1() -> None:
    setup_style()
    fig, ax = plt.subplots(figsize=(7.16, 2.25))
    ax.set_xlim(0.0, 16.4)
    ax.set_ylim(0.0, 5.15)
    ax.axis("off")

    legend_items = [
        Patch(facecolor=C_G1, edgecolor="none", label=r"$G_1$: Adaptive Adj."),
        Patch(facecolor=C_G2, edgecolor="none", label=r"$G_2$: Temporal TCN"),
        Patch(facecolor=C_G3, edgecolor="none", label=r"$G_3$: GCN MLP"),
        Patch(facecolor=C_CTRL, edgecolor="none", label=r"$C$: Control"),
        Line2D([0], [0], color=C_DIAG, lw=0.95, ls="--", label="Diagnostic tap (non-mutating)"),
    ]
    ax.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.01),
        ncol=5,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        fontsize=6.15,
        handlelength=1.3,
        handletextpad=0.32,
        columnspacing=0.85,
        borderpad=0.20,
    )

    # Top container (training loop) & bottom container (non-mutating diagnostics)
    draw_box(ax, 0.15, 2.38, 16.10, 2.26, fc=C_LOOP_BG, ec="#CBD5E1", lw=0.75, pad=0.02, zorder=0)
    draw_box(ax, 0.15, 0.08, 16.10, 1.68, fc=C_DIAG_BG, ec="#CBD5E1", lw=0.75, pad=0.02, zorder=0)

    ax.text(
        0.34,
        4.48,
        "Type-II Async Training Loop",
        ha="left",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color="#0F172A",
    )

    # --- Step (1) ---
    x1, y1, w1, h1 = 0.34, 2.52, 2.95, 1.38
    draw_box(ax, x1, y1, w1, h1, fc="#FFFFFF", ec=C_BORDER)
    ax.text(x1 + w1 / 2, y1 + h1 - 0.18, "(1) Worker Snapshot", ha="center", va="center", fontsize=6.7, fontweight="bold")
    ax.text(x1 + w1 / 2, y1 + 0.86, r"Snapshot $\theta^{(v_{w,s})}$ & BN", ha="center", va="center", fontsize=6.15)
    ax.text(x1 + w1 / 2, y1 + 0.52, r"Mini-batch $B_{w,s} = (X, Y)$", ha="center", va="center", fontsize=6.15)
    ax.text(x1 + w1 / 2, y1 + 0.19, r"$W$ workers ($w \in \{1,\dots,W\}$)", ha="center", va="center", fontsize=5.6, color="#475569")

    # --- Step (2) ---
    x2, y2, w2, h2 = 3.76, 2.46, 4.02, 1.50
    draw_box(ax, x2, y2, w2, h2, fc="#FFFFFF", ec=C_BORDER)
    ax.text(x2 + w2 / 2, y2 + h2 - 0.16, "(2) Local Compute (Graph WaveNet)", ha="center", va="center", fontsize=6.45, fontweight="bold")
    cw, ch = 1.78, 0.28
    cx_l, cx_r = x2 + 0.16, x2 + 2.08
    cy_hi, cy_lo = y2 + 0.88, y2 + 0.54
    for cx, cy, col, lbl in [
        (cx_l, cy_hi, C_G1, r"$G_1$: $A_{\mathrm{adp}}$ (Emb.)"),
        (cx_r, cy_hi, C_G2, r"$G_2$: Gated TCN"),
        (cx_l, cy_lo, C_G3, r"$G_3$: GCN MLP"),
        (cx_r, cy_lo, C_CTRL, r"$C$: IO / Skip / BN"),
    ]:
        draw_box(ax, cx, cy, cw, ch, fc=col, ec="none", pad=0.01, rounding=0.08, zorder=3)
        ax.text(cx + cw / 2, cy + ch / 2, lbl, ha="center", va="center", fontsize=5.75, color="white", fontweight="bold", zorder=4)
    ax.text(x2 + w2 / 2, y2 + 0.34, r"Train-mode BN + Dropout ($p=0.3$)", ha="center", va="center", fontsize=5.6, color="#475569")
    ax.text(x2 + w2 / 2, y2 + 0.14, r"Packet $g_{w,s} = \nabla \mathcal{L}(B_{w,s}; \theta^{(v_{w,s})})$", ha="center", va="center", fontsize=6.0)

    # --- Step (3) ---
    x3, y3, w3, h3 = 8.26, 2.52, 3.08, 1.38
    draw_box(ax, x3, y3, w3, h3, fc="#FFFFFF", ec=C_BORDER)
    ax.text(x3 + w3 / 2, y3 + h3 - 0.18, "(3) Async Delay Schedule", ha="center", va="center", fontsize=6.6, fontweight="bold")
    ax.text(x3 + w3 / 2, y3 + 0.86, r"FIFO: $\tau \in \{0,1,2,4,8,16\}$", ha="center", va="center", fontsize=6.0)
    ax.text(x3 + w3 / 2, y3 + 0.54, r"or Event-Driven ($W=4$)", ha="center", va="center", fontsize=5.95)
    ax.text(x3 + w3 / 2, y3 + 0.21, r"Staleness $\tau_{w,s} = s - v_{w,s}$", ha="center", va="center", fontsize=6.25, fontweight="bold")

    # --- Step (4) ---
    x4, y4, w4, h4 = 11.82, 2.46, 4.24, 1.50
    draw_box(ax, x4, y4, w4, h4, fc="#FFFFFF", ec=C_BORDER)
    ax.text(x4 + w4 / 2, y4 + h4 - 0.16, "(4) Parameter Server (Adam + Gate)", ha="center", va="center", fontsize=6.45, fontweight="bold")
    ax.text(x4 + w4 / 2, y4 + 1.12, r"Shared moments $(m_s, r_s)$, $t = s + 1$", ha="center", va="center", fontsize=5.95)
    gw, gh, gap = 0.92, 0.28, 0.08
    gx0, gy = x4 + 0.16, y4 + 0.69
    for idx, col, glbl in [
        (0, C_G1, r"$h_{G_1}(\tau)$"),
        (1, C_G2, r"$h_{G_2}(\tau)$"),
        (2, C_G3, r"$h_{G_3}(\tau)$"),
        (3, C_CTRL, r"$h_C=1$"),
    ]:
        gx = gx0 + idx * (gw + gap)
        draw_box(ax, gx, gy, gw, gh, fc=col, ec="none", pad=0.01, rounding=0.08, zorder=3)
        ax.text(gx + gw / 2, gy + gh / 2, glbl, ha="center", va="center", fontsize=5.75, color="white", fontweight="bold", zorder=4)
    ax.text(x4 + w4 / 2, y4 + 0.43, r"Step $\eta \cdot h_k(\tau_{w,s}) \cdot \hat{m}_{s,k} / (\sqrt{\hat{r}_{s,k}} + \epsilon)$", ha="center", va="center", fontsize=5.85)
    ax.text(x4 + w4 / 2, y4 + 0.16, r"Update $\theta^{(s)} \rightarrow \theta^{(s+1)}$; fold BN EMA", ha="center", va="center", fontsize=6.0, fontweight="bold")

    # Forward arrows
    draw_arrow(ax, (x1 + w1 + 0.05, 3.21), (x2 - 0.05, 3.21))
    draw_arrow(ax, (x2 + w2 + 0.05, 3.21), (x3 - 0.05, 3.21))
    draw_arrow(ax, (x3 + w3 + 0.05, 3.21), (x4 - 0.05, 3.21))

    # Closed loop return arrow (4) -> (1)
    y_ret = 4.18
    ret_x4, ret_x1 = x4 + w4 / 2, x1 + w1 / 2
    ax.plot([ret_x4, ret_x4, ret_x1], [y4 + h4 + 0.04, y_ret, y_ret], color="#0F172A", lw=1.1, zorder=4)
    draw_arrow(ax, (ret_x1, y_ret), (ret_x1, y1 + h1 + 0.05), color="#0F172A", lw=1.1, zorder=4)
    ax.text(
        (ret_x1 + ret_x4) / 2,
        y_ret + 0.03,
        r"Closed loop: next worker snapshot $\theta^{(v_{w,s})}$ & BN buffers from $\theta^{(s+1)}$",
        ha="center",
        va="bottom",
        fontsize=6.05,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.08", fc=C_LOOP_BG, ec="none"),
        zorder=5,
    )

    # Divider line + clear non-overlapping heading
    ax.plot([0.25, 16.15], [1.90, 1.90], color="#64748B", lw=0.85, ls="--", zorder=1)
    ax.text(0.38, 1.63, r"Non-Mutating Diagnostics ($N_{\mathrm{ev}}=200$)", ha="left", va="center", fontsize=5.9, fontweight="bold", color="#1E293B")

    # Three diagnostic boxes with updated equation numbers (6)-(12)
    dy, dh, dw = 0.23, 1.24, 4.86
    dx_a, dx_b, dx_c = 0.42, 5.77, 11.12

    draw_box(ax, dx_a, dy, dw, dh, fc="#FFFFFF", ec=C_DIAG, lw=0.85, ls="--")
    ax.text(dx_a + dw / 2, dy + dh - 0.16, "A. Gradient Alignment (Eqs. 6–7)", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#0F172A")
    ax.text(dx_a + dw / 2, dy + 0.78, r"Recompute $g_k^{\mathrm{fresh}} = \nabla_{\theta_k}\mathcal{L}(B_{w,s}; \theta^{(s)})$", ha="center", va="center", fontsize=6.0)
    ax.text(dx_a + dw / 2, dy + 0.51, "(same mini-batch & saved RNG mask)", ha="center", va="center", fontsize=5.65, color="#475569")
    ax.text(dx_a + dw / 2, dy + 0.21, r"$CS_k(g_k^{\mathrm{stale}}, g_k^{\mathrm{fresh}}),\quad RGE_k$", ha="center", va="center", fontsize=6.3, fontweight="bold")

    draw_box(ax, dx_b, dy, dw, dh, fc="#FFFFFF", ec=C_DIAG, lw=0.85, ls="--")
    ax.text(dx_b + dw / 2, dy + dh - 0.16, "B. Functional & Param. Drift (Eqs. 8–9, 11–12)", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#0F172A")
    ax.text(dx_b + dw / 2, dy + 0.78, r"Fixed probe batch $X_{\mathrm{probe}}$ ($n_{\mathrm{probe}} = 64$)", ha="center", va="center", fontsize=6.0)
    ax.text(dx_b + dw / 2, dy + 0.51, r"Compare snapshot $\theta^{(v_{w,s})}$ vs. current $\theta^{(s)}$", ha="center", va="center", fontsize=5.65, color="#475569")
    ax.text(dx_b + dw / 2, dy + 0.21, r"$FD_k$ ($D_A, D_P$, layerwise),  $PD_k$,  $GAP_k$", ha="center", va="center", fontsize=6.1, fontweight="bold")

    draw_box(ax, dx_c, dy, dw, dh, fc="#FFFFFF", ec=C_DIAG, lw=0.85, ls="--")
    ax.text(dx_c + dw / 2, dy + dh - 0.16, "C. Counterfactual Loss Impact (Eq. 10)", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#0F172A")
    ax.text(dx_c + dw / 2, dy + 0.78, r"1-step Adam copy: $g_k^{\mathrm{stale}}$ vs. $g_k^{\mathrm{fresh}}$", ha="center", va="center", fontsize=6.0)
    ax.text(dx_c + dw / 2, dy + 0.51, r"Eval. on fixed val subset ($V = 1,024$)", ha="center", va="center", fontsize=5.65, color="#475569")
    ax.text(dx_c + dw / 2, dy + 0.21, r"$\Delta \mathcal{L}_k^{\mathrm{val}} = \mathcal{L}_{\mathrm{val}}(\theta_{k,+}^{\mathrm{stale}}) - \mathcal{L}_{\mathrm{val}}(\theta_{k,+}^{\mathrm{fresh}})$", ha="center", va="center", fontsize=6.05, fontweight="bold")

    # Dashed orthogonal taps (cleanly routed)
    x_s1 = x1 + w1 * 0.55
    draw_ortho_dashed_arrow(ax, [(x_s1, y1 - 0.04), (x_s1, 2.04), (dx_b + 0.70, 2.04), (dx_b + 0.70, dy + dh + 0.04)])
    ax.text(x_s1 + 0.14, 2.17, r"$\theta^{(v_{w,s})}$", ha="left", va="center", fontsize=5.65, color=C_DIAG, bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none"))

    x_s2 = x2 + w2 * 0.25
    draw_ortho_dashed_arrow(ax, [(x_s2, y2 - 0.04), (x_s2, 2.18), (4.78, 2.18), (4.78, dy + dh + 0.04)])
    ax.text(x_s2 + 0.12, 2.30, r"$g_k^{\mathrm{stale}}, B_{w,s}$", ha="left", va="center", fontsize=5.65, color=C_DIAG, bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none"))

    x_s4 = x4 + w4 * 0.45
    ax.plot([x_s4, x_s4], [y4 - 0.04, 2.17], color=C_DIAG, lw=0.85, ls="--", zorder=3)
    ax.text(x_s4 + 0.14, 2.29, r"$\theta^{(s)}, (m_s, r_s)$", ha="left", va="center", fontsize=5.65, color=C_DIAG, bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none"))
    draw_ortho_dashed_arrow(ax, [(x_s4, 2.17), (dx_c + 3.00, 2.17), (dx_c + 3.00, dy + dh + 0.04)])
    draw_ortho_dashed_arrow(ax, [(x_s4, 2.17), (dx_b + 4.10, 2.17), (dx_b + 4.10, dy + dh + 0.04)])
    draw_ortho_dashed_arrow(ax, [(dx_b + 4.10, 2.17), (5.12, 2.17), (5.12, dy + dh + 0.04)])

    x_s3 = x3 + w3 * 0.65
    draw_ortho_dashed_arrow(ax, [(x_s3, y3 - 0.04), (x_s3, 2.02), (dx_c + 1.05, 2.02), (dx_c + 1.05, dy + dh + 0.04)])
    ax.text(11.35, 1.94, r"$g_k^{\mathrm{stale}}$", ha="center", va="center", fontsize=5.6, color=C_DIAG, bbox=dict(boxstyle="round,pad=0.03", fc="white", ec="none"), zorder=5)

    ax.plot([dx_a + dw * 0.50, dx_a + dw * 0.50, dx_c + dw * 0.50], [dy - 0.03, 0.13, 0.13], color=C_DIAG, lw=0.85, ls="--", zorder=3)
    draw_arrow(ax, (dx_c + dw * 0.50, 0.13), (dx_c + dw * 0.50, dy - 0.03), color=C_DIAG, lw=0.85, ls="--", zorder=4, mutation=7.5)
    ax.text((dx_a + dx_c + dw) / 2, 0.13, r"$g_k^{\mathrm{fresh}}$", ha="center", va="center", fontsize=5.65, color=C_DIAG, bbox=dict(boxstyle="round,pad=0.04", fc=C_DIAG_BG, ec="none"), zorder=5)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES_DIR / f"fig1_framework_overview.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("Generated compact fig1_framework_overview.{png,pdf}")


def main() -> int:
    global FIGURES_DIR
    p = argparse.ArgumentParser(description="Generate IEEE Fig. 1 framework diagram.")
    p.add_argument("--figures-dir", type=Path, default=FIGURES_DIR, help="Output directory for Fig. 1 (default: results/figures)")
    args = p.parse_args()
    FIGURES_DIR = args.figures_dir.resolve()
    generate_fig1()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
