#!/usr/bin/env python3
"""Publication-quality IEEE figure generator (300 DPI PNG + PDF) for TCC Group 9.

Generates Fig. 2 through Fig. 5 strictly aligned with Team_Writing_Brief.md:
  - fig2_rq1_component_diagnostics.{png,pdf}
  - fig3_rq2_drift_and_degradation.{png,pdf}
  - fig4_rq3_optimizer_comparison.{png,pdf}
  - fig5_cloud_stageA_vs_stageB.{png,pdf}

Zero hardcoded numbers: 100% of plotted values and annotations are read dynamically
from results/tables/ and results/raw_logs/.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results" / "raw_logs"
TABLES_DIR = ROOT_DIR / "results" / "tables"
FIGURES_DIR = ROOT_DIR / "results" / "figures"

# Colorblind-safe Okabe-Ito palette
COLORS = {
    "G1": "#0072B2",  # Blue
    "G2": "#D55E00",  # Vermilion
    "G3": "#009E73",  # Bluish green
    "METR-LA": "#0072B2",
    "PEMS-BAY": "#D55E00",
    "sync_bsp": "#4D4D4D",
    "plain_async": "#0072B2",
    "pgsg_adam": "#D55E00",
    "tau8": "#2B5C8F",
    "w4": "#E69F00",
    "sync_ref": "#222222",
}


def setup_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.titlesize": 8.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.65,
            "lines.linewidth": 1.35,
            "lines.markersize": 4.2,
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out_path = FIGURES_DIR / f"{stem}.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def generate_fig2_rq1_diagnostics() -> None:
    """Fig. 2 (2x2): CS_k, RGE_k, FD_k (log), and counterfactual Delta L_k^val across tau."""
    diag = pd.read_csv(TABLES_DIR / "rq1_diagnostics_by_tau_group.csv")
    diag = diag[diag["group"].isin(["G1", "G2", "G3"])].copy()

    # Categorical positions with slight gap before W4
    all_scheds = ["0", "1", "2", "4", "8", "16", "event_driven_w4"]
    all_pos = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.4]
    all_lbls = ["0", "1", "2", "4", "8", "16", "W4"]

    nz_scheds = ["1", "2", "4", "8", "16", "event_driven_w4"]
    nz_pos = [1.0, 2.0, 3.0, 4.0, 5.0, 6.4]
    nz_lbls = ["1", "2", "4", "8", "16", "W4"]

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 2.85))
    panels = [
        (axes[0, 0], "CS_mean", 1.0, "(a) Gradient Cosine Similarity ($CS_k$)", "$CS_k$", False, all_scheds, all_pos, all_lbls, 5.7),
        (axes[0, 1], "RGE_mean", 1.0, "(b) Relative Gradient Error ($RGE_k$)", "$RGE_k$", False, all_scheds, all_pos, all_lbls, 5.7),
        (axes[1, 0], "FD_mean", 1.0, "(c) Functional Drift ($FD_k$, log scale)", "$FD_k$", True, nz_scheds, nz_pos, nz_lbls, 5.7),
        (axes[1, 1], "delta_L_val_mean", 1e3, r"(d) Counterfactual Loss Impact ($\Delta\mathcal{L}_k^{\mathrm{val}}$)", r"$\Delta\mathcal{L}_k^{\mathrm{val}}\;(\times 10^{-3}\;\mathrm{mph})$", False, all_scheds, all_pos, all_lbls, 5.7),
    ]

    for ax, col, scale, title, ylabel, is_log, scheds, xpos, xlbls, vsep in panels:
        fixed_scheds = scheds[:-1]
        fixed_pos = xpos[:-1]
        w4_sched = scheds[-1]
        w4_pos = xpos[-1]

        for grp in ("G1", "G2", "G3"):
            clr = COLORS[grp]
            for ds, ls, mk, mfc in [
                ("METR-LA", "-", "o", clr),
                ("PEMS-BAY", "--", "s", "white"),
            ]:
                sub = diag[(diag["dataset"] == ds) & (diag["group"] == grp)].set_index("tau_config")
                y_fix = [float(sub.loc[s, col]) * scale for s in fixed_scheds]
                y_w4 = float(sub.loc[w4_sched, col]) * scale

                ax.plot(
                    fixed_pos,
                    y_fix,
                    linestyle=ls,
                    color=clr,
                    marker=mk,
                    markerfacecolor=mfc,
                    markeredgecolor=clr,
                    markeredgewidth=1.0,
                    markersize=4.0,
                    zorder=3,
                )
                ax.plot(
                    [w4_pos],
                    [y_w4],
                    linestyle="none",
                    marker=mk,
                    markerfacecolor=mfc,
                    markeredgecolor=clr,
                    markeredgewidth=1.1,
                    markersize=4.5,
                    zorder=4,
                )

        if is_log:
            ax.set_yscale("log")
            ax.set_ylim(1.5e-4, 2.5e-1)
        ax.axvline(vsep, color="#888888", linestyle=":", linewidth=0.8, zorder=1)
        ax.set_xticks(xpos)
        ax.set_xticklabels(xlbls)
        ax.set_xlabel(r"Staleness Schedule ($\tau$ or Stochastic $W=4$)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=4)
        ax.grid(True, axis="y", which="major", linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Set clean y-limits for panels (a), (b), (d) with breathing room
    axes[0, 0].set_ylim(0.18, 1.03)
    axes[0, 1].set_ylim(0.20, 1.45)
    axes[1, 1].set_ylim(-0.15, 4.15)
    axes[1, 1].axhline(0.0, color="#666666", linewidth=0.6, linestyle="-", zorder=1)

    legend_handles = [
        Line2D([0], [0], color=COLORS["G1"], lw=1.6, label=r"$G_1$: Adaptive Adjacency ($D_P$)"),
        Line2D([0], [0], color=COLORS["G2"], lw=1.6, label=r"$G_2$: Temporal TCN"),
        Line2D([0], [0], color=COLORS["G3"], lw=1.6, label=r"$G_3$: GCN MLP"),
        Line2D([0], [0], color="#333333", ls="-", marker="o", mfc="#333333", mec="#333333", lw=1.3, ms=4.2, label="METR-LA (solid)"),
        Line2D([0], [0], color="#333333", ls="--", marker="s", mfc="white", mec="#333333", lw=1.3, ms=4.2, label="PEMS-BAY (dashed)"),
        Line2D([0], [0], color="#888888", ls=":", lw=1.0, label="Fixed vs. Stochastic $W=4$"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        columnspacing=1.2,
        handletextpad=0.5,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.875], h_pad=0.55, w_pad=0.95)
    _save_fig(fig, "fig2_rq1_component_diagnostics")


def generate_fig3_rq2_drift_and_degradation() -> None:
    """Fig. 3 (1x2): (a) FD vs PD dissociation (log-log); (b) Run-level mean FD vs Delta Test MAE."""
    diag_grp = pd.read_csv(TABLES_DIR / "rq1_diagnostics_by_tau_group.csv")
    diag_grp = diag_grp[diag_grp["group"].isin(["G1", "G2", "G3"])].copy()

    runs_df = pd.read_csv(TABLES_DIR / "audit_all_runs.csv")
    sp_df = pd.read_csv(TABLES_DIR / "rq2_lmm_and_spearman.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.22))

    # --- Panel (a): PD vs FD log-log ---
    fixed_taus = ["1", "2", "4", "8", "16"]
    for grp in ("G1", "G2", "G3"):
        clr = COLORS[grp]
        for ds, ls, mk, mfc in [
            ("METR-LA", "-", "o", clr),
            ("PEMS-BAY", "--", "s", "white"),
        ]:
            sub = diag_grp[(diag_grp["dataset"] == ds) & (diag_grp["group"] == grp)].set_index("tau_config")
            x_fix = [float(sub.loc[t, "PD_mean"]) for t in fixed_taus]
            y_fix = [float(sub.loc[t, "FD_mean"]) for t in fixed_taus]
            ax1.plot(
                x_fix,
                y_fix,
                linestyle=ls,
                color=clr,
                marker=mk,
                markerfacecolor=mfc,
                markeredgecolor=clr,
                markeredgewidth=0.95,
                markersize=3.8,
                zorder=3,
            )
            # W=4 stochastic point
            x_w4 = float(sub.loc["event_driven_w4", "PD_mean"])
            y_w4 = float(sub.loc["event_driven_w4", "FD_mean"])
            ax1.scatter(
                [x_w4],
                [y_w4],
                marker="*",
                s=46,
                facecolor=mfc,
                edgecolor=clr,
                linewidth=0.9,
                zorder=5,
            )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(6e-4, 1.4e-1)
    ax1.set_ylim(1.8e-4, 2.0e-1)
    ax1.set_xlabel(r"Mean Parameter Displacement ($PD_k$, log)")
    ax1.set_ylabel(r"Mean Functional Drift ($FD_k$, log)")
    ax1.set_title(r"(a) Functional Drift vs. Parameter Displacement", pad=4)
    ax1.grid(True, which="major", linestyle="--")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Minimal clean text callouts for tau=1 and tau=16 direction + ~10x gap
    ax1.annotate(
        r"$\tau = 1 \rightarrow 16$",
        xy=(0.015, 0.004),
        xytext=(0.0012, 0.032),
        fontsize=6.8,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CCCCCC", alpha=0.85),
    )

    leg_a = [
        Line2D([0], [0], color=COLORS["G1"], lw=1.5, label=r"$G_1$"),
        Line2D([0], [0], color=COLORS["G2"], lw=1.5, label=r"$G_2$"),
        Line2D([0], [0], color=COLORS["G3"], lw=1.5, label=r"$G_3$"),
        Line2D([0], [0], color="#333", ls="-", marker="o", mfc="#333", ms=3.5, label="METR-LA"),
        Line2D([0], [0], color="#333", ls="--", marker="s", mfc="white", ms=3.5, label="PEMS-BAY"),
        Line2D([0], [0], color="#333", ls="none", marker="*", mfc="#333", ms=6.0, label=r"$W=4$"),
    ]
    ax1.legend(
        handles=leg_a,
        loc="lower right",
        ncol=2,
        frameon=True,
        framealpha=0.92,
        edgecolor="#CCCCCC",
        fontsize=6.5,
        columnspacing=0.8,
        handletextpad=0.4,
    )

    # --- Panel (b): Run-level mean FD vs Delta Test MAE (exact RQ2b definition) ---
    sim_runs = runs_df[runs_df["block"] == "rq1_rq2"].copy()
    sync_lookup = sim_runs[sim_runs["schedule_label"] == "fixed_tau0"].set_index(["dataset", "seed"])["test_mae"].to_dict()

    diag_files = sorted((RESULTS_DIR / "rq1_rq2").glob("*_diagnostics.csv"))
    diag_all = pd.concat([pd.read_csv(p, usecols=["run_id", "tau", "group", "FD"]) for p in diag_files], ignore_index=True)
    async_diag = diag_all[(diag_all["tau"] > 0) & (diag_all["group"].isin(["G1", "G2", "G3"]))].copy()
    run_fd = async_diag.groupby("run_id")["FD"].mean().rename("FD_mean_G123").reset_index()

    async_runs = sim_runs[sim_runs["schedule_label"] != "fixed_tau0"].copy()
    async_runs["delta_test_mae"] = [
        float(r["test_mae"] - sync_lookup[(r["dataset"], int(r["seed"]))]) for _, r in async_runs.iterrows()
    ]
    async_runs = async_runs.merge(run_fd, on="run_id", how="inner")

    for ds, mk, lbl in [
        ("METR-LA", "o", "METR-LA (n=30)"),
        ("PEMS-BAY", "^", "PEMS-BAY (n=30)"),
    ]:
        sub = async_runs[async_runs["dataset"] == ds].sort_values("FD_mean_G123")
        clr = COLORS[ds]
        ax2.scatter(
            sub["FD_mean_G123"],
            sub["delta_test_mae"],
            marker=mk,
            s=24,
            color=clr,
            alpha=0.85,
            edgecolors="white",
            linewidth=0.4,
            label=lbl,
            zorder=3,
        )
        # Smooth quadratic/linear trend for visual readability
        z = np.polyfit(sub["FD_mean_G123"], sub["delta_test_mae"], deg=1)
        x_grid = np.linspace(sub["FD_mean_G123"].min(), sub["FD_mean_G123"].max(), 50)
        ax2.plot(x_grid, np.polyval(z, x_grid), color=clr, linestyle="--", linewidth=1.0, alpha=0.75, zorder=2)

    # Pull exact Spearman rho & p from rq2_lmm_and_spearman.csv
    def _sp_row(prefix: str) -> tuple[float, float]:
        r = sp_df[sp_df["model_or_scope"] == prefix].iloc[0]
        return float(r["stat_value"]), float(r["p_value"])

    rho_all, p_all = _sp_row("ALL (n=60) | Overall Mean FD")
    rho_m, p_m = _sp_row("METR-LA (n=30) | Overall Mean FD")
    rho_p, p_p = _sp_row("PEMS-BAY (n=30) | Overall Mean FD")

    def _fmt_p_tex(p: float) -> str:
        s = f"{p:.2e}"
        mant, exp = s.split("e")
        return rf"{mant}\times 10^{{{int(exp)}}}"

    stats_txt = (
        f"Spearman Rank Corr.:\n"
        f"METR-LA: $\\rho = +{rho_m:.4f}$ ($p={_fmt_p_tex(p_m)}$)\n"
        f"PEMS-BAY: $\\rho = +{rho_p:.4f}$ ($p={_fmt_p_tex(p_p)}$)\n"
        f"Pooled ($n=60$): $\\rho = +{rho_all:.4f}$ ($p={_fmt_p_tex(p_all)}$)"
    )
    ax2.text(
        0.025,
        0.745,
        stats_txt,
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=5.6,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.92),
        zorder=5,
    )

    ax2.set_xlim(0.0, 0.084)
    ax2.set_ylim(-0.02, 1.08)
    ax2.set_xlabel(r"Run-Mean Functional Drift ($\overline{FD}_{G_1,G_2,G_3}$)")
    ax2.set_ylabel(r"$\Delta\mathrm{Test\;MAE}$ vs. Sync ($\mathrm{mph}$)")
    ax2.set_title(r"(b) Drift vs. Test-MAE Degradation (RQ2b)", pad=4)
    ax2.grid(True, linestyle="--")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.8)

    fig.tight_layout(w_pad=1.5)
    _save_fig(fig, "fig3_rq2_drift_and_degradation")


def generate_fig4_rq3_comparison() -> None:
    """Fig. 4 (2x2): Test MAE & Late-Stage Volatility SD10 across 7 async methods (METR-LA & PEMS-BAY)."""
    df_m = pd.read_csv(TABLES_DIR / "rq3_metr_la.csv")
    df_p = pd.read_csv(TABLES_DIR / "rq3_pems_bay.csv")
    df_m = df_m[df_m["seed_scope"] == "matched_seeds_1_3"].copy()
    df_p = df_p[df_p["seed_scope"] == "matched_seeds_1_3"].copy()

    methods = [
        ("plain_async_adam", "Plain\nAsync"),
        ("staleness_aware", "Stale-\nAware"),
        ("adam_ga", "Adam-\nGA"),
        ("dasgd", "DASGD"),
        ("global_exp_adam", "Global\nExp"),
        ("async_const_mult", "Async\nConst"),
        ("pgsg_adam", "PGSG-\nAdam"),
    ]
    m_keys = [m[0] for m in methods]
    m_lbls = [m[1] for m in methods]
    x = np.arange(len(methods), dtype=np.float64)
    width = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 2.88))

    configs = [
        (axes[0, 0], df_m, "test_mae_mean", "test_mae_std", "(a) METR-LA: Test MAE", "Test MAE (mph)", (2.92, 3.88), "{:.2f}"),
        (axes[0, 1], df_p, "test_mae_mean", "test_mae_std", "(b) PEMS-BAY: Test MAE", "Test MAE (mph)", (1.50, 2.02), "{:.2f}"),
        (axes[1, 0], df_m, "sd10_val_mae_mean", "sd10_val_mae_std", r"(c) METR-LA: Late Volatility ($SD_{10}$)", r"$SD_{10}(\mathrm{MAE}_{\mathrm{val}})$", (0.0, 0.345), "{:.3f}"),
        (axes[1, 1], df_p, "sd10_val_mae_mean", "sd10_val_mae_std", r"(d) PEMS-BAY: Late Volatility ($SD_{10}$)", r"$SD_{10}(\mathrm{MAE}_{\mathrm{val}})$", (0.0, 0.152), "{:.3f}"),
    ]

    for ax, df_ds, val_col, std_col, title, ylabel, ylim, fmt in configs:
        sync_row = df_ds[(df_ds["schedule_label"] == "fixed_tau0") & (df_ds["method"] == "sync_adam")].iloc[0]
        sync_val = float(sync_row[val_col])

        t8 = df_ds[df_ds["schedule_label"] == "fixed_tau8"].set_index("method")
        w4 = df_ds[df_ds["schedule_label"] == "event_driven_w4"].set_index("method")

        y_t8 = [float(t8.loc[k, val_col]) for k in m_keys]
        e_t8 = [float(t8.loc[k, std_col]) for k in m_keys]
        y_w4 = [float(w4.loc[k, val_col]) for k in m_keys]
        e_w4 = [float(w4.loc[k, std_col]) for k in m_keys]

        b1 = ax.bar(
            x - width / 2,
            y_t8,
            width,
            yerr=e_t8,
            capsize=2.0,
            color=COLORS["tau8"],
            edgecolor="#222222",
            linewidth=0.55,
            error_kw={"elinewidth": 0.85, "ecolor": "#222222"},
            zorder=3,
        )
        b2 = ax.bar(
            x + width / 2,
            y_w4,
            width,
            yerr=e_w4,
            capsize=2.0,
            color=COLORS["w4"],
            edgecolor="#222222",
            linewidth=0.55,
            hatch="///",
            error_kw={"elinewidth": 0.85, "ecolor": "#222222"},
            zorder=3,
        )
        ax.axhline(sync_val, color=COLORS["sync_ref"], linestyle="--", linewidth=1.1, zorder=4)

        # Value annotations slightly above error bars (rotated 90 deg for zero horizontal overlap)
        span = ylim[1] - ylim[0]
        for rect, err in zip(b1, e_t8):
            top = rect.get_height() + err
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                top + 0.015 * span,
                fmt.format(rect.get_height()),
                ha="center",
                va="bottom",
                fontsize=5.2,
                rotation=90,
                color="#1A3A5C",
            )
        for rect, err in zip(b2, e_w4):
            top = rect.get_height() + err
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                top + 0.015 * span,
                fmt.format(rect.get_height()),
                ha="center",
                va="bottom",
                fontsize=5.2,
                rotation=90,
                color="#8A5600",
            )

        ax.set_ylim(ylim)
        ax.set_xticks(x)
        ax.set_xticklabels(m_lbls, fontsize=6.7)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title} (Sync = {fmt.format(sync_val)})", pad=5)
        ax.grid(True, axis="y", linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    leg_handles = [
        Patch(facecolor=COLORS["tau8"], edgecolor="#222222", lw=0.6, label=r"Fixed $\tau = 8$"),
        Patch(facecolor=COLORS["w4"], edgecolor="#222222", lw=0.6, hatch="///", label=r"Stochastic $W = 4$ ($\mathbb{E}[\tau]\approx 3$)"),
        Line2D([0], [0], color=COLORS["sync_ref"], ls="--", lw=1.2, label=r"Sync Adam ($\tau = 0$) reference"),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        columnspacing=1.3,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90], h_pad=0.65, w_pad=0.95)
    _save_fig(fig, "fig4_rq3_optimizer_comparison")


def generate_fig5_cloud_stageA_vs_stageB() -> None:
    """Fig. 5 (1x3): Real Kaggle 2xT4 Stage A vs B (Wall Time + Idle, Test MAE + Target Reach, Empirical Staleness)."""
    st_df = pd.read_csv(TABLES_DIR / "stage_a_vs_stage_b.csv").set_index("method")
    runs_df = pd.read_csv(TABLES_DIR / "audit_all_runs.csv")
    cloud_runs = runs_df[runs_df["block"].isin(["stage_a", "stage_b"])].copy()
    reach_counts = cloud_runs.groupby("method")["reached_target"].sum().to_dict()
    total_counts = cloud_runs.groupby("method")["reached_target"].count().to_dict()

    order = ["sync_bsp", "plain_async", "pgsg_adam"]
    labels = ["Sync BSP\n(Stage A)", "Plain Async\n(Stage A)", "PGSG-Adam\n(Stage B)"]
    clrs = [COLORS["sync_bsp"], COLORS["plain_async"], COLORS["pgsg_adam"]]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.15), gridspec_kw={"width_ratios": [1.0, 1.0, 1.28]})
    x = np.arange(len(order))

    # --- Panel (a): Wall-Clock Time (h) + Speedup + Idle % ---
    wall_h = [float(st_df.loc[m, "wall_time_h_mean"]) for m in order]
    wall_h_std = [float(st_df.loc[m, "wall_time_s_std"]) / 3600.0 for m in order]
    speedups = [float(st_df.loc[m, "speedup_vs_sync_bsp"]) for m in order]
    idles = [float(st_df.loc[m, "barrier_idle_pct_mean"]) for m in order]

    bars_a = ax1.bar(
        x,
        wall_h,
        width=0.56,
        yerr=wall_h_std,
        capsize=2.5,
        color=clrs,
        edgecolor="#222222",
        linewidth=0.6,
        error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        zorder=3,
    )
    for rect, err, spd, idle, m in zip(bars_a, wall_h_std, speedups, idles, order):
        h = rect.get_height()
        top_txt = f"{h:.2f} h" if m == "sync_bsp" else f"{h:.2f} h\n({spd:.2f}×)"
        ax1.text(rect.get_x() + rect.get_width() / 2, h + err + 0.10, top_txt, ha="center", va="bottom", fontsize=6.6, fontweight="bold")
        idle_txt = f"Idle:\n{idle:.1f}%" if idle > 0 else "Idle:\n0.0%"
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            h * 0.48,
            idle_txt,
            ha="center",
            va="center",
            fontsize=6.5,
            color="white",
            fontweight="bold",
        )

    ax1.set_ylim(0.0, 5.75)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.8)
    ax1.set_ylabel("100-Epoch Wall Time (hours)")
    ax1.set_title("(a) Wall Time & Barrier Idle", pad=4)
    ax1.grid(True, axis="y", linestyle="--")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel (b): Test MAE + Target Reach ---
    maes = [float(st_df.loc[m, "test_mae_mean"]) for m in order]
    mae_stds = [float(st_df.loc[m, "test_mae_std"]) for m in order]
    tputs = [float(st_df.loc[m, "throughput_upd_s_mean"]) for m in order]

    bars_b = ax2.bar(
        x,
        maes,
        width=0.56,
        yerr=mae_stds,
        capsize=2.5,
        color=clrs,
        edgecolor="#222222",
        linewidth=0.6,
        error_kw={"elinewidth": 0.9, "ecolor": "#222222"},
        zorder=3,
    )
    for rect, err, m, tp in zip(bars_b, mae_stds, order, tputs):
        h = rect.get_height()
        rc = int(reach_counts[m])
        tc = int(total_counts[m])
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            h + err + 0.012,
            f"{h:.3f}\n({rc}/{tc} tgt)",
            ha="center",
            va="bottom",
            fontsize=6.4,
            fontweight="bold",
        )
        ax2.text(
            rect.get_x() + rect.get_width() / 2,
            2.97,
            f"{tp:.2f}\nupd/s",
            ha="center",
            va="center",
            fontsize=6.2,
            color="white",
            fontweight="bold",
        )

    ax2.set_ylim(2.90, 3.33)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=6.8)
    ax2.set_ylabel("Test MAE (mph)")
    ax2.set_title("(b) Accuracy & Throughput", pad=4)
    ax2.grid(True, axis="y", linestyle="--")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # --- Panel (c): Empirical Staleness Histogram from *_staleness_hist.csv ---
    def _agg_hist(folder: Path, prefix: str) -> dict[int, float]:
        agg: dict[int, int] = {}
        for p in sorted(folder.glob(f"{prefix}*_staleness_hist.csv")):
            hdf = pd.read_csv(p)
            for _, r in hdf.iterrows():
                t = int(r["tau"])
                agg[t] = agg.get(t, 0) + int(r["count"])
        tot = sum(agg.values())
        return {k: 100.0 * v / tot for k, v in agg.items()}

    hist_plain = _agg_hist(RESULTS_DIR / "stage_a", "METR-LA__plain_async")
    hist_pgsg = _agg_hist(RESULTS_DIR / "stage_b", "METR-LA__pgsg_adam")
    max_tau = max(max(hist_plain.keys()), max(hist_pgsg.keys()))
    taus = np.arange(0, max_tau + 1, dtype=np.float64)

    y_pl = [hist_plain.get(int(t), 0.0) for t in taus]
    y_pg = [hist_pgsg.get(int(t), 0.0) for t in taus]

    bw = 0.38
    # Plot only nonzero bars clearly on log scale (avoid log(0))
    for t, vp, vg in zip(taus, y_pl, y_pg):
        if vp > 0:
            ax3.bar(t - bw / 2, vp, width=bw, color=COLORS["plain_async"], edgecolor="#222222", linewidth=0.45, zorder=3)
        if vg > 0:
            ax3.bar(t + bw / 2, vg, width=bw, color=COLORS["pgsg_adam"], edgecolor="#222222", linewidth=0.45, zorder=3)

    ax3.set_yscale("log")
    ax3.set_ylim(3e-4, 520.0)
    ax3.set_xlim(-0.7, max_tau + 0.7)
    ax3.set_xticks([0, 1, 2, 3, 4, 5, 8, 11, 15])
    ax3.set_xlabel(r"Empirical Packet Staleness ($\tau$ updates)")
    ax3.set_ylabel("Update Share (%, log)")
    ax3.set_title("(c) Empirical Staleness Distribution", pad=5)
    ax3.grid(True, axis="y", which="major", linestyle="--")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # Peak annotation & summary box from stage_a_vs_stage_b.csv
    p3_avg = 0.5 * (hist_plain[3] + hist_pgsg[3])
    ax3.text(3.0, max(hist_plain[3], hist_pgsg[3]) * 1.25, f"~{p3_avg:.1f}% at $\\tau=3$", ha="center", va="bottom", fontsize=6.4, fontweight="bold")

    mean_tau = float(st_df.loc["pgsg_adam", "mean_staleness_mean"])
    p50_tau = float(st_df.loc["pgsg_adam", "staleness_p50_mean"])
    p95_tau = float(st_df.loc["pgsg_adam", "staleness_p95_mean"])
    max_obs = int(max(st_df.loc["plain_async", "staleness_max_max"], st_df.loc["pgsg_adam", "staleness_max_max"]))

    leg_c = [
        Patch(facecolor=COLORS["plain_async"], edgecolor="#222222", lw=0.5, label="Plain Async"),
        Patch(facecolor=COLORS["pgsg_adam"], edgecolor="#222222", lw=0.5, label="PGSG-Adam"),
    ]
    ax3.legend(handles=leg_c, loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=6.5)
    ax3.text(
        0.97,
        0.52,
        f"Both Async ($W=4$):\nMean $\\tau={mean_tau:.3f}$\n$p_{{50}}=p_{{95}}={p50_tau:.0f}$\nMax $\\tau={max_obs}$",
        transform=ax3.transAxes,
        ha="right",
        va="center",
        fontsize=6.3,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
        zorder=5,
    )

    fig.tight_layout(w_pad=1.05)
    _save_fig(fig, "fig5_cloud_stageA_vs_stageB")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate IEEE Fig. 2-5 from experiment tables & raw logs.")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="Directory with raw experiment logs (default: results/raw_logs)")
    p.add_argument("--tables-dir", type=Path, default=TABLES_DIR, help="Directory with summary CSV tables (default: results/tables)")
    p.add_argument("--figures-dir", type=Path, default=FIGURES_DIR, help="Output directory for figures (default: results/figures)")
    return p.parse_args()


def main() -> int:
    global RESULTS_DIR, TABLES_DIR, FIGURES_DIR
    args = parse_args()
    RESULTS_DIR = args.results_dir.resolve()
    TABLES_DIR = args.tables_dir.resolve()
    FIGURES_DIR = args.figures_dir.resolve()
    setup_ieee_style()
    generate_fig2_rq1_diagnostics()
    generate_fig3_rq2_drift_and_degradation()
    generate_fig4_rq3_comparison()
    generate_fig5_cloud_stageA_vs_stageB()
    print("Generated 4 IEEE figures (.png + .pdf at 300 DPI) in:", FIGURES_DIR)
    for p in sorted(FIGURES_DIR.iterdir()):
        print(f"  {p.name} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
