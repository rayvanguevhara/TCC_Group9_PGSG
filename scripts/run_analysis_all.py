#!/usr/bin/env python3
"""Comprehensive integrity audit, statistical aggregation, LMM/Spearman RQ2, RQ3 paired tests,
Stage A vs B cloud analysis, and multi-format table/Excel export for TCC Group 9.

100% deterministic and data-driven from results/raw_logs/ (zero hardcoded numbers).
Exports:
  - results/tables/*.csv, *.md, *.tex
  - results/tables/Rekap_Hasil_TCC_Kelompok9.xlsx
"""

from __future__ import annotations

import argparse
import json
import math
import re
from types import SimpleNamespace
import warnings
from pathlib import Path
from typing import Any, Optional

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd
import patsy
import scipy.optimize as opt
import scipy.stats as st
from statsmodels.stats.multitest import multipletests

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results" / "raw_logs"
TABLES_DIR = ROOT_DIR / "results" / "tables"

FUNC_GROUPS = ("G1", "G2", "G3")

METHOD_DISPLAY = {
    "sync_adam": "Sync Adam",
    "sync_const_mult": "Sync Const-Mult",
    "plain_async_adam": "Plain Async Adam",
    "staleness_aware": "Staleness-Aware",
    "global_exp_adam": "Global Exp-Adam",
    "dasgd": "DASGD",
    "adam_ga": "Adam-GA",
    "async_const_mult": "Async Const-Mult",
    "pgsg_adam": "PGSG-Adam",
    "sync_bsp": "Sync BSP (2xT4)",
    "plain_async": "Plain Async (2xT4)",
}

METHOD_ORDER_RQ3 = [
    "sync_adam",
    "sync_const_mult",
    "plain_async_adam",
    "staleness_aware",
    "global_exp_adam",
    "dasgd",
    "adam_ga",
    "async_const_mult",
    "pgsg_adam",
]


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "--"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return f"{float(val):.{digits}f}"


def _fmt_mean_std(mean: Any, std: Any, digits: int = 3) -> str:
    if mean is None or (isinstance(mean, float) and not math.isfinite(mean)):
        return "--"
    if std is None or (isinstance(std, float) and not math.isfinite(std)):
        return f"{float(mean):.{digits}f}"
    return f"{float(mean):.{digits}f} ± {float(std):.{digits}f}"


def _schedule_label(schedule: str, tau: Any) -> str:
    if schedule == "event_driven_w4":
        return "event_driven_w4"
    if schedule.startswith("mp_w"):
        return schedule
    return f"fixed_tau{int(tau)}"


def _compute_stability_from_series(
    val_mae: np.ndarray,
    updates: np.ndarray,
    target_val_mae: Optional[float],
    wall_per_epoch: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Recompute Section IV-C stability metrics cleanly from epoch history."""
    tail = val_mae[-10:]
    sd10 = float(np.std(tail, ddof=1)) if np.all(np.isfinite(tail)) and tail.size > 1 else float("nan")
    spikes = 0
    for e in range(5, len(val_mae)):
        prev = val_mae[e - 5 : e]
        cur = val_mae[e]
        if np.all(np.isfinite(prev)) and np.isfinite(cur) and cur > 1.10 * float(np.median(prev)):
            spikes += 1
    div_nan = bool(not np.all(np.isfinite(val_mae)))
    upd_to_target: Optional[int] = None
    wall_to_target: Optional[float] = None
    is_div = div_nan
    if target_val_mae is not None and math.isfinite(target_val_mae):
        # target_val_mae passed here is already 1.05 * sync_baseline_best_val_mae
        sync_ref = target_val_mae / 1.05
        if not div_nan and float(val_mae[-1]) > 2.0 * sync_ref:
            is_div = True
        hits = np.where(np.isfinite(val_mae) & (val_mae <= target_val_mae))[0]
        if hits.size > 0:
            idx = int(hits[0])
            upd_to_target = int(updates[idx])
            if wall_per_epoch is not None and wall_per_epoch.size > idx:
                wall_to_target = float(np.sum(wall_per_epoch[: idx + 1]))
    return {
        "sd10_val_mae": sd10,
        "spike_count": int(spikes),
        "is_diverged": is_div,
        "updates_to_target": upd_to_target,
        "wall_to_target_s": wall_to_target,
    }


def load_all_runs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and audit all 163 runs across rq1_rq2, rq3, stage_a, and stage_b."""
    raw_records: list[dict[str, Any]] = []

    def _iter_sim_block(block: str, folder: Path) -> None:
        files = sorted(folder.glob("*_summary.json"))
        for p in files:
            if "_manifests" in p.parts:
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            ds = str(d["dataset"])
            meth = str(d["method"])
            sched = str(d["schedule"])
            tau = d.get("tau")
            tau_int = 0 if tau is None else int(tau)
            seed = int(d["seed"])
            epochs = int(d["epochs"])
            tot_upd = int(d["total_server_updates"])
            exp_upd = 37500 if ds == "METR-LA" else 57000

            hist_path = p.with_name(p.name.replace("_summary.json", "_history.csv"))
            hist_exists = hist_path.is_file()
            hist_rows = 0
            hist_val = np.array([], dtype=np.float64)
            hist_upd = np.array([], dtype=np.int64)
            hist_wall = np.array([], dtype=np.float64)
            if hist_exists:
                hdf = pd.read_csv(hist_path)
                hist_rows = int(len(hdf))
                hist_val = hdf["val_mae"].to_numpy(dtype=np.float64)
                hist_upd = hdf["server_updates"].to_numpy(dtype=np.int64)
                if "epoch_time_s" in hdf.columns:
                    hist_wall = hdf["epoch_time_s"].to_numpy(dtype=np.float64)

            tm = d["test_metrics"]
            avg = tm["average_1_12"]
            h3, h6, h12 = tm["horizon_3"], tm["horizon_6"], tm["horizon_12"]
            st_stats = d.get("staleness_stats") or {}
            stab = d.get("stability_metrics") or {}

            main_vals = [
                d.get("best_val_mae"),
                d.get("final_val_mae"),
                avg.get("mae"),
                avg.get("rmse"),
                avg.get("mape"),
                h3.get("mae"),
                h6.get("mae"),
                h12.get("mae"),
                d.get("total_wall_time_s"),
                st_stats.get("mean"),
            ]
            no_nan = all(v is not None and math.isfinite(float(v)) for v in main_vals)
            passed = (epochs == 100) and (tot_upd == exp_upd) and (hist_rows == 100) and no_nan

            raw_records.append(
                {
                    "block": block,
                    "run_id": d["run_id"],
                    "dataset": ds,
                    "method": meth,
                    "schedule": sched,
                    "schedule_label": _schedule_label(sched, tau),
                    "tau": np.nan if tau is None else float(tau_int),
                    "seed": seed,
                    "epochs": epochs,
                    "history_rows": hist_rows,
                    "total_server_updates": tot_upd,
                    "expected_updates": exp_upd,
                    "wall_time_s": float(d["total_wall_time_s"]),
                    "best_epoch": int(d["best_epoch"]),
                    "best_val_mae": float(d["best_val_mae"]),
                    "final_val_mae": float(d["final_val_mae"]),
                    "test_mae": float(avg["mae"]),
                    "test_rmse": float(avg["rmse"]),
                    "test_mape": float(avg["mape"]),
                    "h3_mae": float(h3["mae"]),
                    "h3_rmse": float(h3["rmse"]),
                    "h3_mape": float(h3["mape"]),
                    "h6_mae": float(h6["mae"]),
                    "h6_rmse": float(h6["rmse"]),
                    "h6_mape": float(h6["mape"]),
                    "h12_mae": float(h12["mae"]),
                    "h12_rmse": float(h12["rmse"]),
                    "h12_mape": float(h12["mape"]),
                    "mean_staleness": float(st_stats.get("mean", 0.0)),
                    "std_staleness": float(st_stats.get("std", 0.0)),
                    "max_staleness": int(st_stats.get("max", 0)),
                    "lag1_autocorr": float(st_stats.get("lag1_autocorr", 0.0)),
                    "sd10_val_mae": float(stab.get("sd10_val_mae", np.nan)),
                    "spike_count": int(stab.get("spike_count", 0)),
                    "is_diverged": bool(stab.get("is_diverged", False)),
                    "barrier_idle_fraction": np.nan,
                    "throughput_updates_per_s": float(tot_upd) / max(1e-9, float(d["total_wall_time_s"])),
                    "no_nan_main": no_nan,
                    "audit_pass": passed,
                    "audit_note": "OK" if passed else f"ep={epochs},upd={tot_upd}/{exp_upd},hist={hist_rows},nan={not no_nan}",
                    "_hist_val": hist_val,
                    "_hist_upd": hist_upd,
                    "_hist_wall": hist_wall,
                }
            )

    def _iter_kaggle_block(block: str, folder: Path) -> None:
        files = sorted(folder.glob("*_summary.json"))
        for p in files:
            d = json.loads(p.read_text(encoding="utf-8"))
            ds = str(d["dataset"])
            meth = str(d["method"])
            seed = int(d["seed"])
            ep_hist = d.get("epoch_history", [])
            epochs = len(ep_hist)
            tot_upd = int(d["total_server_updates"])
            exp_upd = 9400 if meth == "sync_bsp" else 37500

            hist_val = np.array([float(x["val_mae"]) for x in ep_hist], dtype=np.float64)
            hist_upd = np.array([int(x["server_updates"]) for x in ep_hist], dtype=np.int64)
            hist_wall = np.array([float(x["train_wall_s"]) for x in ep_hist], dtype=np.float64)

            tm = d["test_metrics"]
            avg = tm["average_1_12"]
            h3, h6, h12 = tm["horizon_3"], tm["horizon_6"], tm["horizon_12"]
            st_stats = d.get("staleness_stats") or {}

            main_vals = [
                d.get("best_val_mae"),
                avg.get("mae"),
                avg.get("rmse"),
                avg.get("mape"),
                h3.get("mae"),
                h6.get("mae"),
                h12.get("mae"),
                d.get("total_training_wall_s"),
                st_stats.get("mean"),
            ]
            no_nan = all(v is not None and math.isfinite(float(v)) for v in main_vals)
            passed = (epochs == 100) and (tot_upd == exp_upd) and no_nan
            note = (
                "OK (sync_bsp averages 4 workers/barrier: 94 steps/ep x 100 = 9400 updates)"
                if (passed and meth == "sync_bsp")
                else ("OK" if passed else f"ep={epochs},upd={tot_upd}/{exp_upd},nan={not no_nan}")
            )

            raw_records.append(
                {
                    "block": block,
                    "run_id": d["run_id"],
                    "dataset": ds,
                    "method": meth,
                    "schedule": f"mp_w{d.get('num_workers', 4)}",
                    "schedule_label": f"mp_w{d.get('num_workers', 4)}",
                    "tau": 0.0 if meth == "sync_bsp" else np.nan,
                    "seed": seed,
                    "epochs": epochs,
                    "history_rows": epochs,
                    "total_server_updates": tot_upd,
                    "expected_updates": exp_upd,
                    "wall_time_s": float(d["total_training_wall_s"]),
                    "best_epoch": int(d["best_epoch"]),
                    "best_val_mae": float(d["best_val_mae"]),
                    "final_val_mae": float(hist_val[-1]) if hist_val.size else np.nan,
                    "test_mae": float(avg["mae"]),
                    "test_rmse": float(avg["rmse"]),
                    "test_mape": float(avg["mape"]),
                    "h3_mae": float(h3["mae"]),
                    "h3_rmse": float(h3["rmse"]),
                    "h3_mape": float(h3["mape"]),
                    "h6_mae": float(h6["mae"]),
                    "h6_rmse": float(h6["rmse"]),
                    "h6_mape": float(h6["mape"]),
                    "h12_mae": float(h12["mae"]),
                    "h12_rmse": float(h12["rmse"]),
                    "h12_mape": float(h12["mape"]),
                    "mean_staleness": float(st_stats.get("mean", 0.0)),
                    "std_staleness": float(st_stats.get("std", 0.0)),
                    "max_staleness": int(st_stats.get("max", 0)),
                    "lag1_autocorr": float(st_stats.get("lag1_autocorr", 0.0)),
                    "staleness_p50": float(st_stats.get("p50", 0.0)),
                    "staleness_p95": float(st_stats.get("p95", 0.0)),
                    "sd10_val_mae": np.nan,
                    "spike_count": 0,
                    "is_diverged": False,
                    "barrier_idle_fraction": float(d.get("barrier_idle_fraction", 0.0)),
                    "throughput_updates_per_s": float(d.get("throughput_updates_per_s", 0.0)),
                    "no_nan_main": no_nan,
                    "audit_pass": passed,
                    "audit_note": note,
                    "_hist_val": hist_val,
                    "_hist_upd": hist_upd,
                    "_hist_wall": hist_wall,
                }
            )

    _iter_sim_block("rq1_rq2", RESULTS_DIR / "rq1_rq2")
    _iter_sim_block("rq3", RESULTS_DIR / "rq3")
    _iter_kaggle_block("stage_a", RESULTS_DIR / "stage_a")
    _iter_kaggle_block("stage_b", RESULTS_DIR / "stage_b")

    df = pd.DataFrame(raw_records)

    # Compute dataset-specific Section IV-C target validation MAE (1.05 * mean sync_adam best_val_mae)
    sim_sync_ref = (
        df[(df["block"] == "rq1_rq2") & (df["method"] == "sync_adam")]
        .groupby("dataset")["best_val_mae"]
        .mean()
        .to_dict()
    )
    kaggle_sync_ref = float(
        df[(df["block"] == "stage_a") & (df["method"] == "sync_bsp")]["best_val_mae"].mean()
    )

    upd_targets = []
    wall_targets = []
    sd10_vals = []
    spike_vals = []
    div_vals = []
    reached_vals = []
    target_refs = []

    for _, row in df.iterrows():
        ds = row["dataset"]
        if row["block"] in ("stage_a", "stage_b"):
            sync_ref = kaggle_sync_ref
        else:
            sync_ref = sim_sync_ref[ds]
        targ = 1.05 * sync_ref
        st_res = _compute_stability_from_series(
            row["_hist_val"], row["_hist_upd"], target_val_mae=targ, wall_per_epoch=row["_hist_wall"]
        )
        sd10 = st_res["sd10_val_mae"] if math.isnan(row["sd10_val_mae"]) else row["sd10_val_mae"]
        spk = st_res["spike_count"] if row["block"] in ("stage_a", "stage_b") else row["spike_count"]
        div = st_res["is_diverged"]
        u_t = st_res["updates_to_target"]
        w_t = st_res["wall_to_target_s"]
        sd10_vals.append(sd10)
        spike_vals.append(spk)
        div_vals.append(div)
        upd_targets.append(np.nan if u_t is None else float(u_t))
        wall_targets.append(np.nan if w_t is None else float(w_t))
        reached_vals.append(u_t is not None)
        target_refs.append(targ)

    df["sd10_val_mae"] = sd10_vals
    df["spike_count"] = spike_vals
    df["is_diverged"] = div_vals
    df["target_val_mae_ref"] = target_refs
    df["updates_to_target"] = upd_targets
    df["wall_to_target_s"] = wall_targets
    df["reached_target"] = reached_vals

    df_clean = df.drop(columns=["_hist_val", "_hist_upd", "_hist_wall"]).copy()

    # Audit summary table by block
    audit_rows = []
    for block_name in ("rq1_rq2", "rq3", "stage_a", "stage_b"):
        sub = df_clean[df_clean["block"] == block_name]
        audit_rows.append(
            {
                "block": block_name,
                "total_runs": int(len(sub)),
                "passed_runs": int(sub["audit_pass"].sum()),
                "failed_runs": int((~sub["audit_pass"]).sum()),
                "epochs_100_count": int((sub["epochs"] == 100).sum()),
                "updates_ok_count": int((sub["total_server_updates"] == sub["expected_updates"]).sum()),
                "no_nan_main_count": int(sub["no_nan_main"].sum()),
                "diverged_count": int(sub["is_diverged"].sum()),
                "status": "PASS" if bool(sub["audit_pass"].all()) else "FAIL",
            }
        )
    audit_rows.append(
        {
            "block": "TOTAL",
            "total_runs": int(len(df_clean)),
            "passed_runs": int(df_clean["audit_pass"].sum()),
            "failed_runs": int((~df_clean["audit_pass"]).sum()),
            "epochs_100_count": int((df_clean["epochs"] == 100).sum()),
            "updates_ok_count": int((df_clean["total_server_updates"] == df_clean["expected_updates"]).sum()),
            "no_nan_main_count": int(df_clean["no_nan_main"].sum()),
            "diverged_count": int(df_clean["is_diverged"].sum()),
            "status": "PASS" if bool(df_clean["audit_pass"].all()) else "FAIL",
        }
    )
    audit_summary_df = pd.DataFrame(audit_rows)
    return df_clean, audit_summary_df


def build_stage_a_vs_b(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["block"].isin(["stage_a", "stage_b"])].copy()
    sync_mean_wall = float(sub[sub["method"] == "sync_bsp"]["wall_time_s"].mean())
    rows = []
    for meth in ("sync_bsp", "plain_async", "pgsg_adam"):
        m = sub[sub["method"] == meth]
        w_mean = float(m["wall_time_s"].mean())
        rows.append(
            {
                "method": meth,
                "method_label": METHOD_DISPLAY[meth],
                "stage": "Stage A" if meth != "pgsg_adam" else "Stage B",
                "n_seeds": int(len(m)),
                "test_mae_mean": float(m["test_mae"].mean()),
                "test_mae_std": float(m["test_mae"].std(ddof=1)),
                "test_rmse_mean": float(m["test_rmse"].mean()),
                "test_rmse_std": float(m["test_rmse"].std(ddof=1)),
                "test_mape_mean": float(m["test_mape"].mean()),
                "test_mape_std": float(m["test_mape"].std(ddof=1)),
                "h3_mae_mean": float(m["h3_mae"].mean()),
                "h3_mae_std": float(m["h3_mae"].std(ddof=1)),
                "h6_mae_mean": float(m["h6_mae"].mean()),
                "h6_mae_std": float(m["h6_mae"].std(ddof=1)),
                "h12_mae_mean": float(m["h12_mae"].mean()),
                "h12_mae_std": float(m["h12_mae"].std(ddof=1)),
                "best_val_mae_mean": float(m["best_val_mae"].mean()),
                "best_val_mae_std": float(m["best_val_mae"].std(ddof=1)),
                "sd10_val_mae_mean": float(m["sd10_val_mae"].mean()),
                "sd10_val_mae_std": float(m["sd10_val_mae"].std(ddof=1)),
                "spike_count_mean": float(m["spike_count"].mean()),
                "spike_count_total": int(m["spike_count"].sum()),
                "wall_time_s_mean": w_mean,
                "wall_time_s_std": float(m["wall_time_s"].std(ddof=1)),
                "wall_time_h_mean": w_mean / 3600.0,
                "speedup_vs_sync_bsp": sync_mean_wall / w_mean,
                "barrier_idle_pct_mean": 100.0 * float(m["barrier_idle_fraction"].mean()),
                "barrier_idle_pct_std": 100.0 * float(m["barrier_idle_fraction"].std(ddof=1)),
                "throughput_upd_s_mean": float(m["throughput_updates_per_s"].mean()),
                "throughput_upd_s_std": float(m["throughput_updates_per_s"].std(ddof=1)),
                "wall_to_target_s_mean": float(m["wall_to_target_s"].mean()),
                "wall_to_target_s_std": float(m["wall_to_target_s"].std(ddof=1)),
                "updates_to_target_mean": float(m["updates_to_target"].mean()),
                "mean_staleness_mean": float(m["mean_staleness"].mean()),
                "mean_staleness_std": float(m["mean_staleness"].std(ddof=1)),
                "staleness_p50_mean": float(m["staleness_p50"].mean()),
                "staleness_p95_mean": float(m["staleness_p95"].mean()),
                "staleness_max_max": int(m["max_staleness"].max()),
                "lag1_autocorr_mean": float(m["lag1_autocorr"].mean()),
            }
        )
    return pd.DataFrame(rows)


def build_rq1_rq2_summary(df: pd.DataFrame) -> pd.DataFrame:
    sub = df[df["block"] == "rq1_rq2"].copy()
    sched_order = [
        "fixed_tau0",
        "fixed_tau1",
        "fixed_tau2",
        "fixed_tau4",
        "fixed_tau8",
        "fixed_tau16",
        "event_driven_w4",
    ]
    rows = []
    for ds in ("METR-LA", "PEMS-BAY"):
        sync_sub = sub[(sub["dataset"] == ds) & (sub["schedule_label"] == "fixed_tau0")].set_index("seed")
        sync_mae_mean = float(sync_sub["test_mae"].mean())
        for sl in sched_order:
            g = sub[(sub["dataset"] == ds) & (sub["schedule_label"] == sl)].set_index("seed")
            paired_diff = g["test_mae"] - sync_sub["test_mae"]
            rows.append(
                {
                    "dataset": ds,
                    "schedule_label": sl,
                    "method": str(g["method"].iloc[0]),
                    "n_seeds": int(len(g)),
                    "test_mae_mean": float(g["test_mae"].mean()),
                    "test_mae_std": float(g["test_mae"].std(ddof=1)),
                    "delta_mae_vs_sync": float(paired_diff.mean()),
                    "delta_mae_pct_vs_sync": 100.0 * float(paired_diff.mean()) / sync_mae_mean,
                    "test_rmse_mean": float(g["test_rmse"].mean()),
                    "test_rmse_std": float(g["test_rmse"].std(ddof=1)),
                    "test_mape_mean": float(g["test_mape"].mean()),
                    "test_mape_std": float(g["test_mape"].std(ddof=1)),
                    "h3_mae_mean": float(g["h3_mae"].mean()),
                    "h6_mae_mean": float(g["h6_mae"].mean()),
                    "h12_mae_mean": float(g["h12_mae"].mean()),
                    "best_val_mae_mean": float(g["best_val_mae"].mean()),
                    "best_val_mae_std": float(g["best_val_mae"].std(ddof=1)),
                    "sd10_val_mae_mean": float(g["sd10_val_mae"].mean()),
                    "sd10_val_mae_std": float(g["sd10_val_mae"].std(ddof=1)),
                    "spike_count_mean": float(g["spike_count"].mean()),
                    "spike_count_total": int(g["spike_count"].sum()),
                    "diverged_runs": int(g["is_diverged"].sum()),
                    "updates_to_target_mean": float(g["updates_to_target"].mean()),
                    "reached_target_count": int(g["reached_target"].sum()),
                    "mean_staleness_mean": float(g["mean_staleness"].mean()),
                    "std_staleness_mean": float(g["std_staleness"].mean()),
                    "lag1_autocorr_mean": float(g["lag1_autocorr"].mean()),
                    "wall_time_s_mean": float(g["wall_time_s"].mean()),
                }
            )
    return pd.DataFrame(rows)


def build_rq1_lmm_and_diag(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # 1. Ingest precomputed LMM tables from results/rq1_lmm/
    lmm_frames = []
    for ds_lbl, fname in [("ALL", "rq1_lmm_all.csv"), ("METR-LA", "rq1_lmm_metr_la.csv"), ("PEMS-BAY", "rq1_lmm_pems_bay.csv")]:
        part = pd.read_csv(RESULTS_DIR / "rq1_lmm" / fname)
        part.insert(0, "scope", ds_lbl)
        lmm_frames.append(part)
    lmm_df = pd.concat(lmm_frames, ignore_index=True)

    # 2. Load ALL 70 diagnostics CSVs for descriptive means + RQ2
    diag_files = sorted((RESULTS_DIR / "rq1_rq2").glob("*_diagnostics.csv"))
    diag_all = pd.concat([pd.read_csv(p) for p in diag_files], ignore_index=True)
    for col in ("run_id", "dataset", "schedule", "mode", "group", "tau_config"):
        diag_all[col] = diag_all[col].astype(str)

    # Descriptive means across ALL schedules (tau=0,1,2,4,8,16 + event_driven_w4) and groups
    diag_rows = []
    for (ds, sl, grp), sub in diag_all.groupby(["dataset", "tau_config", "group"], sort=True):
        diag_rows.append(
            {
                "dataset": ds,
                "tau_config": sl,
                "group": grp,
                "n_obs": int(len(sub)),
                "tau_mean": float(sub["tau"].mean()),
                "CS_mean": float(sub["CS"].mean()),
                "CS_std": float(sub["CS"].std(ddof=1)),
                "RGE_mean": float(sub["RGE"].mean()),
                "RGE_std": float(sub["RGE"].std(ddof=1)),
                "FD_mean": float(sub["FD"].mean()),
                "FD_std": float(sub["FD"].std(ddof=1)),
                "DA_mean": float(sub["DA"].mean()) if sub["DA"].notna().any() else np.nan,
                "DP_mean": float(sub["DP"].mean()) if sub["DP"].notna().any() else np.nan,
                "PD_mean": float(sub["PD"].mean()),
                "GAP_mean": float(sub["GAP"].mean()),
                "delta_L_val_mean": float(sub["delta_L_val"].mean()),
                "delta_L_val_std": float(sub["delta_L_val"].std(ddof=1)),
            }
        )
    diag_summary_df = pd.DataFrame(diag_rows)

    # 3. RQ2(a): Nested Linear Mixed-Effects Models M0, M1, M2 on fixed tau > 0 (Section III-E)
    rq2_df = diag_all[
        (diag_all["schedule"] == "fixed")
        & (diag_all["tau"] > 0)
        & (diag_all["group"].isin(FUNC_GROUPS))
    ].copy()
    valid = (
        np.isfinite(rq2_df["FD"]) & (rq2_df["FD"] > 0.0)
        & np.isfinite(rq2_df["PD"]) & (rq2_df["PD"] > 0.0)
        & np.isfinite(rq2_df["GAP"]) & (rq2_df["GAP"] > 0.0)
        & np.isfinite(rq2_df["delta_L_val"])
    )
    rq2_df = rq2_df.loc[valid].copy()
    rq2_df["log_FD_raw"] = np.log(rq2_df["FD"].to_numpy(dtype=np.float64))
    rq2_df["log_PD_raw"] = np.log(rq2_df["PD"].to_numpy(dtype=np.float64))
    rq2_df["log_GAP_raw"] = np.log(rq2_df["GAP"].to_numpy(dtype=np.float64))
    rq2_df["tau_c"] = rq2_df["tau"] - rq2_df["tau"].mean()

    # Standardize within each group (Section III-E)
    for col, zcol in [("log_FD_raw", "log_FD_z"), ("log_PD_raw", "log_PD_z"), ("log_GAP_raw", "log_GAP_z")]:
        rq2_df[zcol] = rq2_df.groupby("group")[col].transform(lambda s: (s - s.mean()) / s.std(ddof=1))

    # Scale response delta_L_val by within-dataset SD
    rq2_df["delta_L_val_std"] = rq2_df.groupby("dataset")["delta_L_val"].transform(lambda s: s / s.std(ddof=1))

    # Residualize log_FD_z on tau + log_PD_z + log_GAP_z within each group -> FD_perp (Section III-E)
    fd_perp = np.zeros(len(rq2_df), dtype=np.float64)
    for grp, idx in rq2_df.groupby("group").groups.items():
        sub_g = rq2_df.loc[idx]
        X = np.column_stack([
            np.ones(len(sub_g)),
            sub_g["tau_c"].to_numpy(dtype=np.float64),
            sub_g["log_PD_z"].to_numpy(dtype=np.float64),
            sub_g["log_GAP_z"].to_numpy(dtype=np.float64),
        ])
        y = sub_g["log_FD_z"].to_numpy(dtype=np.float64)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        fd_perp[rq2_df.index.get_indexer(idx)] = y - X @ beta
    rq2_df["FD_perp"] = fd_perp

    # Compute VIFs for M1 predictors (tau_c, log_PD_z, log_GAP_z, FD_perp)
    pred_cols = ["tau_c", "log_PD_z", "log_GAP_z", "FD_perp"]
    X_vif = rq2_df[pred_cols].to_numpy(dtype=np.float64)
    vifs = {}
    for j, cname in enumerate(pred_cols):
        y_j = X_vif[:, j]
        X_other = np.column_stack([np.ones(len(X_vif)), np.delete(X_vif, j, axis=1)])
        b_j, *_ = np.linalg.lstsq(X_other, y_j, rcond=None)
        ss_res = float(np.sum((y_j - X_other @ b_j) ** 2))
        ss_tot = float(np.sum((y_j - y_j.mean()) ** 2))
        r2_j = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        vifs[cname] = 1.0 / max(1e-12, 1.0 - r2_j)

    run_codes = pd.Categorical(rq2_df["run_id"]).codes
    evt_codes = pd.Categorical(
        rq2_df["run_id"].astype(str) + "__" + rq2_df["event_idx"].astype(str)
    ).codes
    n_runs = int(run_codes.max()) + 1
    n_evts = int(evt_codes.max()) + 1
    evt_run = np.zeros(n_evts, dtype=np.int64)
    evt_run[evt_codes] = run_codes
    evt_m = np.bincount(evt_codes, minlength=n_evts).astype(np.float64)

    def _fit_ml_mixed(formula: str):
        y_df, X_df = patsy.dmatrices(formula, data=rq2_df, return_type="dataframe")
        y_vec = y_df.to_numpy(dtype=np.float64).ravel()
        X_mat = X_df.to_numpy(dtype=np.float64)
        col_names = list(X_df.columns)
        N = int(len(y_vec))

        def _make_apply(g_run: float, g_evt: float):
            denom_e = 1.0 + evt_m * g_evt
            c_evt = g_evt / denom_e
            w_evt = 1.0 / denom_e
            s_run = np.bincount(evt_run, weights=evt_m * w_evt, minlength=n_runs)
            c_run = g_run / (1.0 + g_run * s_run)

            def apply_Vinv(M: np.ndarray) -> np.ndarray:
                sum_e = np.zeros((n_evts, M.shape[1]), dtype=np.float64)
                np.add.at(sum_e, evt_codes, M)
                DinvM = M - (c_evt[:, None] * sum_e)[evt_codes]
                dot_r = np.zeros((n_runs, M.shape[1]), dtype=np.float64)
                np.add.at(dot_r, run_codes, DinvM)
                return DinvM - (w_evt[evt_codes, None] * (c_run[:, None] * dot_r)[run_codes])

            logdet = float(np.sum(np.log(denom_e)) + np.sum(np.log(1.0 + g_run * s_run)))
            return apply_Vinv, logdet

        def _nll(theta: np.ndarray) -> float:
            g_run, g_evt = float(theta[0]), float(theta[1])
            apply_Vinv, logdet = _make_apply(g_run, g_evt)
            VX = apply_Vinv(X_mat)
            Vy = apply_Vinv(y_vec[:, None])[:, 0]
            beta = np.linalg.solve(X_mat.T @ VX, X_mat.T @ Vy)
            r = y_vec - X_mat @ beta
            Vr = apply_Vinv(r[:, None])[:, 0]
            sigma2 = max(1e-18, float(r @ Vr) / N)
            return 0.5 * (N * math.log(2.0 * math.pi * sigma2) + logdet + N)

        res = opt.minimize(_nll, np.array([0.05, 0.5]), method="L-BFGS-B", bounds=[(0.0, None), (0.0, None)])
        g_run_hat, g_evt_hat = float(res.x[0]), float(res.x[1])
        apply_Vinv, _ = _make_apply(g_run_hat, g_evt_hat)
        VX = apply_Vinv(X_mat)
        Vy = apply_Vinv(y_vec[:, None])[:, 0]
        XtVX = X_mat.T @ VX
        beta = np.linalg.solve(XtVX, X_mat.T @ Vy)
        r = y_vec - X_mat @ beta
        Vr = apply_Vinv(r[:, None])[:, 0]
        sigma2 = float(r @ Vr) / N
        cov_beta = sigma2 * np.linalg.inv(XtVX)
        se = np.sqrt(np.diag(cov_beta))
        z_stat = beta / se
        pvals = 2.0 * st.norm.sf(np.abs(z_stat))

        llf = float(-res.fun)
        aic = float(-2.0 * llf + 2.0 * (X_mat.shape[1] + 3))

        var_fixed = float(np.var(X_mat @ beta))
        var_run = g_run_hat * sigma2
        var_evt = g_evt_hat * sigma2
        var_res = sigma2
        var_tot = var_fixed + var_run + var_evt + var_res
        r2_marg = var_fixed / var_tot
        r2_cond = (var_fixed + var_run + var_evt) / var_tot

        best_fit = SimpleNamespace(
            nobs=N,
            converged=bool(res.success),
            llf=llf,
            aic=aic,
            fe_params=pd.Series(beta, index=col_names),
            bse_fe=pd.Series(se, index=col_names),
            pvalues=pd.Series(pvals, index=col_names),
        )
        return best_fit, "lbfgsb_exact_nested_ml", r2_marg, r2_cond

    f_m0 = "delta_L_val_std ~ tau_c + log_PD_z + log_GAP_z + C(group, Treatment(reference='G1')) + C(dataset)"
    f_m1 = f"{f_m0} + FD_perp"
    f_m2 = f"{f_m1} + FD_perp:C(group, Treatment(reference='G1'))"
    f_m1_raw = f"{f_m0} + log_FD_z"

    fit0, opt0, r2m0, r2c0 = _fit_ml_mixed(f_m0)
    fit1, opt1, r2m1, r2c1 = _fit_ml_mixed(f_m1)
    fit2, opt2, r2m2, r2c2 = _fit_ml_mixed(f_m2)
    fit1r, opt1r, r2m1r, r2c1r = _fit_ml_mixed(f_m1_raw)

    def _lrt(fit_a, fit_b) -> tuple[float, float, int]:
        lr = 2.0 * (float(fit_b.llf) - float(fit_a.llf))
        df_diff = int(len(fit_b.fe_params) - len(fit_a.fe_params))
        p_val = float(st.chi2.sf(max(0.0, lr), df_diff))
        return lr, p_val, df_diff

    lr_10, p_10, df_10 = _lrt(fit0, fit1)
    lr_21, p_21, df_21 = _lrt(fit1, fit2)
    lr_1r0, p_1r0, df_1r0 = _lrt(fit0, fit1r)
    k_g2 = next((k for k in fit2.fe_params.index if "FD_perp" in k and "[T.G2]" in k), None)
    k_g3 = next((k for k in fit2.fe_params.index if "FD_perp" in k and "[T.G3]" in k), None)
    int_g2 = float(fit2.fe_params[k_g2]) if k_g2 else float("nan")
    int_g3 = float(fit2.fe_params[k_g3]) if k_g3 else float("nan")

    rq2_rows = [
        {
            "analysis": "RQ2a_MixedLM",
            "model_or_scope": "M0 (baseline: tau + logPD + logGAP + group + dataset)",
            "n_obs": int(fit0.nobs),
            "optimizer": opt0,
            "converged": bool(fit0.converged),
            "llf": float(fit0.llf),
            "aic": float(fit0.aic),
            "lrt_vs_prev": np.nan,
            "df_diff": np.nan,
            "p_value": np.nan,
            "r2_marginal": r2m0,
            "r2_conditional": r2c0,
            "stat_value": float(fit0.fe_params.get("log_GAP_z", np.nan)),
            "note": f"VIFs: tau={vifs['tau_c']:.2f}, PD={vifs['log_PD_z']:.2f}, GAP={vifs['log_GAP_z']:.2f}, FD_perp={vifs['FD_perp']:.2f}",
        },
        {
            "analysis": "RQ2a_MixedLM",
            "model_or_scope": "M1 (M0 + FD_perp) vs M0",
            "n_obs": int(fit1.nobs),
            "optimizer": opt1,
            "converged": bool(fit1.converged),
            "llf": float(fit1.llf),
            "aic": float(fit1.aic),
            "lrt_vs_prev": lr_10,
            "df_diff": df_10,
            "p_value": p_10,
            "r2_marginal": r2m1,
            "r2_conditional": r2c1,
            "stat_value": float(fit1.fe_params["FD_perp"]),
            "note": f"beta(FD_perp)={fit1.fe_params['FD_perp']:+.4f}, se={fit1.bse_fe['FD_perp']:.4f}, p={fit1.pvalues['FD_perp']:.3e}",
        },
        {
            "analysis": "RQ2a_MixedLM",
            "model_or_scope": "M2 (M1 + FD_perp x group) vs M1",
            "n_obs": int(fit2.nobs),
            "optimizer": opt2,
            "converged": bool(fit2.converged),
            "llf": float(fit2.llf),
            "aic": float(fit2.aic),
            "lrt_vs_prev": lr_21,
            "df_diff": df_21,
            "p_value": p_21,
            "r2_marginal": r2m2,
            "r2_conditional": r2c2,
            "stat_value": float(fit2.fe_params["FD_perp"]),
            "note": (
                f"beta(G1)={fit2.fe_params['FD_perp']:+.4f}, "
                f"int_G2={int_g2:+.4f}, "
                f"int_G3={int_g3:+.4f}"
            ),
        },
        {
            "analysis": "RQ2a_Robustness",
            "model_or_scope": "M1_raw (M0 + log_FD_z) vs M0",
            "n_obs": int(fit1r.nobs),
            "optimizer": opt1r,
            "converged": bool(fit1r.converged),
            "llf": float(fit1r.llf),
            "aic": float(fit1r.aic),
            "lrt_vs_prev": lr_1r0,
            "df_diff": df_1r0,
            "p_value": p_1r0,
            "r2_marginal": r2m1r,
            "r2_conditional": r2c1r,
            "stat_value": float(fit1r.fe_params["log_FD_z"]),
            "note": f"beta(log_FD_z)={fit1r.fe_params['log_FD_z']:+.4f}, se={fit1r.bse_fe['log_FD_z']:.4f}",
        },
    ]

    # 4. RQ2(b): Spearman rank correlation between run mean FD_k and matched-seed delta_test_mae
    sim_runs = df[df["block"] == "rq1_rq2"].copy()
    sync_lookup = sim_runs[sim_runs["schedule_label"] == "fixed_tau0"].set_index(["dataset", "seed"])["test_mae"].to_dict()
    async_diag = diag_all[(diag_all["tau"] > 0) & (diag_all["group"].isin(FUNC_GROUPS))].copy()
    run_fd_pivot = async_diag.pivot_table(index="run_id", columns="group", values="FD", aggfunc="mean")
    run_fd_pivot["FD_mean_G123"] = run_fd_pivot[["G1", "G2", "G3"]].mean(axis=1)
    async_runs = sim_runs[sim_runs["schedule_label"] != "fixed_tau0"].copy()
    async_runs["delta_test_mae"] = [
        float(r["test_mae"] - sync_lookup[(r["dataset"], r["seed"])]) for _, r in async_runs.iterrows()
    ]
    async_runs = async_runs.merge(run_fd_pivot, on="run_id", how="inner")

    for scope_lbl, sub_sp in [("ALL (n=60)", async_runs), ("METR-LA (n=30)", async_runs[async_runs["dataset"] == "METR-LA"]), ("PEMS-BAY (n=30)", async_runs[async_runs["dataset"] == "PEMS-BAY"])]:
        for col_fd, g_lbl in [("FD_mean_G123", "Overall Mean FD"), ("G1", "FD_G1 (DP)"), ("G2", "FD_G2"), ("G3", "FD_G3")]:
            rho, p_sp = st.spearmanr(sub_sp[col_fd], sub_sp["delta_test_mae"])
            rq2_rows.append(
                {
                    "analysis": "RQ2b_Spearman",
                    "model_or_scope": f"{scope_lbl} | {g_lbl}",
                    "n_obs": int(len(sub_sp)),
                    "optimizer": "--",
                    "converged": True,
                    "llf": np.nan,
                    "aic": np.nan,
                    "lrt_vs_prev": np.nan,
                    "df_diff": np.nan,
                    "p_value": float(p_sp),
                    "r2_marginal": np.nan,
                    "r2_conditional": np.nan,
                    "stat_value": float(rho),
                    "note": f"Spearman rho(mean {g_lbl}, delta_test_MAE vs sync) = {rho:+.4f}",
                }
            )

    return lmm_df, diag_summary_df, pd.DataFrame(rq2_rows)


def build_tuning_summary() -> pd.DataFrame:
    tun_dir = RESULTS_DIR / "tuning"
    rows = []
    for meth in ("global_exp_adam", "pgsg_adam", "dasgd", "async_const_mult", "sync_const_mult"):
        best_d = json.loads((tun_dir / f"best_{meth}_params.json").read_text(encoding="utf-8"))
        tdf = pd.read_csv(tun_dir / f"tuning_{meth}_results.csv")
        bp = best_d["best_params"]
        rows.append(
            {
                "method": meth,
                "method_label": METHOD_DISPLAY[meth],
                "schedule": best_d["schedule"],
                "num_trials": int(best_d["num_trials"]),
                "epochs_per_trial": int(best_d["epochs"]),
                "best_trial_idx": int(best_d["best_trial_idx"]),
                "best_val_mae": float(best_d["best_val_mae"]),
                "mean_trial_val_mae": float(tdf["best_val_mae"].mean()),
                "worst_trial_val_mae": float(tdf["best_val_mae"].max()),
                "lambda_g1": float(bp["lambda_g1"]),
                "lambda_g2": float(bp["lambda_g2"]),
                "lambda_g3": float(bp["lambda_g3"]),
                "const_g1": float(bp["const_g1"]),
                "const_g2": float(bp["const_g2"]),
                "const_g3": float(bp["const_g3"]),
                "dasgd_w": np.nan if bp.get("dasgd_w") is None else int(bp["dasgd_w"]),
                "total_tuning_wall_s": float(tdf["elapsed_s"].sum()),
            }
        )
    return pd.DataFrame(rows)


def build_rq3_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build RQ3 METR-LA, RQ3 PEMS-BAY, and RQ3_StatTests (matched seeds 1..3 + Stage A/B n=5)."""
    # Pool RQ3 runs + matched reference baselines from rq1_rq2 (tau=0 sync_adam, tau=8 & w4 plain_async_adam)
    ref_mask = (df["block"] == "rq1_rq2") & (
        ((df["method"] == "sync_adam") & (df["schedule_label"] == "fixed_tau0"))
        | ((df["method"] == "plain_async_adam") & (df["schedule_label"].isin(["fixed_tau8", "event_driven_w4"])))
    )
    pool = pd.concat([df[df["block"] == "rq3"], df[ref_mask]], ignore_index=True)

    def _agg_dataset(ds: str) -> pd.DataFrame:
        sub_ds = pool[pool["dataset"] == ds]
        rows = []
        for sl in ("fixed_tau0", "fixed_tau8", "event_driven_w4"):
            sub_s = sub_ds[sub_ds["schedule_label"] == sl]
            sync_3 = sub_ds[(sub_ds["schedule_label"] == "fixed_tau0") & (sub_ds["method"] == "sync_adam") & (sub_ds["seed"].isin([1, 2, 3]))]
            plain_3 = sub_s[(sub_s["method"] == "plain_async_adam") & (sub_s["seed"].isin([1, 2, 3]))]
            sync_3_mean = float(sync_3["test_mae"].mean())
            plain_3_mean = float(plain_3["test_mae"].mean()) if len(plain_3) else np.nan

            for meth in METHOD_ORDER_RQ3:
                m_all = sub_s[sub_s["method"] == meth]
                if m_all.empty:
                    continue
                # For reference baselines (5 seeds in rq1_rq2), output BOTH n=3 matched-seed row and n=5 row if >3
                subsets = [(m_all[m_all["seed"].isin([1, 2, 3])], "matched_seeds_1_3")]
                if len(m_all) > 3:
                    subsets.append((m_all, "all_5_seeds_ref"))
                for g, tag in subsets:
                    mae_m = float(g["test_mae"].mean())
                    ref_plain = mae_m - plain_3_mean if math.isfinite(plain_3_mean) else np.nan
                    pct_plain = (100.0 * ref_plain / plain_3_mean) if math.isfinite(plain_3_mean) else np.nan
                    rows.append(
                        {
                            "dataset": ds,
                            "schedule_label": sl,
                            "method": meth,
                            "method_label": METHOD_DISPLAY[meth],
                            "seed_scope": tag,
                            "n_seeds": int(len(g)),
                            "test_mae_mean": mae_m,
                            "test_mae_std": float(g["test_mae"].std(ddof=1)),
                            "delta_vs_plain_async": ref_plain,
                            "pct_vs_plain_async": pct_plain,
                            "delta_vs_sync": mae_m - sync_3_mean,
                            "test_rmse_mean": float(g["test_rmse"].mean()),
                            "test_rmse_std": float(g["test_rmse"].std(ddof=1)),
                            "test_mape_mean": float(g["test_mape"].mean()),
                            "test_mape_std": float(g["test_mape"].std(ddof=1)),
                            "h3_mae_mean": float(g["h3_mae"].mean()),
                            "h6_mae_mean": float(g["h6_mae"].mean()),
                            "h12_mae_mean": float(g["h12_mae"].mean()),
                            "best_val_mae_mean": float(g["best_val_mae"].mean()),
                            "sd10_val_mae_mean": float(g["sd10_val_mae"].mean()),
                            "sd10_val_mae_std": float(g["sd10_val_mae"].std(ddof=1)),
                            "spike_count_mean": float(g["spike_count"].mean()),
                            "spike_count_total": int(g["spike_count"].sum()),
                            "diverged_runs": int(g["is_diverged"].sum()),
                            "updates_to_target_mean": float(g["updates_to_target"].mean()),
                            "reached_target_count": int(g["reached_target"].sum()),
                            "mean_staleness": float(g["mean_staleness"].mean()),
                        }
                    )
        return pd.DataFrame(rows)

    rq3_metr = _agg_dataset("METR-LA")
    rq3_pems = _agg_dataset("PEMS-BAY")

    # Paired statistical tests across matched seeds
    stat_rows: list[dict[str, Any]] = []

    def _run_pair(family: str, dataset: str, schedule: str, metric: str, m_a: str, m_b: str, df_sub: pd.DataFrame, seeds: list[int]) -> None:
        a = df_sub[(df_sub["method"] == m_a) & (df_sub["seed"].isin(seeds))].set_index("seed")[metric]
        b = df_sub[(df_sub["method"] == m_b) & (df_sub["seed"].isin(seeds))].set_index("seed")[metric]
        common = sorted(set(a.index) & set(b.index))
        va = a.loc[common].to_numpy(dtype=np.float64)
        vb = b.loc[common].to_numpy(dtype=np.float64)
        diff = va - vb
        n = len(diff)
        mean_a, mean_b = float(np.mean(va)), float(np.mean(vb))
        mdiff = float(np.mean(diff))
        sdiff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
        pct = 100.0 * mdiff / abs(mean_b) if mean_b != 0 else np.nan
        if sdiff > 0.0:
            t_stat, p_t = st.ttest_rel(va, vb)
            se = sdiff / math.sqrt(n)
            t_crit = float(st.t.ppf(0.975, df=n - 1))
            ci_l, ci_h = mdiff - t_crit * se, mdiff + t_crit * se
        else:
            t_stat, p_t, ci_l, ci_h = 0.0, 1.0, mdiff, mdiff
        if np.all(diff == 0.0):
            w_stat, p_w = 0.0, 1.0
        else:
            w_stat, p_w = st.wilcoxon(va, vb, zero_method="wilcox")
        stat_rows.append(
            {
                "family": family,
                "dataset": dataset,
                "schedule": schedule,
                "metric": metric,
                "method_a": METHOD_DISPLAY.get(m_a, m_a),
                "method_b": METHOD_DISPLAY.get(m_b, m_b),
                "n_paired": n,
                "mean_a": mean_a,
                "mean_b": mean_b,
                "mean_diff_a_minus_b": mdiff,
                "std_diff": sdiff,
                "pct_diff": pct,
                "ci95_low": ci_l,
                "ci95_high": ci_h,
                "t_stat": float(t_stat),
                "p_ttest": float(p_t),
                "w_stat": float(w_stat),
                "p_wilcoxon": float(p_w),
            }
        )

    for ds in ("METR-LA", "PEMS-BAY"):
        for sl in ("fixed_tau8", "event_driven_w4"):
            sub_s = pool[(pool["dataset"] == ds) & (pool["schedule_label"] == sl)]
            # Family 1: PGSG-Adam vs competitors
            for comp in ("plain_async_adam", "global_exp_adam", "dasgd", "staleness_aware", "adam_ga", "async_const_mult"):
                for met in ("test_mae", "test_rmse", "test_mape", "sd10_val_mae"):
                    _run_pair(f"PGSG_vs_Comps_{ds}_{sl}_{met}", ds, sl, met, "pgsg_adam", comp, sub_s, [1, 2, 3])
            # Family 2: All methods vs Plain Async
            for cand in ("staleness_aware", "global_exp_adam", "dasgd", "adam_ga", "async_const_mult", "pgsg_adam"):
                _run_pair(f"All_vs_PlainAsync_{ds}_{sl}_test_mae", ds, sl, "test_mae", cand, "plain_async_adam", sub_s, [1, 2, 3])
        # Sync Const-Mult vs Sync Adam at tau=0
        sub_0 = pool[(pool["dataset"] == ds) & (pool["schedule_label"] == "fixed_tau0")]
        for met in ("test_mae", "sd10_val_mae"):
            _run_pair(f"Sync_Ablation_{ds}_{met}", ds, "fixed_tau0", met, "sync_const_mult", "sync_adam", sub_0, [1, 2, 3])

    # Stage A vs Stage B Kaggle 2xT4 (n = 5 paired seeds!)
    kdf = df[df["block"].isin(["stage_a", "stage_b"])]
    for m_a, m_b in [("pgsg_adam", "plain_async"), ("pgsg_adam", "sync_bsp"), ("plain_async", "sync_bsp")]:
        for met in ("test_mae", "test_rmse", "test_mape", "wall_time_s", "sd10_val_mae", "throughput_updates_per_s"):
            _run_pair(f"Kaggle_2xT4_{met}", "METR-LA", "kaggle_mp_w4", met, m_a, m_b, kdf, [1, 2, 3, 4, 5])

    stat_df = pd.DataFrame(stat_rows)
    # Apply Holm-Bonferroni correction within each (family)
    p_t_holm = np.zeros(len(stat_df), dtype=np.float64)
    p_w_holm = np.zeros(len(stat_df), dtype=np.float64)
    for fam, idx in stat_df.groupby("family").groups.items():
        pos = stat_df.index.get_indexer(idx)
        _, adj_t, _, _ = multipletests(stat_df.loc[idx, "p_ttest"].to_numpy(), method="holm")
        _, adj_w, _, _ = multipletests(stat_df.loc[idx, "p_wilcoxon"].to_numpy(), method="holm")
        p_t_holm[pos] = adj_t
        p_w_holm[pos] = adj_w
    stat_df["p_ttest_holm"] = p_t_holm
    stat_df["p_wilcoxon_holm"] = p_w_holm
    stat_df["sig_ttest_holm_05"] = stat_df["p_ttest_holm"] < 0.05
    return rq3_metr, rq3_pems, stat_df


def build_hw_manifests() -> pd.DataFrame:
    rows = []
    for p in sorted(RESULTS_DIR.rglob("*env_manifest*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "gpu_name" in d:
            gpu_name = d["gpu_name"]
            gpu_cnt = 1
            vram = np.nan
        else:
            gpus = d.get("gpus", [])
            gpu_cnt = int(d.get("gpu_count", len(gpus)))
            gpu_name = gpus[0]["name"] if gpus else "N/A"
            vram = float(gpus[0]["total_memory_gb"]) if gpus else np.nan
        rows.append(
            {
                "manifest_file": str(p.relative_to(RESULTS_DIR)).replace("\\", "/"),
                "worker_label": d.get("worker_label", "--"),
                "gpu_count": gpu_cnt,
                "gpu_name": gpu_name,
                "vram_gb_per_gpu": vram,
                "logical_cpus": d.get("logical_cpu_count", np.nan),
                "ram_gb": d.get("host_ram_total_gb", np.nan),
                "os": d.get("os", "--"),
                "python_version": d.get("python_version", "--"),
                "pytorch_version": d.get("pytorch_version", "--"),
                "cuda_version": d.get("cuda_version", "--"),
            }
        )
    return pd.DataFrame(rows)


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("--" if not math.isfinite(float(v)) else f"{float(v):.4f}")
            else:
                cells.append(str(v).replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _tex_escape(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash ")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def _df_to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    spec = "l" + "r" * (len(cols) - 1)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{spec}}}",
        "\\toprule",
        " & ".join(_tex_escape(c) for c in cols) + " \\\\",
        "\\midrule",
    ]
    for _, r in df.iterrows():
        row_cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                row_cells.append("--" if not math.isfinite(float(v)) else f"{float(v):.4f}")
            else:
                row_cells.append(_tex_escape(str(v)))
        lines.append(" & ".join(row_cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def export_table(df: pd.DataFrame, name: str, caption: str, label: str) -> None:
    df.to_csv(TABLES_DIR / f"{name}.csv", index=False, encoding="utf-8")
    (TABLES_DIR / f"{name}.md").write_text(_df_to_markdown(df), encoding="utf-8")
    (TABLES_DIR / f"{name}.tex").write_text(_df_to_latex(df, caption, label), encoding="utf-8")


def write_excel_workbook(sheets: list[tuple[str, pd.DataFrame]], out_path: Path) -> None:
    wb = openpyxl.Workbook()
    wb.remove(wb.active)

    hdr_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10)

    for sheet_name, df in sheets:
        ws = wb.create_sheet(title=sheet_name[:31])
        ws.freeze_panes = "A2"
        cols = list(df.columns)
        ws.append(cols)
        for c_idx in range(1, len(cols) + 1):
            cell = ws.cell(row=1, column=c_idx)
            cell.fill = hdr_fill
            cell.font = hdr_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        for r_idx, (_, row) in enumerate(df.iterrows(), start=2):
            vals = []
            for v in row.tolist():
                if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
                    vals.append(None)
                elif isinstance(v, (np.bool_, bool)):
                    vals.append(bool(v))
                elif isinstance(v, (np.integer,)):
                    vals.append(int(v))
                elif isinstance(v, (np.floating,)):
                    vals.append(float(v))
                else:
                    vals.append(v)
            ws.append(vals)
            for c_idx in range(1, len(cols) + 1):
                c = ws.cell(row=r_idx, column=c_idx)
                c.font = body_font

        for c_idx, col_name in enumerate(cols, start=1):
            max_len = len(str(col_name))
            for r_idx in range(2, min(len(df) + 2, 80)):
                val = ws.cell(row=r_idx, column=c_idx).value
                if val is not None:
                    s = f"{val:.4f}" if isinstance(val, float) else str(val)
                    max_len = max(max_len, len(s))
            ws.column_dimensions[get_column_letter(c_idx)].width = min(max(max_len + 3, 10), 42)

    wb.save(out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit runs and export summary tables for TCC Group 9.")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="Directory with raw experiment logs (default: results/raw_logs)")
    p.add_argument("--tables-dir", type=Path, default=TABLES_DIR, help="Output directory for summary tables (default: results/tables)")
    return p.parse_args()


def main() -> int:
    global RESULTS_DIR, TABLES_DIR
    args = parse_args()
    RESULTS_DIR = args.results_dir.resolve()
    TABLES_DIR = args.tables_dir.resolve()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    runs_df, audit_summary_df = load_all_runs()
    stage_ab_df = build_stage_a_vs_b(runs_df)
    rq1_rq2_df = build_rq1_rq2_summary(runs_df)
    lmm_df, diag_means_df, rq2_lmm_sp_df = build_rq1_lmm_and_diag(runs_df)
    tuning_df = build_tuning_summary()
    rq3_metr_df, rq3_pems_df, rq3_stats_df = build_rq3_tables(runs_df)
    hw_df = build_hw_manifests()

    # Export individual .csv / .md / .tex tables
    runs_df.to_csv(TABLES_DIR / "audit_all_runs.csv", index=False, encoding="utf-8")
    export_table(audit_summary_df, "audit_summary", "Integrity Audit Across All Experimental Blocks", "tab:audit")
    export_table(stage_ab_df, "stage_a_vs_stage_b", "Physical Multi-Process Cloud Validation on Kaggle 2xT4 (W=4)", "tab:stage_ab")
    export_table(rq1_rq2_df, "rq1_rq2_summary", "Baseline and Staleness Sweep (RQ1/RQ2) on METR-LA and PEMS-BAY", "tab:rq1_rq2")
    export_table(diag_means_df, "rq1_diagnostics_by_tau_group", "Component-Level Diagnostic Means by Dataset, Schedule, and Group", "tab:rq1_diag")
    export_table(lmm_df, "rq1_lmm_summary", "RQ1 Linear Mixed-Effects Contrasts (Holm-Corrected)", "tab:rq1_lmm")
    export_table(rq2_lmm_sp_df, "rq2_lmm_and_spearman", "RQ2 Nested Mixed-Effects Models and Run-Level Spearman Correlations", "tab:rq2")
    export_table(tuning_df, "tuning_summary", "Reference Hyperparameter Tuning Summary (METR-LA, W=4 Stochastic, 20 Epochs)", "tab:tuning")
    export_table(rq3_metr_df, "rq3_metr_la", "RQ3 and Ablation Comparison on METR-LA", "tab:rq3_metr")
    export_table(rq3_pems_df, "rq3_pems_bay", "RQ3 and Ablation Comparison on PEMS-BAY", "tab:rq3_pems")
    export_table(rq3_stats_df, "rq3_stat_tests", "Paired Statistical Hypothesis Tests Across Matched Seeds", "tab:rq3_stats")
    export_table(hw_df, "hw_manifests_summary", "Heterogeneous Compute Environment Manifests Across Experimental Blocks", "tab:hw")

    # Export unified Excel workbook with 8 required sheets + 3 supplementary sheets
    xlsx_path = TABLES_DIR / "Rekap_Hasil_TCC_Kelompok9.xlsx"
    write_excel_workbook(
        [
            ("Audit", audit_summary_df),
            ("StageA_vs_StageB", stage_ab_df),
            ("RQ1_RQ2_Summary", rq1_rq2_df),
            ("RQ1_LMM", lmm_df),
            ("Tuning", tuning_df),
            ("RQ3_METR_LA", rq3_metr_df),
            ("RQ3_PEMS_BAY", rq3_pems_df),
            ("RQ3_StatTests", rq3_stats_df),
            ("RQ2_LMM_Spearman", rq2_lmm_sp_df),
            ("RQ1_Diag_Means", diag_means_df),
            ("HW_Manifests", hw_df),
        ],
        xlsx_path,
    )

    print("=== INTEGRITY AUDIT SUMMARY ===")
    print(audit_summary_df.to_string(index=False))
    print("\n=== STAGE A VS STAGE B (KAGGLE 2xT4, W=4, n=5) ===")
    print(
        stage_ab_df[
            ["method_label", "n_seeds", "test_mae_mean", "test_mae_std", "wall_time_s_mean", "speedup_vs_sync_bsp", "barrier_idle_pct_mean", "throughput_upd_s_mean", "mean_staleness_mean"]
        ].to_string(index=False)
    )
    print("\n=== RQ1/RQ2 SUMMARY ===")
    print(
        rq1_rq2_df[
            ["dataset", "schedule_label", "test_mae_mean", "test_mae_std", "delta_mae_vs_sync", "sd10_val_mae_mean", "spike_count_total", "updates_to_target_mean", "mean_staleness_mean"]
        ].to_string(index=False)
    )
    print("\n=== RQ2 LMM & SPEARMAN ===")
    print(rq2_lmm_sp_df[["analysis", "model_or_scope", "n_obs", "aic", "lrt_vs_prev", "p_value", "r2_marginal", "r2_conditional", "stat_value"]].to_string(index=False))
    print("\n=== TUNING SUMMARY ===")
    print(tuning_df[["method_label", "best_trial_idx", "best_val_mae", "lambda_g1", "lambda_g2", "lambda_g3", "const_g1", "const_g2", "const_g3", "dasgd_w"]].to_string(index=False))
    print("\n=== RQ3 METR-LA (matched_seeds_1_3) ===")
    print(rq3_metr_df[rq3_metr_df["seed_scope"] == "matched_seeds_1_3"][["schedule_label", "method_label", "test_mae_mean", "test_mae_std", "delta_vs_plain_async", "sd10_val_mae_mean", "updates_to_target_mean"]].to_string(index=False))
    print("\n=== RQ3 PEMS-BAY (matched_seeds_1_3) ===")
    print(rq3_pems_df[rq3_pems_df["seed_scope"] == "matched_seeds_1_3"][["schedule_label", "method_label", "test_mae_mean", "test_mae_std", "delta_vs_plain_async", "sd10_val_mae_mean", "updates_to_target_mean"]].to_string(index=False))
    print("\nSaved Excel:", xlsx_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
