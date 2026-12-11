#!/usr/bin/env python3
"""RQ1 Linear Mixed-Effects Model (LMM) analysis & automatic GROUP_TIE decision.

Implements the paper's RQ1 protocol (Sections III-E, III-F, MS21, and
configs/experiment_matrix.json):
- Reads ONLY ``*_diagnostics.csv`` and ``*_summary.json`` with ``schedule == "fixed"``.
- Filters diagnostic rows strictly to ``tau > 0`` and ``group in {"G1", "G2", "G3"}``.
- Verifies ``FD == DP`` consistency on ``G1`` and checks for any ``FD <= 0`` before
  applying ``log_FD = np.log(FD)``.
- Fits two Linear Mixed-Effects Models via maximum likelihood (``reml=False``)
  with nested random intercepts ``(1 | run_id) + (1 | run_id:event_idx)``:
    * Model A: ``log_FD ~ C(group, Treatment(reference='G1')) * tau_c`` (+ ``C(dataset)`` if multi-dataset)
    * Model B: ``delta_L_val_std ~ C(group, Treatment(reference='G1')) * tau_c`` (+ ``C(dataset)`` if multi-dataset)
  (with ``tau_c = tau - mean(tau)`` so main-effect contrasts evaluate marginal group
  differences at mean staleness, plus transparent optimizer fallback and additive/CS/RGE checks).
- Computes Holm-Bonferroni adjusted pairwise contrasts (``G1 vs G2``, ``G1 vs G3``, ``G2 vs G3``)
  at ``alpha = 0.05`` and maps the result to a valid ``run_tune.py --group_tie`` string.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

FUNCTIONAL_GROUPS: tuple[str, ...] = ("G1", "G2", "G3")
PAIRS: tuple[tuple[str, str], ...] = (("G1", "G2"), ("G1", "G3"), ("G2", "G3"))
OPTIMIZER_FALLBACKS: tuple[str, ...] = ("lbfgs", "powell", "bfgs", "nm")


def _dataset_prefixes(dataset: str) -> tuple[str, ...]:
    if dataset == "ALL":
        return ("METR-LA", "PEMS-BAY")
    return (dataset,)


def load_rq1_data(
    results_dir: Path,
    dataset: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[str, Any]]:
    """Load fixed-schedule *_summary.json and *_diagnostics.csv files strictly."""
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    prefixes = _dataset_prefixes(dataset)

    sum_files: list[Path] = []
    diag_files: list[Path] = []
    for pref in prefixes:
        sum_files.extend(sorted(results_dir.glob(f"{pref}*_summary.json")))
        diag_files.extend(sorted(results_dir.glob(f"{pref}*_diagnostics.csv")))

    # Deduplicate preserving order
    sum_files = sorted(set(sum_files))
    diag_files = sorted(set(diag_files))

    run_summaries: list[dict[str, Any]] = []
    fixed_run_ids: set[str] = set()
    for sf in sum_files:
        payload = json.loads(sf.read_text(encoding="utf-8"))
        if payload.get("schedule") != "fixed":
            continue
        run_id = str(payload.get("run_id", ""))
        fixed_run_ids.add(run_id)
        run_summaries.append(
            {
                "run_id": run_id,
                "dataset": payload.get("dataset"),
                "method": payload.get("method"),
                "tau": payload.get("tau"),
                "seed": payload.get("seed"),
                "epochs": payload.get("epochs"),
                "total_server_updates": payload.get("total_server_updates"),
                "best_val_mae": payload.get("best_val_mae"),
                "final_val_mae": payload.get("final_val_mae"),
                "is_diverged": (payload.get("stability_metrics") or {}).get("is_diverged"),
            }
        )

    if not diag_files:
        raise FileNotFoundError(
            f"No *_diagnostics.csv files found in {results_dir} for dataset={dataset}."
        )

    frames: list[pd.DataFrame] = []
    for df_path in diag_files:
        part = pd.read_csv(df_path)
        frames.append(part)

    raw_df = pd.concat(frames, ignore_index=True)
    # Ensure plain Python str dtype for patsy compatibility (pandas 3.0+)
    for col in ("run_id", "dataset", "schedule", "mode", "group"):
        if col in raw_df.columns:
            raw_df[col] = raw_df[col].astype(str)

    raw_rows = int(len(raw_df))
    df_fixed = raw_df[raw_df["schedule"] == "fixed"].copy()
    fixed_rows = int(len(df_fixed))
    df_tau_pos = df_fixed[df_fixed["tau"] > 0].copy()
    tau_pos_rows = int(len(df_tau_pos))
    df_func = df_tau_pos[df_tau_pos["group"].isin(FUNCTIONAL_GROUPS)].copy()
    func_rows = int(len(df_func))

    if df_func.empty:
        raise ValueError("No diagnostic observations remain after filtering tau > 0 and G1/G2/G3.")

    # Sanity check: FD on G1 must match DP
    g1_rows = df_func[df_func["group"] == "G1"]
    g1_diff = np.abs(g1_rows["FD"].to_numpy(dtype=np.float64) - g1_rows["DP"].to_numpy(dtype=np.float64))
    g1_dp_max_diff = float(np.nanmax(g1_diff)) if g1_diff.size > 0 else 0.0
    g1_dp_consistent = bool(
        np.allclose(
            g1_rows["FD"].to_numpy(dtype=np.float64),
            g1_rows["DP"].to_numpy(dtype=np.float64),
            rtol=1e-6,
            atol=1e-10,
        )
    )

    # Sanity check: FD <= 0 or non-finite values before np.log(FD)
    fd_vals = df_func["FD"].to_numpy(dtype=np.float64)
    dl_vals = df_func["delta_L_val"].to_numpy(dtype=np.float64)
    fd_nonpos_count = int(np.sum((~np.isfinite(fd_vals)) | (fd_vals <= 0.0)))
    dl_nonfinite_count = int(np.sum(~np.isfinite(dl_vals)))

    valid_mask = np.isfinite(fd_vals) & (fd_vals > 0.0) & np.isfinite(dl_vals)
    df_clean = df_func.loc[valid_mask].copy()
    df_clean["log_FD"] = np.log(df_clean["FD"].to_numpy(dtype=np.float64))

    # Scale delta_L_val by within-dataset SD (Section III-E)
    ds_sds = df_clean.groupby("dataset")["delta_L_val"].transform("std").to_numpy(dtype=np.float64)
    df_clean["delta_L_val_std"] = df_clean["delta_L_val"].to_numpy(dtype=np.float64) / ds_sds
    delta_l_sd_by_dataset = {
        str(ds): float(sd)
        for ds, sd in df_clean.groupby("dataset")["delta_L_val"].std().items()
    }

    # Mean-center tau so group contrasts represent marginal differences at mean(tau)
    tau_mean = float(df_clean["tau"].mean())
    df_clean["tau_c"] = df_clean["tau"].to_numpy(dtype=np.float64) - tau_mean

    audit_info: dict[str, Any] = {
        "summary_files_found": len(sum_files),
        "summary_fixed_runs": len(run_summaries),
        "diagnostics_files_found": len(diag_files),
        "fixed_runs_in_csv": int(df_fixed["run_id"].nunique()),
        "analyzed_runs_tau_gt_0": int(df_clean["run_id"].nunique()),
        "raw_rows": raw_rows,
        "fixed_rows": fixed_rows,
        "tau_gt_0_rows": tau_pos_rows,
        "func_g1_g2_g3_rows": func_rows,
        "final_clean_rows": int(len(df_clean)),
        "fd_nonpositive_or_nonfinite_dropped": fd_nonpos_count,
        "delta_l_nonfinite_dropped": dl_nonfinite_count,
        "g1_fd_equals_dp": g1_dp_consistent,
        "g1_fd_dp_max_abs_diff": g1_dp_max_diff,
        "tau_mean_analyzed": tau_mean,
        "delta_l_val_sd_by_dataset": delta_l_sd_by_dataset,
    }
    return df_clean, run_summaries, audit_info


def fit_mixed_lm_with_fallback(
    df: pd.DataFrame,
    formula: str,
    optimizers: Sequence[str] = OPTIMIZER_FALLBACKS,
) -> tuple[Any, dict[str, Any]]:
    """Fit MixedLM via ML with nested (1|run_id) + (1|run_id:event_idx) and transparent fallback."""
    vc_formula = {"event": "0 + C(event_idx)"}
    attempts: list[dict[str, Any]] = []
    last_fit = None
    last_meta: dict[str, Any] = {}

    for opt in optimizers:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = smf.mixedlm(
                formula=formula,
                data=df,
                groups=df["run_id"],
                re_formula="1",
                vc_formula=vc_formula,
            )
            fit = model.fit(reml=False, method=opt, maxiter=500)

        warn_msgs = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
        converged = bool(getattr(fit, "converged", False))
        meta = {
            "optimizer": opt,
            "converged": converged,
            "llf": float(fit.llf),
            "aic": float(fit.aic),
            "bic": float(fit.bic),
            "nobs": int(fit.nobs),
            "warnings": warn_msgs,
        }
        attempts.append({**meta})
        last_fit = fit
        last_meta = meta
        if converged:
            break

    # Pick best converged attempt (prefer warning-free, else highest log-likelihood)
    converged_attempts = [a for a in attempts if a["converged"]]
    if converged_attempts:
        clean_conv = [a for a in converged_attempts if not a["warnings"]]
        chosen_meta = clean_conv[0] if clean_conv else max(converged_attempts, key=lambda x: x["llf"])
        if chosen_meta["optimizer"] != last_meta.get("optimizer"):
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                last_fit = smf.mixedlm(
                    formula=formula,
                    data=df,
                    groups=df["run_id"],
                    re_formula="1",
                    vc_formula=vc_formula,
                ).fit(reml=False, method=chosen_meta["optimizer"], maxiter=500)
            last_meta = chosen_meta

    assert last_fit is not None
    fe_names = list(last_fit.fe_params.index)
    fe_summary = [
        {
            "term": term,
            "estimate": float(last_fit.fe_params[term]),
            "se": float(last_fit.bse_fe[term]),
            "z_stat": float(last_fit.tvalues[term]),
            "p_value": float(last_fit.pvalues[term]),
        }
        for term in fe_names
    ]

    re_variances = {
        "run_intercept_var": float(last_fit.cov_re.iloc[0, 0]) if last_fit.cov_re.size > 0 else 0.0,
        "event_vc_var": float(last_fit.vcomp[0]) if len(getattr(last_fit, "vcomp", [])) > 0 else 0.0,
        "residual_var": float(last_fit.scale),
    }

    last_meta["formula"] = formula
    last_meta["random_effects"] = "(1 | run_id) + (1 | run_id:event_idx)"
    last_meta["attempts"] = attempts
    last_meta["fixed_effects"] = fe_summary
    last_meta["random_effect_variances"] = re_variances
    return last_fit, last_meta


def compute_holm_contrasts(
    fit: Any,
    model_label: str,
    response_label: str,
    alpha: float = 0.05,
    raw_scale_factor: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Compute G1 vs G2, G1 vs G3, and G2 vs G3 contrasts at tau_c = 0 with Holm correction."""
    fe_params = fit.fe_params
    fe_names = list(fe_params.index)
    cov_all = fit.cov_params()
    cov_fe = cov_all.loc[fe_names, fe_names].to_numpy(dtype=np.float64)
    beta = fe_params.to_numpy(dtype=np.float64)

    term_g2 = next((n for n in fe_names if "[T.G2]" in n and ":" not in n), None)
    term_g3 = next((n for n in fe_names if "[T.G3]" in n and ":" not in n), None)
    if term_g2 is None or term_g3 is None:
        raise KeyError(f"Could not locate G2/G3 main-effect terms in fixed effects: {fe_names}")

    idx_g2 = fe_names.index(term_g2)
    idx_g3 = fe_names.index(term_g3)

    contrast_vecs: dict[tuple[str, str], np.ndarray] = {}
    v12 = np.zeros(len(fe_names), dtype=np.float64)
    v12[idx_g2] = -1.0  # mu_G1 - mu_G2
    contrast_vecs[("G1", "G2")] = v12

    v13 = np.zeros(len(fe_names), dtype=np.float64)
    v13[idx_g3] = -1.0  # mu_G1 - mu_G3
    contrast_vecs[("G1", "G3")] = v13

    v23 = np.zeros(len(fe_names), dtype=np.float64)
    v23[idx_g2] = 1.0
    v23[idx_g3] = -1.0  # mu_G2 - mu_G3
    contrast_vecs[("G2", "G3")] = v23

    rows: list[dict[str, Any]] = []
    p_raw_list: list[float] = []
    for g_a, g_b in PAIRS:
        vec = contrast_vecs[(g_a, g_b)]
        est = float(vec @ beta)
        var = float(vec @ cov_fe @ vec)
        se = math.sqrt(max(0.0, var))
        z_stat = est / se if se > 0.0 else 0.0
        p_raw = float(2.0 * st.norm.sf(abs(z_stat)))
        ci_low = est - 1.959963984540054 * se
        ci_high = est + 1.959963984540054 * se
        p_raw_list.append(p_raw)

        row: dict[str, Any] = {
            "model": model_label,
            "response": response_label,
            "pair": f"{g_a} vs {g_b}",
            "group_a": g_a,
            "group_b": g_b,
            "estimate": est,
            "se": se,
            "z_stat": z_stat,
            "p_raw": p_raw,
            "ci_low_95": ci_low,
            "ci_high_95": ci_high,
        }
        if raw_scale_factor is not None:
            row["estimate_raw"] = est * raw_scale_factor
            row["se_raw"] = se * raw_scale_factor
            row["ci_low_95_raw"] = ci_low * raw_scale_factor
            row["ci_high_95_raw"] = ci_high * raw_scale_factor
        rows.append(row)

    reject, p_holm, _, _ = multipletests(p_raw_list, alpha=alpha, method="holm")
    for row, adj_p, sig in zip(rows, p_holm.tolist(), reject.tolist()):
        row["p_holm"] = float(adj_p)
        row["significant_holm"] = bool(sig)
    return rows


def decide_group_tie(
    contrasts_fd: list[dict[str, Any]],
    contrasts_dl: list[dict[str, Any]],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Apply Section III-F rule: separate iff p_holm < alpha on either log(FD) or delta_L_val."""
    fd_by_pair = {r["pair"]: r for r in contrasts_fd}
    dl_by_pair = {r["pair"]: r for r in contrasts_dl}

    pair_decisions: list[dict[str, Any]] = []
    tied_pairs: list[tuple[str, str]] = []
    for g_a, g_b in PAIRS:
        pair_label = f"{g_a} vs {g_b}"
        p_fd = float(fd_by_pair[pair_label]["p_holm"])
        p_dl = float(dl_by_pair[pair_label]["p_holm"])
        sig_fd = p_fd < alpha
        sig_dl = p_dl < alpha
        separate = sig_fd or sig_dl
        if not separate:
            tied_pairs.append((g_a, g_b))
        pair_decisions.append(
            {
                "pair": pair_label,
                "p_holm_log_fd": p_fd,
                "p_holm_delta_l_val": p_dl,
                "sig_log_fd": sig_fd,
                "sig_delta_l_val": sig_dl,
                "decision": "SEPARATE" if separate else "TIE",
            }
        )

    if len(tied_pairs) == 0:
        group_tie = "none"
    elif len(tied_pairs) == 1:
        g_a, g_b = tied_pairs[0]
        group_tie = f"{g_a}={g_b}"
    else:
        group_tie = "G1=G2=G3"

    return {
        "group_tie": group_tie,
        "alpha": alpha,
        "pair_decisions": pair_decisions,
    }


def compute_descriptive_summary(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute mean/std per tau x group across clean RQ1 observations."""
    rows: list[dict[str, Any]] = []
    for (tau_val, grp), sub in df.groupby(["tau", "group"], sort=True):
        rows.append(
            {
                "tau": int(tau_val),
                "group": str(grp),
                "n_obs": int(len(sub)),
                "FD_mean": float(sub["FD"].mean()),
                "FD_std": float(sub["FD"].std(ddof=1)),
                "log_FD_mean": float(sub["log_FD"].mean()),
                "log_FD_std": float(sub["log_FD"].std(ddof=1)),
                "delta_L_val_mean": float(sub["delta_L_val"].mean()),
                "delta_L_val_std": float(sub["delta_L_val"].std(ddof=1)),
                "CS_mean": float(sub["CS"].mean()),
                "RGE_mean": float(sub["RGE"].mean()),
                "PD_mean": float(sub["PD"].mean()),
                "GAP_mean": float(sub["GAP"].mean()),
            }
        )
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RQ1 LMM statistical analysis & GROUP_TIE decision.")
    p.add_argument("--results_dir", type=str, required=True, help="Directory with *_diagnostics.csv & *_summary.json")
    p.add_argument("--dataset", type=str, default="METR-LA", choices=["METR-LA", "PEMS-BAY", "ALL"])
    p.add_argument("--output_dir", type=str, default="results/analysis")
    p.add_argument("--alpha", type=float, default=0.05)
    return p


def _format_p(p_val: float) -> str:
    if p_val < 1e-4:
        return f"{p_val:.3e}"
    return f"{p_val:.6f}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    results_dir = Path(args.results_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, run_summaries, audit = load_rq1_data(results_dir=results_dir, dataset=args.dataset)
    multi_ds = df["dataset"].nunique() > 1
    ds_term = " + C(dataset)" if multi_ds else ""

    formula_inter = f"C(group, Treatment(reference='G1')) * tau_c{ds_term}"
    formula_add = f"C(group, Treatment(reference='G1')) + tau_c{ds_term}"

    raw_sd_dl: Optional[float] = None
    if not multi_ds:
        raw_sd_dl = next(iter(audit["delta_l_val_sd_by_dataset"].values()))

    # Primary RQ1 models (interaction with centered tau_c -> marginal contrasts at mean tau)
    print("[LMM] Fitting Model A (log_FD)...", flush=True)
    fit_fd, meta_fd = fit_mixed_lm_with_fallback(df, f"log_FD ~ {formula_inter}")
    print("[LMM] Fitting Model B (delta_L_val_std)...", flush=True)
    fit_dl, meta_dl = fit_mixed_lm_with_fallback(df, f"delta_L_val_std ~ {formula_inter}")

    contrasts_fd = compute_holm_contrasts(fit_fd, "Model_A", "log_FD", alpha=args.alpha)
    contrasts_dl = compute_holm_contrasts(
        fit_dl, "Model_B", "delta_L_val_std", alpha=args.alpha, raw_scale_factor=raw_sd_dl
    )
    decision = decide_group_tie(contrasts_fd, contrasts_dl, alpha=args.alpha)

    # Sensitivity check: additive model (no interaction)
    print("[LMM] Fitting additive sensitivity models...", flush=True)
    fit_fd_add, meta_fd_add = fit_mixed_lm_with_fallback(df, f"log_FD ~ {formula_add}")
    fit_dl_add, meta_dl_add = fit_mixed_lm_with_fallback(df, f"delta_L_val_std ~ {formula_add}")
    contrasts_fd_add = compute_holm_contrasts(fit_fd_add, "Model_A_add", "log_FD", alpha=args.alpha)
    contrasts_dl_add = compute_holm_contrasts(
        fit_dl_add, "Model_B_add", "delta_L_val_std", alpha=args.alpha, raw_scale_factor=raw_sd_dl
    )
    decision_add = decide_group_tie(contrasts_fd_add, contrasts_dl_add, alpha=args.alpha)

    # Supplementary RQ1 diagnostics (CS & RGE; reported, not used in GROUP_TIE decision rule)
    print("[LMM] Fitting supplementary CS & RGE models...", flush=True)
    fit_cs, meta_cs = fit_mixed_lm_with_fallback(df, f"CS ~ {formula_inter}")
    fit_rge, meta_rge = fit_mixed_lm_with_fallback(df, f"RGE ~ {formula_inter}")
    contrasts_cs = compute_holm_contrasts(fit_cs, "Model_CS", "CS", alpha=args.alpha)
    contrasts_rge = compute_holm_contrasts(fit_rge, "Model_RGE", "RGE", alpha=args.alpha)

    descriptive = compute_descriptive_summary(df)

    slug = args.dataset.lower().replace("-", "_")
    json_path = out_dir / f"rq1_lmm_{slug}.json"
    csv_path = out_dir / f"rq1_lmm_{slug}.csv"

    # Write CSV contrast table (Model A & Model B primary + additive sensitivity + CS/RGE)
    csv_rows: list[dict[str, Any]] = []
    meta_by_model = {
        "Model_A": meta_fd,
        "Model_B": meta_dl,
        "Model_A_add": meta_fd_add,
        "Model_B_add": meta_dl_add,
        "Model_CS": meta_cs,
        "Model_RGE": meta_rge,
    }
    for row in contrasts_fd + contrasts_dl + contrasts_fd_add + contrasts_dl_add + contrasts_cs + contrasts_rge:
        m_meta = meta_by_model[row["model"]]
        csv_rows.append(
            {
                "model": row["model"],
                "response": row["response"],
                "pair": row["pair"],
                "estimate": row["estimate"],
                "se": row["se"],
                "z_stat": row["z_stat"],
                "p_raw": row["p_raw"],
                "p_holm": row["p_holm"],
                "ci_low_95": row["ci_low_95"],
                "ci_high_95": row["ci_high_95"],
                "estimate_raw": row.get("estimate_raw", ""),
                "se_raw": row.get("se_raw", ""),
                "ci_low_95_raw": row.get("ci_low_95_raw", ""),
                "ci_high_95_raw": row.get("ci_high_95_raw", ""),
                "significant_holm": row["significant_holm"],
                "converged": m_meta["converged"],
                "optimizer": m_meta["optimizer"],
            }
        )

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    full_payload: dict[str, Any] = {
        "dataset": args.dataset,
        "results_dir": str(results_dir),
        "alpha": args.alpha,
        "audit": audit,
        "run_summaries": run_summaries,
        "descriptive_by_tau_group": descriptive,
        "models": {
            "Model_A_log_FD": meta_fd,
            "Model_B_delta_L_val_std": meta_dl,
            "Model_A_additive_sensitivity": meta_fd_add,
            "Model_B_additive_sensitivity": meta_dl_add,
            "Model_CS_supplementary": meta_cs,
            "Model_RGE_supplementary": meta_rge,
        },
        "contrasts": {
            "Model_A_log_FD": contrasts_fd,
            "Model_B_delta_L_val_std": contrasts_dl,
            "Model_A_additive_sensitivity": contrasts_fd_add,
            "Model_B_additive_sensitivity": contrasts_dl_add,
            "Model_CS_supplementary": contrasts_cs,
            "Model_RGE_supplementary": contrasts_rge,
        },
        "group_tie_decision": decision,
        "group_tie_additive_sensitivity": decision_add,
        "artifacts": {
            "json": str(json_path),
            "csv": str(csv_path),
        },
    }
    json_path.write_text(json.dumps(full_payload, indent=2), encoding="utf-8")

    # Terminal summary
    print("=" * 78)
    print(f"RQ1 LMM ANALYSIS SUMMARY — DATASET: {args.dataset}")
    print("=" * 78)
    print(
        f"(a) Runs & Observations: fixed_runs_csv={audit['fixed_runs_in_csv']} | "
        f"analyzed_runs(tau>0)={audit['analyzed_runs_tau_gt_0']} | "
        f"raw_rows={audit['raw_rows']} -> tau>0 & G1/G2/G3={audit['final_clean_rows']} "
        f"(FD<=0 dropped={audit['fd_nonpositive_or_nonfinite_dropped']}, "
        f"G1 FD==DP={audit['g1_fd_equals_dp']}, max_diff={audit['g1_fd_dp_max_abs_diff']:.2e})"
    )
    print("\n(b) LMM Formulas & Convergence:")
    for label, m_meta in (("Model A (log_FD)", meta_fd), ("Model B (delta_L_val_std)", meta_dl)):
        print(
            f"  - {label}: {m_meta['formula']} | RE={m_meta['random_effects']} | "
            f"converged={m_meta['converged']} | opt={m_meta['optimizer']} | "
            f"llf={m_meta['llf']:.2f} | AIC={m_meta['aic']:.2f} | warnings={m_meta['warnings']}"
        )

    for title, c_rows in (
        ("Model A: log(FD) Pairwise Contrasts (Holm-corrected)", contrasts_fd),
        ("Model B: delta_L_val_std Pairwise Contrasts (Holm-corrected)", contrasts_dl),
    ):
        print(f"\n(c) {title}:")
        print(f"  {'Pair':<10} {'Estimate':>11} {'SE':>10} {'z-stat':>10} {'p_raw':>12} {'p_holm':>12} {'95% CI':>25} {'Sig':>5}")
        for r in c_rows:
            ci_str = f"[{r['ci_low_95']:+.4f}, {r['ci_high_95']:+.4f}]"
            print(
                f"  {r['pair']:<10} {r['estimate']:+11.5f} {r['se']:10.5f} {r['z_stat']:+10.3f} "
                f"{_format_p(r['p_raw']):>12} {_format_p(r['p_holm']):>12} {ci_str:>25} {str(r['significant_holm']):>5}"
            )

    print("\n(d) Final GROUP_TIE Decision (Section III-F, alpha=0.05):")
    for pd_row in decision["pair_decisions"]:
        print(
            f"  - {pd_row['pair']}: p_holm(log_FD)={_format_p(pd_row['p_holm_log_fd'])}, "
            f"p_holm(delta_L_val)={_format_p(pd_row['p_holm_delta_l_val'])} -> {pd_row['decision']}"
        )
    print(f"  >>> FINAL GROUP_TIE = '{decision['group_tie']}' (additive sensitivity: '{decision_add['group_tie']}')")
    print(f"  >>> Saved JSON: {json_path}")
    print(f"  >>> Saved CSV : {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
