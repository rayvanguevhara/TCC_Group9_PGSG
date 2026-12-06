#!/usr/bin/env python3
"""Reference hyperparameter tuning on METR-LA stochastic W=4 schedule (N_tune = 12, 20 epochs).

Selects winning hyperparameters strictly by validation MAE (held-out test set is NEVER
evaluated during tuning). Exports ``tuning_<method>_results.csv``,
``best_<method>_params.json``, and ``env_manifest.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sim import (  # noqa: E402
    evaluate_loader,
    load_default_model_config,
    parse_float_list,
    resolve_device,
    set_all_seeds,
    write_env_manifest,
)
from src.data import load_dataset, load_supports  # noqa: E402
from src.models import build_gwnet  # noqa: E402
from src.optimizers import ServerAdamTrainer  # noqa: E402
from src.schedules import EventDrivenSchedule, FixedDelayFIFOSchedule  # noqa: E402


TUNABLE_METHODS: tuple[str, ...] = (
    "global_exp_adam",
    "pgsg_adam",
    "async_const_mult",
    "sync_const_mult",
    "dasgd",
)
LAMBDA_GRID: tuple[float, ...] = (0.0, 0.025, 0.05, 0.1, 0.2, 0.4)
DASGD_W_GRID: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32)
EXPECTED_W4_TAU: float = 3.0


def _apply_group_tie(
    g1: float, g2: float, g3: float, group_tie: str
) -> tuple[float, float, float]:
    tie = group_tie.strip().upper().replace(" ", "")
    if tie in ("", "NONE"):
        return g1, g2, g3
    if tie in ("G2=G3", "G3=G2"):
        return g1, g2, g2
    if tie in ("G1=G2", "G2=G1"):
        return g1, g1, g3
    if tie in ("G1=G3", "G3=G1"):
        return g1, g2, g1
    if tie == "G1=G2=G3":
        return g1, g1, g1
    raise ValueError(
        f"Unsupported group_tie '{group_tie}'. Expected 'none', 'G2=G3', 'G1=G2', 'G1=G3', or 'G1=G2=G3'."
    )


def build_tuning_candidates(
    method: str,
    num_trials: int = 12,
    group_tie: str = "none",
) -> list[dict[str, Any]]:
    """Generate structured tuning candidates adhering to the N_tune = 12 budget."""
    if num_trials <= 0:
        raise ValueError(f"num_trials must be positive, got {num_trials}")

    if method == "global_exp_adam":
        grid_1d = np.linspace(0.0, 0.4, num=num_trials)
        return [
            {
                "lambda_g1": round(float(v), 6),
                "lambda_g2": round(float(v), 6),
                "lambda_g3": round(float(v), 6),
                "const_g1": 1.0,
                "const_g2": 1.0,
                "const_g3": 1.0,
                "dasgd_w": None,
            }
            for v in grid_1d
        ]

    if method == "dasgd":
        w_vals = list(DASGD_W_GRID)
        if num_trials > len(w_vals):
            extra = [int(round(v)) for v in np.linspace(1, 32, num=num_trials)]
            w_vals = extra
        return [
            {
                "lambda_g1": 0.0,
                "lambda_g2": 0.0,
                "lambda_g3": 0.0,
                "const_g1": 1.0,
                "const_g2": 1.0,
                "const_g3": 1.0,
                "dasgd_w": int(w),
            }
            for w in w_vals[:num_trials]
        ]

    # Structured 12-point pool drawn strictly from LAMBDA_GRID = {0, 0.025, 0.05, 0.1, 0.2, 0.4}
    tie_norm = group_tie.strip().upper().replace(" ", "")
    if tie_norm in ("G2=G3", "G3=G2"):
        raw_triples = [
            (0.0, 0.0, 0.0),
            (0.05, 0.05, 0.05),
            (0.1, 0.1, 0.1),
            (0.2, 0.2, 0.2),
            (0.1, 0.025, 0.025),
            (0.2, 0.025, 0.025),
            (0.2, 0.05, 0.05),
            (0.4, 0.05, 0.05),
            (0.4, 0.1, 0.1),
            (0.025, 0.1, 0.1),
            (0.05, 0.2, 0.2),
            (0.1, 0.2, 0.2),
        ]
    else:
        raw_triples = [
            (0.0, 0.0, 0.0),
            (0.05, 0.05, 0.05),
            (0.1, 0.1, 0.1),
            (0.2, 0.2, 0.2),
            (0.2, 0.025, 0.05),
            (0.2, 0.05, 0.025),
            (0.4, 0.05, 0.1),
            (0.4, 0.1, 0.05),
            (0.1, 0.025, 0.2),
            (0.05, 0.2, 0.05),
            (0.025, 0.05, 0.2),
            (0.2, 0.1, 0.025),
        ]

    # Apply requested tie and guarantee uniqueness
    deduped: list[tuple[float, float, float]] = []
    seen: set[tuple[float, float, float]] = set()
    for g1, g2, g3 in raw_triples:
        tied = _apply_group_tie(g1, g2, g3, group_tie)
        if tied not in seen:
            seen.add(tied)
            deduped.append(tied)

    # Top up from Cartesian product of LAMBDA_GRID if tying collapsed duplicates
    if len(deduped) < num_trials:
        for g1 in LAMBDA_GRID:
            for g2 in LAMBDA_GRID:
                for g3 in LAMBDA_GRID:
                    tied = _apply_group_tie(g1, g2, g3, group_tie)
                    if tied not in seen:
                        seen.add(tied)
                        deduped.append(tied)
                    if len(deduped) >= num_trials:
                        break
                if len(deduped) >= num_trials:
                    break
            if len(deduped) >= num_trials:
                break

    candidates: list[dict[str, Any]] = []
    for l1, l2, l3 in deduped[:num_trials]:
        if method == "pgsg_adam":
            candidates.append(
                {
                    "lambda_g1": l1,
                    "lambda_g2": l2,
                    "lambda_g3": l3,
                    "const_g1": 1.0,
                    "const_g2": 1.0,
                    "const_g3": 1.0,
                    "dasgd_w": None,
                }
            )
        else:
            # async_const_mult / sync_const_mult: map LAMBDA_GRID -> c_k = exp(-lambda_k * E[tau]) > 0
            candidates.append(
                {
                    "lambda_g1": l1,
                    "lambda_g2": l2,
                    "lambda_g3": l3,
                    "const_g1": round(math.exp(-l1 * EXPECTED_W4_TAU), 6),
                    "const_g2": round(math.exp(-l2 * EXPECTED_W4_TAU), 6),
                    "const_g3": round(math.exp(-l3 * EXPECTED_W4_TAU), 6),
                    "dasgd_w": None,
                }
            )
    return candidates


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Reference hyperparameter tuning on METR-LA (W=4 stochastic).")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--adj_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--method", type=str, required=True, choices=list(TUNABLE_METHODS))
    p.add_argument("--num_trials", type=int, default=12)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--speed_ratios", type=str, default=None)
    p.add_argument("--group_tie", type=str, default="none")
    p.add_argument("--max_train_batches", type=int, default=None)
    p.add_argument("--amp", action="store_true", default=False, help="Enable FP16 autocast on CUDA")
    p.add_argument("--device", type=str, default="auto")
    return p


def run_tune(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    use_amp = bool(getattr(args, "amp", False))
    manifest_path = write_env_manifest(out_dir, device)

    data = load_dataset(args.data_dir, batch_size=args.batch_size)
    scaler = data["scaler"]
    train_loader = data["train_loader"]
    val_loader = data["val_loader"]
    num_nodes = int(data["x_train"].shape[2])

    _, _, supports = load_supports(args.adj_path, adj_type="doubletransition", device=device)
    model_cfg = load_default_model_config()
    speed_ratios = parse_float_list(args.speed_ratios)
    candidates = build_tuning_candidates(
        method=args.method, num_trials=args.num_trials, group_tie=args.group_tie
    )

    is_sync = args.method == "sync_const_mult"
    schedule_name = "fixed_tau0" if is_sync else "event_driven_w4"

    trial_rows: list[dict[str, Any]] = []
    best_row: Optional[dict[str, Any]] = None

    for trial_idx, cand in enumerate(candidates):
        t0 = time.perf_counter()
        set_all_seeds(args.seed)
        model = build_gwnet(model_cfg, num_nodes=num_nodes, supports=supports, device=device)

        if is_sync:
            schedule: Any = FixedDelayFIFOSchedule(tau=0)
        else:
            schedule = EventDrivenSchedule(
                num_workers=4,
                speed_ratios=speed_ratios,
                seed=args.seed,
            )

        trainer = ServerAdamTrainer(
            model=model,
            scaler=scaler,
            mode=args.method,
            schedule=schedule,
            lr=args.lr,
            weight_decay=args.weight_decay,
            gradient_clip_norm=args.grad_clip,
            global_lambda=cand["lambda_g1"],
            group_lambdas={
                "G1": cand["lambda_g1"],
                "G2": cand["lambda_g2"],
                "G3": cand["lambda_g3"],
            },
            group_multipliers={
                "G1": cand["const_g1"],
                "G2": cand["const_g2"],
                "G3": cand["const_g3"],
            },
            num_workers=cand["dasgd_w"],
            device=device,
            use_amp=use_amp,
        )

        best_val_mae = float("inf")
        final_val_mae = float("inf")
        for epoch in range(1, args.epochs + 1):
            train_loader.shuffle(seed=args.seed * 10000 + epoch)
            for batch_idx, (x_b, y_b) in enumerate(train_loader.get_iterator()):
                if args.max_train_batches is not None and batch_idx >= args.max_train_batches:
                    break
                trainer.step(x_b, y_b)

            if epoch == args.epochs:
                trainer.flush()

            val_metrics = evaluate_loader(trainer.model, val_loader, scaler, device, use_amp=use_amp)
            val_mae = float(val_metrics["average_1_12"]["mae"])
            final_val_mae = val_mae
            if math.isfinite(val_mae) and val_mae < best_val_mae:
                best_val_mae = val_mae

        mean_staleness = float(schedule.stats()["mean"])
        if not is_sync and mean_staleness <= 0.0:
            raise RuntimeError(
                f"Tuning trial {trial_idx} for async method '{args.method}' had mean_staleness={mean_staleness} <= 0."
            )

        elapsed_s = time.perf_counter() - t0
        row = {
            "trial_idx": trial_idx,
            "method": args.method,
            "schedule": schedule_name,
            "group_tie": args.group_tie,
            "lambda_g1": cand["lambda_g1"],
            "lambda_g2": cand["lambda_g2"],
            "lambda_g3": cand["lambda_g3"],
            "const_g1": cand["const_g1"],
            "const_g2": cand["const_g2"],
            "const_g3": cand["const_g3"],
            "dasgd_w": cand["dasgd_w"] if cand["dasgd_w"] is not None else "",
            "best_val_mae": round(best_val_mae, 6),
            "final_val_mae": round(final_val_mae, 6),
            "mean_staleness": round(mean_staleness, 6),
            "total_updates": int(trainer.server_step),
            "elapsed_s": round(elapsed_s, 4),
        }
        trial_rows.append(row)
        print(
            f"[TUNE TRIAL {trial_idx + 1}/{len(candidates)}] {args.method} | "
            f"best_val_mae={best_val_mae:.4f} | mean_tau={mean_staleness:.3f} | "
            f"elapsed={elapsed_s:.1f}s",
            flush=True,
        )
        if best_row is None or best_val_mae < float(best_row["best_val_mae"]):
            best_row = row

    csv_path = out_dir / f"tuning_{args.method}_results.csv"
    fieldnames = list(trial_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(trial_rows)

    assert best_row is not None
    best_payload: dict[str, Any] = {
        "method": args.method,
        "schedule": schedule_name,
        "group_tie": args.group_tie,
        "num_trials": len(trial_rows),
        "epochs": args.epochs,
        "seed": args.seed,
        "use_amp": use_amp,
        "best_trial_idx": int(best_row["trial_idx"]),
        "best_val_mae": float(best_row["best_val_mae"]),
        "mean_staleness": float(best_row["mean_staleness"]),
        "test_set_evaluated": False,
        "best_params": {
            "lambda_g1": float(best_row["lambda_g1"]),
            "lambda_g2": float(best_row["lambda_g2"]),
            "lambda_g3": float(best_row["lambda_g3"]),
            "const_g1": float(best_row["const_g1"]),
            "const_g2": float(best_row["const_g2"]),
            "const_g3": float(best_row["const_g3"]),
            "dasgd_w": int(best_row["dasgd_w"]) if best_row["dasgd_w"] != "" else None,
        },
        "artifacts": {
            "results_csv": str(csv_path),
            "env_manifest": str(manifest_path),
        },
    }
    best_path = out_dir / f"best_{args.method}_params.json"
    best_path.write_text(json.dumps(best_payload, indent=2), encoding="utf-8")
    return best_payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    best = run_tune(args)
    print(
        f"[TUNE DONE] {best['method']} ({best['schedule']}) | "
        f"best_trial={best['best_trial_idx']} | best_val_mae={best['best_val_mae']:.4f} | "
        f"mean_staleness={best['mean_staleness']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
