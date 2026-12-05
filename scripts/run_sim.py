#!/usr/bin/env python3
"""Unified single-GPU / Colab Pro simulation runner for TCC Group 9 Phase 2 experiments.

Supports all 9 modes of ServerAdamTrainer, both fixed-delay FIFO and event-driven W=4
schedules, optional RQ1/RQ2 component-level diagnostics (N_ev=200), stability metrics,
checkpointing by best val_mae, one-shot held-out test evaluation, --resume skipping,
and automatic env_manifest.json recording.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import scipy
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import (  # noqa: E402
    StandardScaler,
    TrafficDataLoader,
    compute_horizon_metrics,
    load_dataset,
    load_supports,
    prepare_batch,
    sample_fixed_subset,
)
from src.diagnostics import (  # noqa: E402
    ComponentDiagnosticsHook,
    is_diverged,
    sd10_val_mae,
    spike_count,
    updates_to_target,
)
from src.models import build_gwnet, gwnet  # noqa: E402
from src.optimizers import VALID_MODES, ServerAdamTrainer  # noqa: E402
from src.schedules import EventDrivenSchedule, FixedDelayFIFOSchedule  # noqa: E402


def get_host_ram_gb() -> Optional[float]:
    """Return total host RAM in GiB without hard-requiring psutil."""
    try:
        import psutil  # type: ignore

        return round(psutil.virtual_memory().total / (1024**3), 3)
    except Exception:
        pass

    if platform.system() == "Windows":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return round(stat.ullTotalPhys / (1024**3), 3)
        except Exception:
            return None
    else:
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = float(line.split()[1])
                        return round(kb / (1024**2), 3)
        except Exception:
            return None
    return None


def collect_env_manifest(device: torch.device) -> dict[str, Any]:
    """Collect reproducible hardware and software environment metadata."""
    try:
        import pandas as pd

        pandas_version = pd.__version__
    except Exception:
        pandas_version = "not_installed"

    try:
        import statsmodels  # type: ignore

        statsmodels_version = statsmodels.__version__
    except Exception:
        statsmodels_version = "not_installed"

    gpus: list[dict[str, Any]] = []
    cuda_avail = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if cuda_avail else 0
    for idx in range(gpu_count):
        props = torch.cuda.get_device_properties(idx)
        gpus.append(
            {
                "id": idx,
                "name": props.name,
                "total_memory_gb": round(props.total_memory / (1024**3), 3),
                "compute_capability": f"{props.major}.{props.minor}",
            }
        )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "cpu_model": platform.processor() or None,
        "logical_cpu_count": os.cpu_count(),
        "host_ram_total_gb": get_host_ram_gb(),
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpu_count": gpu_count,
        "gpus": gpus,
        "device_resolved": str(device),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pandas_version": pandas_version,
        "statsmodels_version": statsmodels_version,
    }


def write_env_manifest(output_dir: Path, device: torch.device) -> Path:
    """Write ``env_manifest.json`` inside ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "env_manifest.json"
    manifest = collect_env_manifest(device)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device_arg)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    return dev


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_float_list(raw: Optional[str]) -> Optional[list[float]]:
    if raw is None or not raw.strip():
        return None
    parts = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip()]
    return [float(p) for p in parts]


def _sanitize_token(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(text))


def make_run_id(
    dataset: str,
    method: str,
    schedule: str,
    tau: int,
    seed: int,
) -> str:
    """Build a collision-free run identifier per (dataset, method, schedule, tau, seed)."""
    return (
        f"{_sanitize_token(dataset)}__{_sanitize_token(method)}"
        f"__{_sanitize_token(schedule)}__tau{int(tau)}__seed{int(seed)}"
    )


def load_default_model_config() -> dict[str, Any]:
    cfg_path = REPO_ROOT / "configs" / "experiment_matrix.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8")).get("model", {})
    return {
        "blocks": 4,
        "layers_per_block": 2,
        "in_dim": 2,
        "out_dim": 12,
        "hidden_dim": 32,
        "residual_channels": 32,
        "dilation_channels": 32,
        "skip_channels": 256,
        "end_channels": 512,
        "kernel_size": 2,
        "diffusion_order": 2,
        "node_emb_dim": 10,
        "dropout": 0.3,
        "gcn_bool": True,
        "addaptadj": True,
    }


def evaluate_loader(
    model: gwnet,
    loader: TrafficDataLoader,
    scaler: StandardScaler,
    device: torch.device,
    use_amp: bool = False,
) -> dict[str, Any]:
    """Evaluate model in eval() mode; report horizons 3, 6, 12 and unweighted Average (1-12) with MAPE%."""
    model.eval()
    preds_list: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []
    amp_enabled = bool(use_amp) and (device.type == "cuda")

    with torch.no_grad():
        for x_b, y_b in loader.get_iterator():
            x_model, y_speed = prepare_batch(x_b, y_b, device=device)
            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(x_model)  # single internal padding only
                preds_mph = scaler.inverse_transform(out.float().squeeze(-1))
            else:
                out = model(x_model)  # single internal padding only
                preds_mph = scaler.inverse_transform(out.squeeze(-1))  # NEVER inverse_transform y_speed
            preds_list.append(preds_mph.detach())
            labels_list.append(y_speed.detach())

    all_preds = torch.cat(preds_list, dim=0).cpu()
    all_labels = torch.cat(labels_list, dim=0).cpu()
    full = compute_horizon_metrics(
        all_preds,
        all_labels,
        horizons=tuple(range(1, 13)),
        null_val=0.0,
        mape_in_percent=True,
    )

    avg_1_12 = {
        "mae": float(np.mean([full[f"horizon_{h}"]["mae"] for h in range(1, 13)])),
        "rmse": float(np.mean([full[f"horizon_{h}"]["rmse"] for h in range(1, 13)])),
        "mape": float(np.mean([full[f"horizon_{h}"]["mape"] for h in range(1, 13)])),
    }

    return {
        "horizon_3": full["horizon_3"],
        "horizon_6": full["horizon_6"],
        "horizon_12": full["horizon_12"],
        "average_1_12": avg_1_12,
        "average_all": full["average_all"],
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified single-GPU asynchronous Graph WaveNet simulator.")
    p.add_argument("--dataset", type=str, default="METR-LA", choices=["METR-LA", "PEMS-BAY"])
    p.add_argument("--data_dir", type=str, required=True, help="Folder containing train.npz, val.npz, test.npz")
    p.add_argument("--adj_path", type=str, required=True, help="Path to adjacency pickle file")
    p.add_argument("--output_dir", type=str, required=True, help="Directory for output artifacts")
    p.add_argument("--method", type=str, default="sync_adam", choices=list(VALID_MODES))
    p.add_argument("--schedule", type=str, default="fixed", choices=["fixed", "event_driven_w4"])
    p.add_argument("--tau", type=int, default=0, help="Fixed delay tau (used when --schedule fixed)")
    p.add_argument(
        "--speed_ratios",
        type=str,
        default=None,
        help="Optional comma-separated speed ratios for event_driven_w4 (e.g., 1.0,0.85,0.70,0.55)",
    )
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--lambda_g1", type=float, default=0.0)
    p.add_argument("--lambda_g2", type=float, default=0.0)
    p.add_argument("--lambda_g3", type=float, default=0.0)
    p.add_argument("--const_g1", type=float, default=1.0)
    p.add_argument("--const_g2", type=float, default=1.0)
    p.add_argument("--const_g3", type=float, default=1.0)
    p.add_argument("--ga_alpha", type=float, default=1.0)
    p.add_argument("--dasgd_w", type=int, default=None, help="Optional effective W for dasgd damping")
    p.add_argument("--enable_diagnostics", action="store_true")
    p.add_argument("--n_diag_events", type=int, default=200)
    p.add_argument("--sync_baseline_val_mae", type=float, default=None)
    p.add_argument("--resume", action="store_true", help="Skip run if <run_id>_summary.json already exists")
    p.add_argument("--max_train_batches", type=int, default=None, help="Cap batches per epoch (smoke test)")
    p.add_argument("--amp", action="store_true", default=False, help="Enable FP16 autocast on CUDA")
    p.add_argument("--device", type=str, default="auto")
    return p


def run_sim(args: argparse.Namespace, skip_test: bool = False) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_id = make_run_id(args.dataset, args.method, args.schedule, args.tau, args.seed)
    summary_path = out_dir / f"{run_id}_summary.json"

    if args.resume and summary_path.is_file():
        print(f"[RESUME] Skipping completed run: {summary_path}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    set_all_seeds(args.seed)
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    manifest_path = write_env_manifest(out_dir, device)

    data = load_dataset(args.data_dir, batch_size=args.batch_size)
    scaler: StandardScaler = data["scaler"]
    train_loader: TrafficDataLoader = data["train_loader"]
    val_loader: TrafficDataLoader = data["val_loader"]
    test_loader: TrafficDataLoader = data["test_loader"]
    num_nodes = int(data["x_train"].shape[2])

    _, _, supports = load_supports(args.adj_path, adj_type="doubletransition", device=device)
    model_cfg = load_default_model_config()
    model = build_gwnet(model_cfg, num_nodes=num_nodes, supports=supports, device=device)

    speed_ratios = parse_float_list(args.speed_ratios)
    if args.schedule == "fixed":
        schedule: Any = FixedDelayFIFOSchedule(tau=args.tau)
    else:
        schedule = EventDrivenSchedule(
            num_workers=4,
            speed_ratios=speed_ratios,
            seed=args.seed,
        )

    use_amp = bool(getattr(args, "amp", False))
    trainer = ServerAdamTrainer(
        model=model,
        scaler=scaler,
        mode=args.method,
        schedule=schedule,
        lr=args.lr,
        weight_decay=args.weight_decay,
        gradient_clip_norm=args.grad_clip,
        global_lambda=args.lambda_g1,
        group_lambdas={"G1": args.lambda_g1, "G2": args.lambda_g2, "G3": args.lambda_g3},
        group_multipliers={"G1": args.const_g1, "G2": args.const_g2, "G3": args.const_g3},
        ga_alpha=args.ga_alpha,
        num_workers=args.dasgd_w,
        device=device,
        use_amp=use_amp,
        track_c_running=(args.method == "adam_ga" or bool(args.enable_diagnostics)),
    )

    batches_per_epoch = (
        min(len(train_loader), args.max_train_batches)
        if args.max_train_batches is not None
        else len(train_loader)
    )
    est_total_updates = max(1, int(args.epochs) * batches_per_epoch)

    diag_hook: Optional[ComponentDiagnosticsHook] = None
    if args.enable_diagnostics:
        probe_x, probe_y, _ = sample_fixed_subset(
            data["x_val"], data["y_val"], num_samples=min(64, len(data["x_val"])), seed=args.seed * 1000 + 1
        )
        val_sub_x, val_sub_y, _ = sample_fixed_subset(
            data["x_val"], data["y_val"], num_samples=min(1024, len(data["x_val"])), seed=args.seed * 1000 + 2
        )
        diag_hook = ComponentDiagnosticsHook(
            probe_x=probe_x,
            probe_y=probe_y,
            val_subset_x=val_sub_x,
            val_subset_y=val_sub_y,
            enable_diagnostics=True,
            total_updates=est_total_updates,
            num_events=args.n_diag_events,
            eval_batch_size=args.batch_size,
            metadata={
                "run_id": run_id,
                "dataset": args.dataset,
                "schedule": args.schedule,
                "mode": args.method,
                "seed": args.seed,
                "tau_config": args.tau if args.schedule == "fixed" else "event_driven_w4",
            },
        )

    best_val_mae = float("inf")
    best_epoch = 0
    ckpt_path = out_dir / f"{run_id}_best.pt"
    history_rows: list[dict[str, Any]] = []
    val_mae_hist: list[float] = []
    updates_hist: list[int] = []

    run_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        ep_start = time.perf_counter()
        train_loader.shuffle(seed=args.seed * 10000 + epoch)
        train_losses: list[float] = []

        for batch_idx, (x_b, y_b) in enumerate(train_loader.get_iterator()):
            if args.max_train_batches is not None and batch_idx >= args.max_train_batches:
                break
            res = trainer.step(
                x_b,
                y_b,
                store_batch=args.enable_diagnostics,
                pre_apply_hook=diag_hook,
            )
            if res is not None and res["loss"] is not None:
                train_losses.append(float(res["loss"]))

        if epoch == args.epochs:
            for res in trainer.flush(pre_apply_hook=diag_hook):
                if res["loss"] is not None:
                    train_losses.append(float(res["loss"]))

        val_metrics = evaluate_loader(trainer.model, val_loader, scaler, device, use_amp=use_amp)
        val_avg = val_metrics["average_1_12"]
        val_mae = float(val_avg["mae"])
        val_rmse = float(val_avg["rmse"])
        val_mape = float(val_avg["mape"])
        train_mae = float(np.mean(train_losses)) if train_losses else float("nan")
        ep_time = time.perf_counter() - ep_start

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"[EP {epoch}/{args.epochs}] train_mae={train_mae:.4f} val_mae={val_mae:.4f} time={ep_time:.2f}s",
                flush=True,
            )

        val_mae_hist.append(val_mae)
        updates_hist.append(int(trainer.server_step))
        history_rows.append(
            {
                "epoch": epoch,
                "server_updates": int(trainer.server_step),
                "train_mae": round(train_mae, 6) if math.isfinite(train_mae) else train_mae,
                "val_mae": round(val_mae, 6),
                "val_rmse": round(val_rmse, 6),
                "val_mape": round(val_mape, 6),
                "epoch_time_s": round(ep_time, 4),
            }
        )

        if math.isfinite(val_mae) and val_mae < best_val_mae:
            best_val_mae = val_mae
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": trainer.model.state_dict(),
                    "epoch": epoch,
                    "server_updates": int(trainer.server_step),
                    "val_mae": val_mae,
                    "scaler": scaler.to_dict(),
                },
                ckpt_path,
            )

    total_wall_s = time.perf_counter() - run_start

    # Write per-epoch history CSV
    history_path = out_dir / f"{run_id}_history.csv"
    hist_fields = [
        "epoch",
        "server_updates",
        "train_mae",
        "val_mae",
        "val_rmse",
        "val_mape",
        "epoch_time_s",
    ]
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=hist_fields)
        writer.writeheader()
        writer.writerows(history_rows)

    # Evaluate once on held-out test set using best validation checkpoint
    test_metrics: Optional[dict[str, Any]] = None
    if not skip_test:
        if ckpt_path.is_file():
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            trainer.model.load_state_dict(ckpt["model_state_dict"])
        test_metrics = evaluate_loader(trainer.model, test_loader, scaler, device, use_amp=use_amp)

    # Compute stability & update-efficiency metrics (Section IV-C)
    baseline_ref = args.sync_baseline_val_mae
    if baseline_ref is None and args.method == "sync_adam" and math.isfinite(best_val_mae):
        baseline_ref = best_val_mae

    stability_metrics: dict[str, Any] = {
        "sd10_val_mae": sd10_val_mae(val_mae_hist),
        "spike_count": spike_count(val_mae_hist),
        "is_diverged": (
            is_diverged(val_mae_hist, sync_baseline_val_mae=baseline_ref)
            if baseline_ref is not None
            else (not all(math.isfinite(v) for v in val_mae_hist))
        ),
        "updates_to_target": (
            updates_to_target(val_mae_hist, updates_hist, sync_baseline_val_mae=baseline_ref)
            if baseline_ref is not None
            else None
        ),
        "sync_baseline_val_mae_ref": baseline_ref,
    }

    diag_csv_path: Optional[Path] = None
    if diag_hook is not None:
        diag_csv_path = diag_hook.export_csv(out_dir / f"{run_id}_diagnostics.csv")

    resolved_cfg = {
        "run_id": run_id,
        "cli_args": vars(args),
        "num_nodes": num_nodes,
        "model_config": model_cfg,
        "parameter_group_counts": model.parameter_group_counts(),
        "scaler": scaler.to_dict(),
        "device": str(device),
    }
    resolved_path = out_dir / f"resolved_{run_id}.json"
    resolved_path.write_text(json.dumps(resolved_cfg, indent=2), encoding="utf-8")

    summary: dict[str, Any] = {
        "run_id": run_id,
        "dataset": args.dataset,
        "method": args.method,
        "schedule": args.schedule,
        "tau": args.tau if args.schedule == "fixed" else None,
        "seed": args.seed,
        "epochs": args.epochs,
        "total_server_updates": int(trainer.server_step),
        "total_wall_time_s": round(total_wall_s, 4),
        "best_epoch": best_epoch,
        "best_val_mae": best_val_mae,
        "final_val_mae": val_mae_hist[-1] if val_mae_hist else None,
        "staleness_stats": schedule.stats(),
        "stability_metrics": stability_metrics,
        "test_metrics": test_metrics,
        "artifacts": {
            "history_csv": str(history_path),
            "best_checkpoint": str(ckpt_path) if ckpt_path.is_file() else None,
            "diagnostics_csv": str(diag_csv_path) if diag_csv_path is not None else None,
            "resolved_config": str(resolved_path),
            "env_manifest": str(manifest_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    summary = run_sim(args, skip_test=False)
    print(
        f"[DONE] {summary['run_id']} | best_val_mae={summary['best_val_mae']:.4f} | "
        f"updates={summary['total_server_updates']} | wall={summary['total_wall_time_s']:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
