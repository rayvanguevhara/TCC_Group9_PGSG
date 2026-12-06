#!/usr/bin/env python3
"""Real multi-process Parameter Server + W-worker runner for Kaggle 2xT4 (and CPU fallback).

Uses ``torch.multiprocessing`` (``spawn``) with 1 Parameter Server process and ``W = 4``
worker processes (automatically placing 2 workers on ``cuda:0`` and 2 on ``cuda:1`` when
2 GPUs are available, or falling back to 1 GPU / CPU).

Supports ``sync_bsp``, ``plain_async``, and ``pgsg_adam``, measuring real wall-clock
``barrier_idle_fraction``, ``throughput_updates_per_s``, ``wall_clock_time_to_target_s``,
and empirical ``staleness`` histograms for calibrating ``src/schedules/event_driven.py``.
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
import torch.multiprocessing as mp
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sim import (  # noqa: E402
    evaluate_loader,
    load_default_model_config,
    make_run_id,
    parse_float_list,
    set_all_seeds,
    write_env_manifest,
)
from src.data import (  # noqa: E402
    StandardScaler,
    load_dataset,
    load_supports,
    masked_mae,
    prepare_batch,
)
from src.models import build_gwnet  # noqa: E402
from src.optimizers import ServerAdamTrainer  # noqa: E402
from src.optimizers.server_adam import _clip_grad_dict_  # noqa: E402
from src.schedules import GradientPacket, summarize_staleness  # noqa: E402


KAGGLE_METHODS: tuple[str, ...] = ("sync_bsp", "plain_async", "pgsg_adam")


def assign_devices(
    num_workers: int, device_arg: str = "auto"
) -> tuple[torch.device, list[str]]:
    """Assign Parameter Server and W worker devices (2+2 across cuda:0/cuda:1 when 2+ GPUs exist)."""
    if device_arg == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu"), ["cpu"] * num_workers

    if device_arg == "auto":
        n_gpu = torch.cuda.device_count()
        if n_gpu >= 2:
            server_dev = torch.device("cuda:0")
            worker_devs = [f"cuda:{w % 2}" for w in range(num_workers)]
            return server_dev, worker_devs
        return torch.device("cuda:0"), ["cuda:0"] * num_workers

    dev = torch.device(device_arg)
    return dev, [str(dev)] * num_workers


def _snapshot_to_cpu(
    trainer: ServerAdamTrainer,
) -> tuple[int, dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]]]:
    snap = trainer.capture_snapshot()
    params_cpu = {k: v.detach().cpu() for k, v in snap.params.items()}
    bn_cpu = {
        bn_k: {bk: bv.detach().cpu() for bk, bv in bdict.items()}
        for bn_k, bdict in snap.bn_buffers.items()
    }
    return snap.version, params_cpu, bn_cpu


def _worker_process_main(
    worker_id: int,
    device_str: str,
    data_dir: str,
    adj_path: str,
    model_cfg: dict[str, Any],
    grad_clip: Optional[float],
    slowdown_factor: float,
    seed: int,
    task_queue: Any,
    result_queue: Any,
) -> None:
    """Top-level spawn-safe worker loop computing gradients on assigned mini-batches."""
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    set_all_seeds(seed + 1000 * (worker_id + 1))
    device = torch.device(device_str)
    if device.type == "cpu":
        torch.set_num_threads(1)

    data = load_dataset(data_dir, batch_size=64)
    x_train = data["x_train"]
    y_train = data["y_train"]
    scaler: StandardScaler = data["scaler"]
    num_nodes = int(x_train.shape[2])

    _, _, supports = load_supports(adj_path, adj_type="doubletransition", device=device)
    model = build_gwnet(model_cfg, num_nodes=num_nodes, supports=supports, device=device)
    param_map = {n: p for n, p in model.named_parameters() if p.requires_grad}
    bn_modules = {n: m for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)}

    result_queue.put(("READY", worker_id))

    while True:
        msg = task_queue.get()
        cmd = msg[0]
        if cmd == "STOP":
            break
        if cmd != "STEP":
            continue

        _, snap_ver, batch_indices, params_cpu, bn_cpu = msg
        t0 = time.perf_counter()

        with torch.no_grad():
            for name, p in param_map.items():
                p.copy_(params_cpu[name].to(device=device, dtype=p.dtype))
            for bn_name, mod in bn_modules.items():
                bufs = bn_cpu.get(bn_name, {})
                if mod.running_mean is not None and "running_mean" in bufs:
                    mod.running_mean.copy_(bufs["running_mean"].to(device=device))
                if mod.running_var is not None and "running_var" in bufs:
                    mod.running_var.copy_(bufs["running_var"].to(device=device))
                if mod.num_batches_tracked is not None and "num_batches_tracked" in bufs:
                    mod.num_batches_tracked.copy_(bufs["num_batches_tracked"].to(device=device))

        model.train()
        model.zero_grad(set_to_none=True)

        bn_stats_cpu: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        handles: list[Any] = []

        def _make_hook(lname: str):
            def _hook(_m: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                inp = inputs[0]
                with torch.no_grad():
                    n_el = inp.shape[0] * inp.shape[2] * inp.shape[3]
                    bm = inp.mean(dim=(0, 2, 3)).detach().cpu().clone()
                    bv = inp.var(dim=(0, 2, 3), unbiased=(n_el > 1)).detach().cpu().clone()
                    bn_stats_cpu[lname] = (bm, bv)

            return _hook

        try:
            for bn_name, mod in bn_modules.items():
                handles.append(mod.register_forward_pre_hook(_make_hook(bn_name)))

            x_b = x_train[batch_indices]
            y_b = y_train[batch_indices]
            x_model, y_speed = prepare_batch(x_b, y_b, device=device)
            out = model(x_model)  # single internal padding
            preds_mph = scaler.inverse_transform(out.squeeze(-1))  # NEVER inverse_transform y
            loss = masked_mae(preds_mph, y_speed, null_val=0.0)
            loss.backward()
        finally:
            for h in handles:
                h.remove()

        grads_cpu: dict[str, torch.Tensor] = {}
        for name, p in param_map.items():
            if p.grad is None:
                raise RuntimeError(f"Worker {worker_id} parameter '{name}' had grad=None.")
            grads_cpu[name] = p.grad.detach().cpu().clone()

        _clip_grad_dict_(grads_cpu, grad_clip)

        compute_s = time.perf_counter() - t0
        if slowdown_factor > 1.0:
            time.sleep((slowdown_factor - 1.0) * compute_s)
            compute_s = time.perf_counter() - t0

        result_queue.put(
            (
                "RESULT",
                worker_id,
                int(snap_ver),
                grads_cpu,
                bn_stats_cpu,
                float(loss.item()),
                float(compute_s),
            )
        )


def _build_epoch_batches(
    num_samples: int,
    batch_size: int,
    seed: int,
    max_train_batches: Optional[int],
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(num_samples)
    batches: list[np.ndarray] = []
    for start in range(0, num_samples, batch_size):
        batches.append(order[start : start + batch_size])
        if max_train_batches is not None and len(batches) >= max_train_batches:
            break
    return batches


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real multi-process Parameter Server + W workers (Kaggle 2xT4).")
    p.add_argument("--dataset", type=str, default="METR-LA", choices=["METR-LA", "PEMS-BAY"])
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--adj_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--method", type=str, required=True, choices=list(KAGGLE_METHODS))
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--lambda_g1", type=float, default=0.0)
    p.add_argument("--lambda_g2", type=float, default=0.0)
    p.add_argument("--lambda_g3", type=float, default=0.0)
    p.add_argument(
        "--worker_slowdown",
        type=str,
        default=None,
        help="Optional comma-separated slowdown multipliers per worker (e.g., 1.0,1.1,1.3,1.8)",
    )
    p.add_argument("--target_val_mae", type=float, default=None)
    p.add_argument("--max_train_batches", type=int, default=None)
    p.add_argument("--device", type=str, default="auto")
    return p


def run_kaggle_async(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(args.seed)

    server_dev, worker_devs = assign_devices(args.num_workers, args.device)
    manifest_path = write_env_manifest(out_dir, server_dev)

    slowdowns = parse_float_list(args.worker_slowdown)
    if slowdowns is None:
        slowdowns = [1.0] * args.num_workers
    elif len(slowdowns) != args.num_workers:
        raise ValueError(
            f"len(worker_slowdown) ({len(slowdowns)}) must equal num_workers ({args.num_workers})."
        )

    data = load_dataset(args.data_dir, batch_size=args.batch_size)
    scaler: StandardScaler = data["scaler"]
    val_loader = data["val_loader"]
    test_loader = data["test_loader"]
    num_train_samples = int(len(data["x_train"]))
    num_nodes = int(data["x_train"].shape[2])

    _, _, supports = load_supports(args.adj_path, adj_type="doubletransition", device=server_dev)
    model_cfg = load_default_model_config()
    model = build_gwnet(model_cfg, num_nodes=num_nodes, supports=supports, device=server_dev)

    trainer_mode = {
        "sync_bsp": "sync_adam",
        "plain_async": "plain_async_adam",
        "pgsg_adam": "pgsg_adam",
    }[args.method]

    trainer = ServerAdamTrainer(
        model=model,
        scaler=scaler,
        mode=trainer_mode,
        schedule=None,
        lr=args.lr,
        weight_decay=args.weight_decay,
        gradient_clip_norm=args.grad_clip,
        group_lambdas={"G1": args.lambda_g1, "G2": args.lambda_g2, "G3": args.lambda_g3},
        num_workers=args.num_workers,
        device=server_dev,
    )

    run_id = make_run_id(args.dataset, args.method, f"mp_w{args.num_workers}", 0, args.seed)
    ckpt_path = out_dir / f"{run_id}_best.pt"

    ctx = mp.get_context("spawn")
    task_queues = [ctx.Queue() for _ in range(args.num_workers)]
    result_queue = ctx.Queue()
    workers: list[Any] = []

    for w in range(args.num_workers):
        proc = ctx.Process(
            target=_worker_process_main,
            args=(
                w,
                worker_devs[w],
                str(args.data_dir),
                str(args.adj_path),
                model_cfg,
                args.grad_clip,
                float(slowdowns[w]),
                args.seed,
                task_queues[w],
                result_queue,
            ),
        )
        proc.start()
        workers.append(proc)

    total_idle_worker_s = 0.0
    total_round_worker_s = 0.0
    total_train_wall_s = 0.0
    wall_clock_time_to_target_s: Optional[float] = None
    applied_staleness: list[int] = []
    epoch_history: list[dict[str, Any]] = []
    best_val_mae = float("inf")
    best_epoch = 0

    try:
        # Wait until all workers finish loading data & model
        ready_count = 0
        while ready_count < args.num_workers:
            msg = result_queue.get(timeout=120)
            if msg[0] == "READY":
                ready_count += 1

        for epoch in range(1, args.epochs + 1):
            batches = _build_epoch_batches(
                num_samples=num_train_samples,
                batch_size=args.batch_size,
                seed=args.seed * 10000 + epoch,
                max_train_batches=args.max_train_batches,
            )
            ep_losses: list[float] = []
            ep_train_start = time.perf_counter()

            if args.method == "sync_bsp":
                # Bulk Synchronous Parallel: dispatch up to W batches concurrently, barrier-average
                cursor = 0
                while cursor < len(batches):
                    round_batches = batches[cursor : cursor + args.num_workers]
                    cursor += len(round_batches)
                    active_w = len(round_batches)

                    snap_ver, params_cpu, bn_cpu = _snapshot_to_cpu(trainer)
                    t_dispatch = time.perf_counter()
                    for w_idx, b_idx in enumerate(round_batches):
                        task_queues[w_idx].put(("STEP", snap_ver, b_idx, params_cpu, bn_cpu))

                    arrivals: list[tuple[float, dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, torch.Tensor]], float]] = []
                    for _ in range(active_w):
                        _, _, _, grads_cpu, bn_stats_cpu, loss_val, _ = result_queue.get(timeout=300)
                        t_arr = time.perf_counter()
                        arrivals.append((t_arr, grads_cpu, bn_stats_cpu, loss_val))
                        ep_losses.append(loss_val)

                    t_barrier_end = max(a[0] for a in arrivals)
                    round_dur = max(1e-9, t_barrier_end - t_dispatch)
                    total_round_worker_s += active_w * round_dur
                    total_idle_worker_s += sum(t_barrier_end - a[0] for a in arrivals)

                    # Average gradients and BN stats across active workers
                    avg_grads: dict[str, torch.Tensor] = {}
                    for name in arrivals[0][1]:
                        avg_grads[name] = sum(a[1][name] for a in arrivals) / float(active_w)

                    avg_bn: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
                    for bn_name in arrivals[0][2]:
                        bm = sum(a[2][bn_name][0] for a in arrivals) / float(active_w)
                        bv = sum(a[2][bn_name][1] for a in arrivals) / float(active_w)
                        avg_bn[bn_name] = (bm, bv)

                    pkt = GradientPacket(
                        worker_id=0,
                        snapshot_version=snap_ver,
                        grads=avg_grads,
                        bn_stats=avg_bn,
                        loss=float(np.mean([a[3] for a in arrivals])),
                    )
                    res = trainer.apply_packet(pkt)
                    applied_staleness.append(int(res["staleness"]))
            else:
                # Real lock-free asynchronous parameter server: all W workers stay busy
                next_batch_idx = 0
                in_flight = 0

                snap_ver, params_cpu, bn_cpu = _snapshot_to_cpu(trainer)
                for w_idx in range(args.num_workers):
                    if next_batch_idx >= len(batches):
                        break
                    task_queues[w_idx].put(("STEP", snap_ver, batches[next_batch_idx], params_cpu, bn_cpu))
                    next_batch_idx += 1
                    in_flight += 1

                while in_flight > 0:
                    _, w_id, pkt_snap_ver, grads_cpu, bn_stats_cpu, loss_val, _ = result_queue.get(timeout=300)
                    in_flight -= 1
                    ep_losses.append(loss_val)

                    pkt = GradientPacket(
                        worker_id=int(w_id),
                        snapshot_version=int(pkt_snap_ver),
                        grads=grads_cpu,
                        bn_stats=bn_stats_cpu,
                        loss=float(loss_val),
                    )
                    res = trainer.apply_packet(pkt)
                    applied_staleness.append(int(res["staleness"]))

                    if next_batch_idx < len(batches):
                        cur_ver, cur_params_cpu, cur_bn_cpu = _snapshot_to_cpu(trainer)
                        task_queues[w_id].put(
                            ("STEP", cur_ver, batches[next_batch_idx], cur_params_cpu, cur_bn_cpu)
                        )
                        next_batch_idx += 1
                        in_flight += 1

            ep_train_s = time.perf_counter() - ep_train_start
            total_train_wall_s += ep_train_s

            val_metrics = evaluate_loader(trainer.model, val_loader, scaler, server_dev)
            val_avg = val_metrics["average_1_12"]
            val_mae = float(val_avg["mae"])

            if (
                args.target_val_mae is not None
                and wall_clock_time_to_target_s is None
                and math.isfinite(val_mae)
                and val_mae <= args.target_val_mae
            ):
                wall_clock_time_to_target_s = round(total_train_wall_s, 4)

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

            epoch_history.append(
                {
                    "epoch": epoch,
                    "server_updates": int(trainer.server_step),
                    "train_mae": round(float(np.mean(ep_losses)), 6) if ep_losses else float("nan"),
                    "val_mae": round(val_mae, 6),
                    "val_rmse": round(float(val_avg["rmse"]), 6),
                    "val_mape": round(float(val_avg["mape"]), 6),
                    "train_wall_s": round(ep_train_s, 4),
                }
            )
            print(
                f"[KAGGLE EP] {args.method} seed={args.seed} | "
                f"ep {epoch:03d}/{args.epochs} | "
                f"val_mae={val_mae:.4f} (best={best_val_mae:.4f}) | "
                f"ep_s={ep_train_s:.1f}s | total_s={total_train_wall_s:.1f}s",
                flush=True,
            )
    finally:
        for q in task_queues:
            try:
                q.put(("STOP",))
            except Exception:
                pass
        for proc in workers:
            proc.join(timeout=30)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)

    # Reload best checkpoint and evaluate once on held-out test set
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=server_dev, weights_only=False)
        trainer.model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = evaluate_loader(trainer.model, test_loader, scaler, server_dev)

    # Staleness summary + percentiles + histogram CSV
    st_summary = summarize_staleness(applied_staleness)
    if applied_staleness:
        arr_st = np.asarray(applied_staleness, dtype=np.float64)
        st_summary["p50"] = float(np.percentile(arr_st, 50))
        st_summary["p95"] = float(np.percentile(arr_st, 95))
    else:
        st_summary["p50"] = 0.0
        st_summary["p95"] = 0.0

    hist_path = out_dir / f"{run_id}_staleness_hist.csv"
    total_cnt = max(1, int(st_summary["count"]))
    with hist_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["tau", "count", "proportion"])
        writer.writeheader()
        for tau_val, cnt in sorted(st_summary["histogram"].items()):
            writer.writerow(
                {
                    "tau": int(tau_val),
                    "count": int(cnt),
                    "proportion": round(float(cnt) / float(total_cnt), 6),
                }
            )

    barrier_idle_fraction = (
        float(total_idle_worker_s / total_round_worker_s)
        if args.method == "sync_bsp" and total_round_worker_s > 0.0
        else 0.0
    )
    throughput = float(trainer.server_step) / max(1e-9, total_train_wall_s)

    summary: dict[str, Any] = {
        "run_id": run_id,
        "dataset": args.dataset,
        "method": args.method,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "server_device": str(server_dev),
        "worker_devices": worker_devs,
        "worker_slowdown": slowdowns,
        "barrier_idle_fraction": round(barrier_idle_fraction, 6),
        "throughput_updates_per_s": round(throughput, 4),
        "wall_clock_time_to_target_s": wall_clock_time_to_target_s,
        "target_val_mae": args.target_val_mae,
        "total_training_wall_s": round(total_train_wall_s, 4),
        "total_server_updates": int(trainer.server_step),
        "best_epoch": best_epoch,
        "best_val_mae": best_val_mae,
        "staleness_stats": st_summary,
        "test_metrics": test_metrics,
        "epoch_history": epoch_history,
        "artifacts": {
            "staleness_hist_csv": str(hist_path),
            "best_checkpoint": str(ckpt_path) if ckpt_path.is_file() else None,
            "env_manifest": str(manifest_path),
        },
    }

    summary_path = out_dir / f"{run_id}_kaggle_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    summary = run_kaggle_async(args)
    print(
        f"[KAGGLE DONE] {summary['run_id']} | updates={summary['total_server_updates']} | "
        f"throughput={summary['throughput_updates_per_s']:.2f} upd/s | "
        f"idle={summary['barrier_idle_fraction']:.3f} | "
        f"mean_tau={summary['staleness_stats']['mean']:.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
