"""Smoke tests for scripts/run_sim.py, scripts/run_tune.py, scripts/run_kaggle_async.py, and notebooks."""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import run_sim as run_sim_mod  # noqa: E402
from scripts import run_tune as run_tune_mod  # noqa: E402
from src.data import preprocess_dataframe  # noqa: E402


@pytest.fixture(scope="module")
def synthetic_dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Create a tiny preprocessed 8-node dataset + adjacency pickle for fast CPU smoke tests."""
    root = tmp_path_factory.mktemp("synth_runners")
    data_dir = root / "processed"
    adj_path = root / "adj_mx.pkl"

    rng = np.random.default_rng(2026)
    num_timesteps = 100
    num_nodes = 8
    index = pd.date_range("2012-03-01 00:00:00", periods=num_timesteps, freq="5min")
    values = rng.uniform(30.0, 65.0, size=(num_timesteps, num_nodes)).astype(np.float32)
    values[rng.random(values.shape) < 0.08] = 0.0
    cols = [f"s{i}" for i in range(num_nodes)]
    df = pd.DataFrame(values, index=index, columns=cols)

    preprocess_dataframe(
        df=df,
        output_dir=data_dir,
        dataset_name="SYNTH",
        seq_length_x=12,
        seq_length_y=12,
        y_start=1,
        train_ratio=0.7,
        val_ratio=0.1,
        test_ratio=0.2,
        expected_num_nodes=num_nodes,
        compress=False,
    )

    adj = rng.random((num_nodes, num_nodes), dtype=np.float32)
    adj = (adj > 0.6).astype(np.float32) * adj
    np.fill_diagonal(adj, 1.0)
    sensor_id_to_ind = {s: i for i, s in enumerate(cols)}
    with adj_path.open("wb") as f:
        pickle.dump((cols, sensor_id_to_ind, adj), f)

    return data_dir, adj_path


def test_run_sim_smoke_and_resume(
    synthetic_dataset_dir: tuple[Path, Path], tmp_path: Path
) -> None:
    data_dir, adj_path = synthetic_dataset_dir
    out_dir = tmp_path / "sim_out"

    argv = [
        "--dataset", "METR-LA",
        "--data_dir", str(data_dir),
        "--adj_path", str(adj_path),
        "--output_dir", str(out_dir),
        "--method", "sync_adam",
        "--schedule", "fixed",
        "--tau", "0",
        "--seed", "1",
        "--epochs", "1",
        "--batch_size", "4",
        "--max_train_batches", "2",
        "--enable_diagnostics",
        "--n_diag_events", "2",
        "--device", "cpu",
    ]
    rc = run_sim_mod.main(argv)
    assert rc == 0

    run_id = run_sim_mod.make_run_id("METR-LA", "sync_adam", "fixed", 0, 1)
    summary_path = out_dir / f"{run_id}_summary.json"
    history_path = out_dir / f"{run_id}_history.csv"
    resolved_path = out_dir / f"resolved_{run_id}.json"
    manifest_path = out_dir / "env_manifest.json"
    diag_path = out_dir / f"{run_id}_diagnostics.csv"
    ckpt_path = out_dir / f"{run_id}_best.pt"

    for p in (summary_path, history_path, resolved_path, manifest_path, diag_path, ckpt_path):
        assert p.is_file(), f"Missing expected artifact: {p}"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["total_server_updates"] == 2
    assert set(summary["test_metrics"].keys()) >= {"horizon_3", "horizon_6", "horizon_12", "average_1_12"}
    assert summary["test_metrics"]["average_1_12"]["mae"] > 0.0
    assert summary["test_metrics"]["average_1_12"]["mape"] > 0.0
    assert "sd10_val_mae" in summary["stability_metrics"]

    hist_df = pd.read_csv(history_path)
    assert list(hist_df.columns) == [
        "epoch", "server_updates", "train_mae", "val_mae", "val_rmse", "val_mape", "epoch_time_s"
    ]
    assert len(hist_df) == 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("os", "logical_cpu_count", "python_version", "pytorch_version", "numpy_version", "scipy_version"):
        assert key in manifest

    # Verify --resume skips re-running completed run
    mtime_before = summary_path.stat().st_mtime_ns
    time.sleep(0.05)
    rc2 = run_sim_mod.main(argv + ["--resume"])
    assert rc2 == 0
    assert summary_path.stat().st_mtime_ns == mtime_before


def test_run_tune_smoke_event_driven_w4(
    synthetic_dataset_dir: tuple[Path, Path], tmp_path: Path
) -> None:
    data_dir, adj_path = synthetic_dataset_dir
    out_dir = tmp_path / "tune_out"

    argv = [
        "--data_dir", str(data_dir),
        "--adj_path", str(adj_path),
        "--output_dir", str(out_dir),
        "--method", "pgsg_adam",
        "--num_trials", "2",
        "--epochs", "1",
        "--batch_size", "4",
        "--seed", "1",
        "--group_tie", "G2=G3",
        "--max_train_batches", "2",
        "--device", "cpu",
    ]
    rc = run_tune_mod.main(argv)
    assert rc == 0

    csv_path = out_dir / "tuning_pgsg_adam_results.csv"
    best_path = out_dir / "best_pgsg_adam_params.json"
    manifest_path = out_dir / "env_manifest.json"
    assert csv_path.is_file()
    assert best_path.is_file()
    assert manifest_path.is_file()

    df = pd.read_csv(csv_path)
    assert len(df) == 2
    assert (df["mean_staleness"] > 0.0).all()
    assert (df["lambda_g2"] == df["lambda_g3"]).all()

    best = json.loads(best_path.read_text(encoding="utf-8"))
    assert best["schedule"] == "event_driven_w4"
    assert best["mean_staleness"] > 0.0
    assert best["test_set_evaluated"] is False
    assert best["best_params"]["lambda_g2"] == best["best_params"]["lambda_g3"]


@pytest.mark.parametrize("method", ["sync_bsp", "plain_async", "pgsg_adam"])
def test_run_kaggle_async_smoke_sync_and_async(
    synthetic_dataset_dir: tuple[Path, Path], tmp_path: Path, method: str
) -> None:
    data_dir, adj_path = synthetic_dataset_dir
    out_dir = tmp_path / f"kaggle_{method}"

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "run_kaggle_async.py"),
        "--dataset", "METR-LA",
        "--data_dir", str(data_dir),
        "--adj_path", str(adj_path),
        "--output_dir", str(out_dir),
        "--method", method,
        "--num_workers", "2",
        "--seed", "1",
        "--epochs", "1",
        "--batch_size", "4",
        "--max_train_batches", "2",
        "--lambda_g1", "0.1",
        "--lambda_g2", "0.05",
        "--lambda_g3", "0.05",
        "--device", "cpu",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    run_id = run_sim_mod.make_run_id("METR-LA", method, "mp_w2", 0, 1)
    summary_path = out_dir / f"{run_id}_kaggle_summary.json"
    hist_path = out_dir / f"{run_id}_staleness_hist.csv"
    assert summary_path.is_file()
    assert hist_path.is_file()
    assert (out_dir / "env_manifest.json").is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert 0.0 <= summary["barrier_idle_fraction"] <= 1.0
    if method != "sync_bsp":
        assert summary["barrier_idle_fraction"] == 0.0
    assert summary["throughput_updates_per_s"] > 0.0
    for key in ("mean", "std", "max", "p50", "p95", "histogram"):
        assert key in summary["staleness_stats"]
    assert set(summary["test_metrics"].keys()) >= {"horizon_3", "horizon_6", "horizon_12", "average_1_12"}

    hist_df = pd.read_csv(hist_path)
    assert list(hist_df.columns) == ["tau", "count", "proportion"]
    assert hist_df["count"].sum() == summary["total_server_updates"]


def test_notebooks_valid_json_and_thin() -> None:
    for nb_name in ("colab_runner.ipynb", "kaggle_2xt4.ipynb"):
        nb_path = REPO_ROOT / "notebooks" / nb_name
        assert nb_path.is_file()
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 4
        full_src = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
        assert "class gwnet" not in full_src
        assert "class ServerAdamTrainer" not in full_src
