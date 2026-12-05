"""Leak-free chronological preprocessing for METR-LA and PEMS-BAY traffic datasets.

Protocol guarantees (aligned with Phase 1 paper Sections III-IV):
1. Chronological 70% / 10% / 20% train / val / test split with 12-to-12 sequence windows.
2. Z-score normalization is fit PURELY on the training split input speed channel
   ``x_train[..., 0]`` and applied ONLY to input speed channel ``x[..., 0]`` across splits.
3. Input ``time_in_day`` (``x[..., 1]``) and all target arrays ``y`` remain in original
   scale (mph / fraction of day) without normalization round-trips, guaranteeing that
   missing speed readings ``0.0`` remain bit-exact ``0.0`` in float32.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd


def _decode_bytes(values: np.ndarray) -> list[str]:
    return [v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in values]


def _read_pytables_with_h5py(h5_path: Path, key: Optional[str] = None) -> pd.DataFrame:
    """Fallback HDF5 reader for pandas/PyTables files when PyTables (`tables`) is absent."""
    import h5py

    with h5py.File(h5_path, "r") as f:
        top_keys = list(f.keys())
        if not top_keys:
            raise ValueError(f"HDF5 file is empty: {h5_path}")

        target_key = key if key is not None else top_keys[0]
        if target_key not in f:
            raise KeyError(f"Key '{target_key}' not found in {h5_path}. Available keys: {top_keys}")

        node = f[target_key]
        if isinstance(node, h5py.Group) and "block0_values" in node and "axis1" in node:
            values = np.asarray(node["block0_values"][:])
            axis0 = _decode_bytes(np.asarray(node["axis0"][:]))
            axis1_raw = np.asarray(node["axis1"][:])
            if values.shape == (len(axis0), len(axis1_raw)) and len(axis0) != len(axis1_raw):
                values = values.T
            index = pd.DatetimeIndex(pd.to_datetime(axis1_raw, unit="ns"))
            return pd.DataFrame(values, index=index, columns=axis0)

        if isinstance(node, h5py.Group) and "speed" in node and "timestamps" in node:
            values = np.asarray(node["speed"][:])
            ts_raw = np.asarray(node["timestamps"][:])
            index = pd.DatetimeIndex(pd.to_datetime(ts_raw))
            columns = (
                _decode_bytes(np.asarray(node["columns"][:]))
                if "columns" in node
                else [str(i) for i in range(values.shape[1])]
            )
            return pd.DataFrame(values, index=index, columns=columns)

        if "speed" in f and "timestamps" in f:
            values = np.asarray(f["speed"][:])
            ts_raw = np.asarray(f["timestamps"][:])
            index = pd.DatetimeIndex(pd.to_datetime(ts_raw))
            columns = (
                _decode_bytes(np.asarray(f["columns"][:]))
                if "columns" in f
                else [str(i) for i in range(values.shape[1])]
            )
            return pd.DataFrame(values, index=index, columns=columns)

        raise ValueError(
            f"Unsupported HDF5 layout in {h5_path} (keys={top_keys}). "
            "Install 'tables' (PyTables) or provide a standard pandas/PyTables HDF5 file."
        )


def read_traffic_h5(h5_path: Union[str, Path], key: Optional[str] = None) -> pd.DataFrame:
    """Read raw METR-LA or PEMS-BAY HDF5 traffic speed table into a DatetimeIndex DataFrame."""
    path = Path(h5_path)
    if not path.is_file():
        raise FileNotFoundError(f"Traffic HDF5 file not found: {path}")

    try:
        df = pd.read_hdf(path, key=key) if key is not None else pd.read_hdf(path)
    except (ImportError, ValueError, KeyError, OSError):
        df = _read_pytables_with_h5py(path, key=key)

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame from {path}, got {type(df).__name__}")
    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.DatetimeIndex(pd.to_datetime(df.index))
        except Exception as exc:
            raise ValueError(f"Traffic DataFrame index must be convertible to DatetimeIndex: {exc}") from exc

    return df


def compute_time_in_day(index: pd.DatetimeIndex) -> np.ndarray:
    """Compute fraction-of-day feature in [0.0, 1.0) as float32."""
    ts = index.to_numpy(dtype="datetime64[ns]")
    day_start = ts.astype("datetime64[D]")
    time_ind = (ts - day_start) / np.timedelta64(1, "D")
    return np.asarray(time_ind, dtype=np.float32)


def compute_split_sizes(
    num_samples: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
) -> tuple[int, int, int]:
    """Compute chronological train/val/test split sizes matching DCRNN / Graph WaveNet."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if not np.isclose(ratio_sum, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum:.6f}")

    num_test = round(num_samples * test_ratio)
    num_train = round(num_samples * train_ratio)
    num_val = num_samples - num_test - num_train
    if num_train <= 0 or num_val <= 0 or num_test <= 0:
        raise ValueError(
            f"Dataset too small ({num_samples} samples) for split "
            f"{train_ratio}/{val_ratio}/{test_ratio}: got train={num_train}, val={num_val}, test={num_test}."
        )
    return num_train, num_val, num_test


def _build_raw_feature_tensor(df: pd.DataFrame, add_time_in_day: bool = True) -> np.ndarray:
    """Assemble unnormalized float32 tensor of shape (T, N, C)."""
    speed = np.asarray(df.values, dtype=np.float32)[..., np.newaxis]
    features = [speed]
    if add_time_in_day:
        time_ind = compute_time_in_day(df.index)  # (T,)
        num_nodes = df.shape[1]
        time_in_day = np.broadcast_to(time_ind[:, np.newaxis, np.newaxis], (len(df), num_nodes, 1)).copy()
        features.append(time_in_day)
    return np.concatenate(features, axis=-1).astype(np.float32, copy=False)


def _extract_windows_slice(
    data: np.ndarray,
    x_offsets: np.ndarray,
    y_offsets: np.ndarray,
    min_t: int,
    start_sample: int,
    end_sample: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized window extraction for chronological sample range [start_sample, end_sample)."""
    t_indices = np.arange(min_t + start_sample, min_t + end_sample, dtype=np.int64)
    x = data[t_indices[:, np.newaxis] + x_offsets[np.newaxis, :]].astype(np.float32, copy=True)
    y = data[t_indices[:, np.newaxis] + y_offsets[np.newaxis, :]].astype(np.float32, copy=True)
    return x, y


def generate_graph_seq2seq_io_data(
    df: pd.DataFrame,
    x_offsets: np.ndarray,
    y_offsets: np.ndarray,
    add_time_in_day: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate unnormalized sliding windows ``(x, y)`` of shape ``(M, L, N, C)``."""
    data = _build_raw_feature_tensor(df, add_time_in_day=add_time_in_day)
    num_timesteps = data.shape[0]
    min_t = abs(int(np.min(x_offsets)))
    max_t = num_timesteps - abs(int(np.max(y_offsets)))
    if max_t <= min_t:
        raise ValueError(
            f"Not enough timesteps ({num_timesteps}) for x_offsets={x_offsets.tolist()} "
            f"and y_offsets={y_offsets.tolist()}."
        )
    num_samples = max_t - min_t
    return _extract_windows_slice(data, x_offsets, y_offsets, min_t, 0, num_samples)


def preprocess_dataframe(
    df: pd.DataFrame,
    output_dir: Union[str, Path],
    dataset_name: str = "CUSTOM",
    seq_length_x: int = 12,
    seq_length_y: int = 12,
    y_start: int = 1,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    expected_num_nodes: Optional[int] = None,
    compress: bool = True,
) -> dict[str, Any]:
    """Preprocess a traffic DataFrame and write train/val/test ``.npz`` + ``scaler.json``.

    Strict invariants enforced:
    - Chronological split (70/10/20% by default) before fitting any scaler statistics.
    - Z-score normalization fit ONLY on ``x_train[..., 0]`` (float64 accumulation).
    - Applied ONLY to ``x[..., 0]`` across train/val/test.
    - ``x[..., 1]`` (``time_in_day``) and ALL ``y`` arrays stay untouched in original scale
      so missing readings ``0.0`` remain bit-exact ``0.0`` without float32 round-trip error.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Input DataFrame must have a DatetimeIndex.")

    num_timesteps, num_nodes = df.shape
    if expected_num_nodes is not None and num_nodes != expected_num_nodes:
        raise ValueError(
            f"Dataset '{dataset_name}' expected {expected_num_nodes} sensors, got {num_nodes}."
        )

    x_offsets = np.arange(-(seq_length_x - 1), 1, 1, dtype=np.int64)
    y_offsets = np.arange(y_start, seq_length_y + 1, 1, dtype=np.int64)
    min_t = abs(int(np.min(x_offsets)))
    max_t = num_timesteps - abs(int(np.max(y_offsets)))
    if max_t <= min_t:
        raise ValueError(
            f"Insufficient timesteps ({num_timesteps}) for {seq_length_x}-to-{seq_length_y} window."
        )

    num_samples = max_t - min_t
    num_train, num_val, num_test = compute_split_sizes(
        num_samples, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio
    )

    raw_data = _build_raw_feature_tensor(df, add_time_in_day=True)

    # Chronological split slices
    splits_ranges = {
        "train": (0, num_train),
        "val": (num_train, num_train + num_val),
        "test": (num_train + num_val, num_samples),
    }

    split_arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split_name, (start_idx, end_idx) in splits_ranges.items():
        split_arrays[split_name] = _extract_windows_slice(
            raw_data, x_offsets, y_offsets, min_t, start_idx, end_idx
        )

    # Fit z-score mean and std PURELY on training split speed channel x_train[..., 0]
    x_train_raw_speed = split_arrays["train"][0][..., 0]
    train_mean = float(np.mean(x_train_raw_speed, dtype=np.float64))
    train_std = float(np.std(x_train_raw_speed, dtype=np.float64))
    if not np.isfinite(train_mean) or not np.isfinite(train_std) or train_std <= 0.0:
        raise ValueError(
            f"Invalid training speed statistics for z-score scaling: mean={train_mean}, std={train_std}"
        )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_fn = np.savez_compressed if compress else np.savez

    splits_meta: dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        x_split, y_split = split_arrays[split_name]

        # Normalize ONLY input speed channel x[..., 0]; preserve x[..., 1] and ALL of y!
        x_split[..., 0] = ((x_split[..., 0].astype(np.float64) - train_mean) / train_std).astype(
            np.float32
        )

        # Verify target missing-value integrity (y[..., 0] stays untouched in original mph scale)
        y_speed = y_split[..., 0]
        missing_count = int(np.sum(y_speed == 0.0))

        npz_file = out_path / f"{split_name}.npz"
        save_fn(
            npz_file,
            x=x_split,
            y=y_split,
            x_offsets=x_offsets.reshape(-1, 1),
            y_offsets=y_offsets.reshape(-1, 1),
            mean=np.float64(train_mean),
            std=np.float64(train_std),
            x_speed_normalized=np.bool_(True),
        )

        splits_meta[split_name] = {
            "samples": int(x_split.shape[0]),
            "x_shape": list(x_split.shape),
            "y_shape": list(y_split.shape),
            "y_exact_zero_count": missing_count,
            "y_exact_zero_fraction": float(missing_count / y_speed.size),
        }

    metadata: dict[str, Any] = {
        "dataset": dataset_name,
        "num_nodes": int(num_nodes),
        "num_timesteps": int(num_timesteps),
        "seq_length_x": int(seq_length_x),
        "seq_length_y": int(seq_length_y),
        "y_start": int(y_start),
        "split_strategy": "chronological",
        "split_ratios": {
            "train": float(train_ratio),
            "val": float(val_ratio),
            "test": float(test_ratio),
        },
        "mean": train_mean,
        "std": train_std,
        "x_speed_normalized": True,
        "time_in_day_original_scale": True,
        "y_original_scale": True,
        "missing_value": 0.0,
        "splits": splits_meta,
    }

    with (out_path / "scaler.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def preprocess_dataset(
    h5_path: Union[str, Path],
    output_dir: Union[str, Path],
    dataset_name: str = "CUSTOM",
    seq_length_x: int = 12,
    seq_length_y: int = 12,
    y_start: int = 1,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    expected_num_nodes: Optional[int] = None,
    h5_key: Optional[str] = None,
    compress: bool = True,
) -> dict[str, Any]:
    """Load an HDF5 traffic file and run leak-free preprocessing."""
    df = read_traffic_h5(h5_path, key=h5_key)
    return preprocess_dataframe(
        df=df,
        output_dir=output_dir,
        dataset_name=dataset_name,
        seq_length_x=seq_length_x,
        seq_length_y=seq_length_y,
        y_start=y_start,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        expected_num_nodes=expected_num_nodes,
        compress=compress,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess METR-LA / PEMS-BAY traffic data (leak-free input-speed-only z-score)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="METR-LA",
        help="Dataset name in configs/datasets.json (e.g., METR-LA or PEMS-BAY).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/datasets.json",
        help="Path to datasets JSON configuration file.",
    )
    parser.add_argument("--h5-path", type=str, default=None, help="Override raw HDF5 file path.")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory.")
    parser.add_argument("--h5-key", type=str, default=None, help="Optional HDF5 key.")
    parser.add_argument("--no-compress", action="store_true", help="Write uncompressed .npz files.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    cfg_path = Path(args.config)
    ds_cfg: dict[str, Any] = {}
    if cfg_path.is_file():
        with cfg_path.open("r", encoding="utf-8") as f:
            all_cfg = json.load(f)
        ds_cfg = all_cfg.get("datasets", {}).get(args.dataset, {})

    h5_path = args.h5_path or ds_cfg.get("raw_h5_path")
    output_dir = args.output_dir or ds_cfg.get("processed_dir")
    if not h5_path or not output_dir:
        raise ValueError("Provide --h5-path and --output-dir (or define them in configs/datasets.json).")

    split_ratios = ds_cfg.get("split_ratios", {"train": 0.7, "val": 0.1, "test": 0.2})
    meta = preprocess_dataset(
        h5_path=h5_path,
        output_dir=output_dir,
        dataset_name=args.dataset,
        seq_length_x=int(ds_cfg.get("seq_length_x", 12)),
        seq_length_y=int(ds_cfg.get("seq_length_y", 12)),
        y_start=int(ds_cfg.get("y_start", 1)),
        train_ratio=float(split_ratios["train"]),
        val_ratio=float(split_ratios["val"]),
        test_ratio=float(split_ratios["test"]),
        expected_num_nodes=ds_cfg.get("num_nodes"),
        h5_key=args.h5_key,
        compress=not args.no_compress,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
