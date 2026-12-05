"""Data loading, adjacency support construction, deterministic subsampling, and masked metrics."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence, Union

import numpy as np
import scipy.sparse as sp
from scipy.sparse import linalg
import torch


ArrayOrTensor = Union[np.ndarray, torch.Tensor]


class StandardScaler:
    """Z-score scaler storing train-split mean and standard deviation."""

    def __init__(self, mean: float, std: float) -> None:
        self.mean = float(mean)
        self.std = float(std)
        if not np.isfinite(self.mean) or not np.isfinite(self.std) or self.std <= 0.0:
            raise ValueError(f"Invalid scaler parameters: mean={self.mean}, std={self.std}")

    def transform(self, data: ArrayOrTensor) -> ArrayOrTensor:
        return (data - self.mean) / self.std

    def inverse_transform(self, data: ArrayOrTensor) -> ArrayOrTensor:
        return (data * self.std) + self.mean

    def to_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StandardScaler":
        return cls(mean=float(payload["mean"]), std=float(payload["std"]))

    def __repr__(self) -> str:
        return f"StandardScaler(mean={self.mean:.6f}, std={self.std:.6f})"


class TrafficDataLoader:
    """Mini-batch iterator over preprocessed ``(x, y)`` traffic arrays.

    By default ``pad_with_last_sample=False`` so evaluation splits report exact
    unpadded sample metrics. Set ``pad_with_last_sample=True`` only if fixed-size
    final batches are explicitly desired.
    """

    def __init__(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        batch_size: int,
        pad_with_last_sample: bool = False,
    ) -> None:
        if len(xs) != len(ys):
            raise ValueError(f"Mismatched x/y lengths: {len(xs)} vs {len(ys)}")
        if len(xs) == 0:
            raise ValueError("Cannot construct TrafficDataLoader with empty arrays.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.batch_size = int(batch_size)
        self.pad_with_last_sample = bool(pad_with_last_sample)
        self.num_original_samples = int(len(xs))

        if self.pad_with_last_sample:
            num_padding = (self.batch_size - (len(xs) % self.batch_size)) % self.batch_size
            if num_padding > 0:
                x_padding = np.repeat(xs[-1:], num_padding, axis=0)
                y_padding = np.repeat(ys[-1:], num_padding, axis=0)
                xs = np.concatenate([xs, x_padding], axis=0)
                ys = np.concatenate([ys, y_padding], axis=0)

        self.xs = np.asarray(xs, dtype=np.float32)
        self.ys = np.asarray(ys, dtype=np.float32)
        self.size = int(len(self.xs))
        self.num_batch = int(np.ceil(self.size / self.batch_size))
        self._order = np.arange(self.size, dtype=np.int64)

    def shuffle(self, seed: Optional[int] = None) -> None:
        """Shuffle sample order without duplicating large feature arrays in RAM."""
        rng = np.random.default_rng(seed)
        self._order = rng.permutation(self.size)

    def reset_order(self) -> None:
        """Restore sequential chronological sample order."""
        self._order = np.arange(self.size, dtype=np.int64)

    def __len__(self) -> int:
        return self.num_batch

    def get_iterator(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        for batch_idx in range(self.num_batch):
            start_ind = self.batch_size * batch_idx
            end_ind = min(self.size, start_ind + self.batch_size)
            idx = self._order[start_ind:end_ind]
            yield self.xs[idx], self.ys[idx]

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        return self.get_iterator()


def prepare_batch(
    x: ArrayOrTensor,
    y: ArrayOrTensor,
    device: Optional[Union[torch.device, str]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert raw batch ``(B, T, N, C)`` into model input ``(B, C, N, T)`` and target ``(B, T, N)``.

    Note:
        No external temporal ``F.pad`` is applied here; single causal left-padding is
        handled exclusively inside ``gwnet.forward()`` (``receptive_field = 13``).
        Target ``y_speed`` stays in original mph scale so missing ``0.0`` stays exact.
    """
    x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(y, dtype=torch.float32, device=device)
    if x_t.ndim != 4:
        raise ValueError(f"Expected 4D input tensor (B, T, N, C), got shape {tuple(x_t.shape)}")
    x_model = x_t.transpose(1, 3).contiguous()  # (B, C, N, T)

    if y_t.ndim == 4:
        y_speed = y_t[..., 0].contiguous()  # (B, T, N)
    elif y_t.ndim == 3:
        y_speed = y_t.contiguous()
    else:
        raise ValueError(f"Expected 3D or 4D target tensor, got shape {tuple(y_t.shape)}")

    return x_model, y_speed


def sample_fixed_subset(
    x: np.ndarray,
    y: np.ndarray,
    num_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically draw a fixed subset without replacement (e.g., P=64 probe or V=1024 val)."""
    if len(x) != len(y):
        raise ValueError(f"Mismatched x/y lengths: {len(x)} vs {len(y)}")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")

    count = min(int(num_samples), len(x))
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(x), size=count, replace=False))
    return x[indices].copy(), y[indices].copy(), indices


def load_pickle(pickle_file: Union[str, Path]) -> Any:
    """Load an adjacency pickle file with Python 2 latin1 fallback."""
    path = Path(pickle_file)
    if not path.is_file():
        raise FileNotFoundError(f"Pickle file not found: {path}")
    try:
        with path.open("rb") as f:
            return pickle.load(f)
    except UnicodeDecodeError:
        with path.open("rb") as f:
            return pickle.load(f, encoding="latin1")


def sym_adj(adj: np.ndarray) -> np.ndarray:
    """Symmetrically normalize adjacency matrix: D^{-1/2} A D^{-1/2}."""
    adj_coo = sp.coo_matrix(adj, dtype=np.float64)
    rowsum = np.asarray(adj_coo.sum(1)).ravel()
    d_inv_sqrt = np.zeros_like(rowsum, dtype=np.float64)
    nonzero = rowsum > 0.0
    d_inv_sqrt[nonzero] = np.power(rowsum[nonzero], -0.5)
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    norm = d_mat_inv_sqrt.dot(adj_coo).dot(d_mat_inv_sqrt)
    return norm.toarray().astype(np.float32)


def asym_adj(adj: np.ndarray) -> np.ndarray:
    """Row-normalize adjacency matrix into transition matrix: D^{-1} A."""
    adj_coo = sp.coo_matrix(adj, dtype=np.float64)
    rowsum = np.asarray(adj_coo.sum(1)).ravel()
    d_inv = np.zeros_like(rowsum, dtype=np.float64)
    nonzero = rowsum > 0.0
    d_inv[nonzero] = 1.0 / rowsum[nonzero]
    d_mat = sp.diags(d_inv)
    return d_mat.dot(adj_coo).toarray().astype(np.float32)


def calculate_normalized_laplacian(adj: np.ndarray) -> sp.coo_matrix:
    """Compute normalized graph Laplacian: L = I - D^{-1/2} A D^{-1/2}."""
    adj_coo = sp.coo_matrix(adj, dtype=np.float64)
    rowsum = np.asarray(adj_coo.sum(1)).ravel()
    d_inv_sqrt = np.zeros_like(rowsum, dtype=np.float64)
    nonzero = rowsum > 0.0
    d_inv_sqrt[nonzero] = np.power(rowsum[nonzero], -0.5)
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    laplacian = sp.eye(adj_coo.shape[0], dtype=np.float64) - d_mat_inv_sqrt.dot(adj_coo).dot(
        d_mat_inv_sqrt
    )
    return laplacian.tocoo()


def calculate_scaled_laplacian(
    adj_mx: np.ndarray,
    lambda_max: Optional[float] = 2.0,
    undirected: bool = True,
) -> np.ndarray:
    """Compute Chebyshev scaled Laplacian: (2 / lambda_max) * L - I."""
    adj_work = np.maximum(adj_mx, adj_mx.T) if undirected else np.asarray(adj_mx)
    laplacian = calculate_normalized_laplacian(adj_work)
    if lambda_max is None:
        eigvals, _ = linalg.eigsh(laplacian, 1, which="LM")
        lambda_max = float(eigvals[0])
    lap_csr = sp.csr_matrix(laplacian)
    identity = sp.identity(lap_csr.shape[0], format="csr", dtype=lap_csr.dtype)
    scaled = (2.0 / float(lambda_max)) * lap_csr - identity
    return scaled.toarray().astype(np.float32)


def build_supports(adj_mx: np.ndarray, adj_type: str = "doubletransition") -> list[np.ndarray]:
    """Build predefined graph propagation support matrices from raw weighted adjacency."""
    adj_arr = np.asarray(adj_mx, dtype=np.float32)
    if adj_arr.ndim != 2 or adj_arr.shape[0] != adj_arr.shape[1]:
        raise ValueError(f"Adjacency matrix must be square 2D, got shape {adj_arr.shape}")

    if adj_type == "scalap":
        return [calculate_scaled_laplacian(adj_arr)]
    if adj_type == "normlap":
        return [calculate_normalized_laplacian(adj_arr).toarray().astype(np.float32)]
    if adj_type == "symnadj":
        return [sym_adj(adj_arr)]
    if adj_type == "transition":
        return [asym_adj(adj_arr)]
    if adj_type == "doubletransition":
        return [asym_adj(adj_arr), asym_adj(adj_arr.T)]
    if adj_type == "identity":
        return [np.eye(adj_arr.shape[0], dtype=np.float32)]
    raise ValueError(
        f"Unknown adj_type '{adj_type}'. Expected one of "
        "'scalap', 'normlap', 'symnadj', 'transition', 'doubletransition', 'identity'."
    )


def load_adj(
    pkl_filename: Union[str, Path],
    adj_type: str = "doubletransition",
) -> tuple[list[Any], dict[Any, int], list[np.ndarray]]:
    """Load DCRNN/Graph-WaveNet adjacency pickle and return normalized numpy supports."""
    sensor_ids, sensor_id_to_ind, adj_mx = load_pickle(pkl_filename)
    supports = build_supports(adj_mx, adj_type=adj_type)
    return sensor_ids, sensor_id_to_ind, supports


def load_supports(
    pkl_filename: Union[str, Path],
    adj_type: str = "doubletransition",
    device: Optional[Union[torch.device, str]] = None,
) -> tuple[list[Any], dict[Any, int], list[torch.Tensor]]:
    """Load adjacency pickle and return torch.float32 support tensors ready for ``gwnet``."""
    sensor_ids, sensor_id_to_ind, adj_list = load_adj(pkl_filename, adj_type=adj_type)
    supports = [torch.as_tensor(mat, dtype=torch.float32, device=device) for mat in adj_list]
    return sensor_ids, sensor_id_to_ind, supports


def load_dataset(
    dataset_dir: Union[str, Path],
    batch_size: int = 64,
    valid_batch_size: Optional[int] = None,
    test_batch_size: Optional[int] = None,
    pad_train: bool = False,
    pad_eval: bool = False,
) -> dict[str, Any]:
    """Load train/val/test ``.npz`` files without double-normalizing preprocessed inputs.

    Handles both:
    - Files generated by ``src/data/preprocess.py`` (``x_speed_normalized == True``):
      restores exact train-split ``StandardScaler`` from saved metadata without modifying ``x``.
    - Legacy raw DCRNN ``.npz`` files (unnormalized ``x`` and ``y``):
      fits ``StandardScaler`` strictly on ``x_train[..., 0]`` and normalizes ONLY ``x[..., 0]``
      in memory, leaving ``x[..., 1]`` and ``y`` in original mph scale.
    """
    root = Path(dataset_dir)
    if valid_batch_size is None:
        valid_batch_size = batch_size
    if test_batch_size is None:
        test_batch_size = batch_size

    data: dict[str, Any] = {}
    normalized_flags: list[bool] = []
    saved_mean: Optional[float] = None
    saved_std: Optional[float] = None

    for category in ("train", "val", "test"):
        npz_path = root / f"{category}.npz"
        if not npz_path.is_file():
            raise FileNotFoundError(f"Missing dataset split file: {npz_path}")
        with np.load(npz_path) as cat_data:
            data[f"x_{category}"] = np.asarray(cat_data["x"], dtype=np.float32).copy()
            data[f"y_{category}"] = np.asarray(cat_data["y"], dtype=np.float32).copy()
            is_norm = bool(cat_data["x_speed_normalized"].item()) if "x_speed_normalized" in cat_data else False
            normalized_flags.append(is_norm)
            if category == "train" and "mean" in cat_data and "std" in cat_data:
                saved_mean = float(cat_data["mean"].item())
                saved_std = float(cat_data["std"].item())

    if any(normalized_flags) and not all(normalized_flags):
        raise ValueError(
            f"Inconsistent normalization flags across splits in {root}: {normalized_flags}"
        )

    already_normalized = all(normalized_flags)
    scaler_json = root / "scaler.json"
    if already_normalized:
        if saved_mean is None or saved_std is None:
            if not scaler_json.is_file():
                raise ValueError(
                    f"Splits in {root} are marked x_speed_normalized=True, but mean/std metadata is missing."
                )
            with scaler_json.open("r", encoding="utf-8") as f:
                scaler_meta = json.load(f)
            saved_mean = float(scaler_meta["mean"])
            saved_std = float(scaler_meta["std"])
        scaler = StandardScaler(mean=saved_mean, std=saved_std)
    else:
        train_mean = float(np.mean(data["x_train"][..., 0], dtype=np.float64))
        train_std = float(np.std(data["x_train"][..., 0], dtype=np.float64))
        scaler = StandardScaler(mean=train_mean, std=train_std)
        for category in ("train", "val", "test"):
            x_cat = data[f"x_{category}"]
            x_cat[..., 0] = ((x_cat[..., 0].astype(np.float64) - scaler.mean) / scaler.std).astype(
                np.float32
            )

    data["train_loader"] = TrafficDataLoader(
        data["x_train"], data["y_train"], batch_size=batch_size, pad_with_last_sample=pad_train
    )
    data["val_loader"] = TrafficDataLoader(
        data["x_val"], data["y_val"], batch_size=valid_batch_size, pad_with_last_sample=pad_eval
    )
    data["test_loader"] = TrafficDataLoader(
        data["x_test"], data["y_test"], batch_size=test_batch_size, pad_with_last_sample=pad_eval
    )
    data["scaler"] = scaler
    data["x_speed_normalized"] = True
    return data


def _build_valid_mask(labels: torch.Tensor, null_val: float = 0.0) -> torch.Tensor:
    if np.isnan(null_val):
        return (~torch.isnan(labels)).to(dtype=labels.dtype)
    return (labels != null_val).to(dtype=labels.dtype)


def masked_mae(preds: torch.Tensor, labels: torch.Tensor, null_val: float = 0.0) -> torch.Tensor:
    """Masked Mean Absolute Error excluding missing target readings (exact ``0.0``)."""
    mask = _build_valid_mask(labels, null_val=null_val)
    valid_count = mask.sum()
    if valid_count.item() == 0:
        return preds.sum() * 0.0
    loss = torch.abs(preds - labels) * mask
    return loss.sum() / valid_count


def masked_mse(preds: torch.Tensor, labels: torch.Tensor, null_val: float = 0.0) -> torch.Tensor:
    """Masked Mean Squared Error excluding missing target readings (exact ``0.0``)."""
    mask = _build_valid_mask(labels, null_val=null_val)
    valid_count = mask.sum()
    if valid_count.item() == 0:
        return preds.sum() * 0.0
    loss = ((preds - labels) ** 2) * mask
    return loss.sum() / valid_count


def masked_rmse(preds: torch.Tensor, labels: torch.Tensor, null_val: float = 0.0) -> torch.Tensor:
    """Masked Root Mean Squared Error excluding missing target readings."""
    return torch.sqrt(masked_mse(preds=preds, labels=labels, null_val=null_val))


def masked_mape(
    preds: torch.Tensor,
    labels: torch.Tensor,
    null_val: float = 0.0,
    as_percent: bool = False,
) -> torch.Tensor:
    """Masked Mean Absolute Percentage Error with autograd-safe denominator handling."""
    mask = _build_valid_mask(labels, null_val=null_val)
    valid_count = mask.sum()
    if valid_count.item() == 0:
        return preds.sum() * 0.0
    safe_labels = torch.where(mask > 0, labels, torch.ones_like(labels))
    loss = (torch.abs(preds - labels) / torch.abs(safe_labels)) * mask
    mape = loss.sum() / valid_count
    return mape * 100.0 if as_percent else mape


def compute_horizon_metrics(
    preds: torch.Tensor,
    labels: torch.Tensor,
    horizons: Sequence[int] = (3, 6, 12),
    null_val: float = 0.0,
    mape_in_percent: bool = True,
) -> dict[str, dict[str, float]]:
    """Compute masked MAE, RMSE, and MAPE at selected horizons (1-indexed) and average (1-12).

    Expects ``preds`` and ``labels`` of shape ``(B, H, N)`` in original mph scale.
    """
    if preds.shape != labels.shape or preds.ndim != 3:
        raise ValueError(
            f"Expected matching 3D tensors (B, H, N), got preds={tuple(preds.shape)}, labels={tuple(labels.shape)}"
        )

    num_horizons = preds.shape[1]
    results: dict[str, dict[str, float]] = {}

    for h in horizons:
        if h < 1 or h > num_horizons:
            raise ValueError(f"Horizon {h} out of range for tensor with {num_horizons} horizons.")
        p_h = preds[:, h - 1, :]
        y_h = labels[:, h - 1, :]
        results[f"horizon_{h}"] = {
            "mae": float(masked_mae(p_h, y_h, null_val=null_val).item()),
            "rmse": float(masked_rmse(p_h, y_h, null_val=null_val).item()),
            "mape": float(masked_mape(p_h, y_h, null_val=null_val, as_percent=mape_in_percent).item()),
        }

    results["average_all"] = {
        "mae": float(masked_mae(preds, labels, null_val=null_val).item()),
        "rmse": float(masked_rmse(preds, labels, null_val=null_val).item()),
        "mape": float(
            masked_mape(preds, labels, null_val=null_val, as_percent=mape_in_percent).item()
        ),
    }
    return results
