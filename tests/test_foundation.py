"""Foundation verification tests for TCC_Group9_PGSG Phase 2 repository.

Verifies all hard specifications aligned with Phase 1 paper Sections III-IV:
1. Configuration consistency (configs/datasets.json & configs/experiment_matrix.json).
2. Graph WaveNet architecture, receptive field (13), dilations [1,2,1,2,1,2,1,2],
   and single internal temporal padding (no external F.pad).
3. Dead-parameter bug fix: exact active parameter counts on METR-LA (300,952:
   G1=4,140, G2=33,280, G3=57,600, C=205,932) and PEMS-BAY (303,312), strictly
   disjoint/exhaustive grouping (Eqs. 5a-5b), and 0 zero-gradient parameters.
4. return_intermediates=True detached tensors and Functional Drift identities (Eqs. 12-13b).
5. Leak-free chronological 70/10/20 preprocessing: train-only z-score scaling ONLY on
   x[..., 0], untouched time_in_day x[..., 1], untouched mph targets y with bit-exact
   0.0 missing values, no double-normalization in loader, and HDF5 fallback reader.
6. Double-transition adjacency supports, deterministic subsampling, and masked metrics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import (  # noqa: E402
    StandardScaler,
    build_supports,
    compute_horizon_metrics,
    load_dataset,
    masked_mae,
    masked_mape,
    masked_rmse,
    prepare_batch,
    preprocess_dataframe,
    preprocess_dataset,
    sample_fixed_subset,
)
from src.models import PARAMETER_GROUP_ORDER, build_gwnet, gwnet, nconv  # noqa: E402


def _make_dummy_doubletransition_supports(num_nodes: int, seed: int = 0) -> list[torch.Tensor]:
    rng = np.random.default_rng(seed)
    adj = rng.random((num_nodes, num_nodes), dtype=np.float32)
    adj = (adj > 0.85).astype(np.float32) * adj
    np.fill_diagonal(adj, 1.0)
    sup_np = build_supports(adj, adj_type="doubletransition")
    return [torch.as_tensor(mat, dtype=torch.float32) for mat in sup_np]


def _make_synthetic_traffic_df(num_timesteps: int = 240, num_nodes: int = 12) -> pd.DataFrame:
    """Create a synthetic traffic DataFrame with deliberate distribution shift & exact 0.0 missing values."""
    rng = np.random.default_rng(12345)
    index = pd.date_range("2012-03-01 00:00:00", periods=num_timesteps, freq="5min")

    # Deliberately shift mean/std across chronological splits so any train/val/test leakage fails loudly
    split1 = int(num_timesteps * 0.7)
    train_vals = rng.normal(loc=55.0, scale=8.0, size=(split1, num_nodes))
    later_vals = rng.normal(loc=25.0, scale=15.0, size=(num_timesteps - split1, num_nodes))
    values = np.vstack([train_vals, later_vals]).clip(min=5.0, max=80.0).astype(np.float32)

    # Inject exact 0.0 missing readings across all parts of the timeline
    missing_mask = rng.random(values.shape) < 0.12
    values[missing_mask] = 0.0

    columns = [f"sensor_{i:03d}" for i in range(num_nodes)]
    return pd.DataFrame(values, index=index, columns=columns)


# ---------------------------------------------------------------------------
# 1. Configuration integrity
# ---------------------------------------------------------------------------


def test_configs_schema_and_paper_protocol() -> None:
    ds_cfg = json.loads((REPO_ROOT / "configs" / "datasets.json").read_text(encoding="utf-8"))
    exp_cfg = json.loads((REPO_ROOT / "configs" / "experiment_matrix.json").read_text(encoding="utf-8"))

    metr = ds_cfg["datasets"]["METR-LA"]
    pems = ds_cfg["datasets"]["PEMS-BAY"]

    assert metr["num_nodes"] == 207
    assert pems["num_nodes"] == 325
    for ds in (metr, pems):
        assert ds["seq_length_x"] == 12
        assert ds["seq_length_y"] == 12
        assert ds["split_ratios"] == {"train": 0.7, "val": 0.1, "test": 0.2}
        assert ds["split_strategy"] == "chronological"
        assert ds["missing_value"] == 0.0
        assert ds["normalization"]["normalize_input_channels"] == [0]
        assert ds["normalization"]["preserve_input_channels"] == [1]
        assert ds["normalization"]["preserve_target_original_scale"] is True
        assert ds["adj_type"] == "doubletransition"

    assert metr["expected_active_params"] == {
        "G1": 4140,
        "G2": 33280,
        "G3": 57600,
        "C": 205932,
        "total": 300952,
    }
    assert pems["expected_active_params"] == {
        "G1": 6500,
        "G2": 33280,
        "G3": 57600,
        "C": 205932,
        "total": 303312,
    }

    m = exp_cfg["model"]
    assert m["blocks"] == 4
    assert m["layers_per_block"] == 2
    assert m["dilations"] == [1, 2, 1, 2, 1, 2, 1, 2]
    assert m["receptive_field"] == 13
    assert m["hidden_dim"] == 32
    assert m["skip_channels"] == 256
    assert m["end_channels"] == 512
    assert m["kernel_size"] == 2
    assert m["diffusion_order"] == 2
    assert m["node_emb_dim"] == 10
    assert m["dropout"] == pytest.approx(0.3)
    assert m["internal_temporal_padding_only"] is True
    assert m["fix_dead_residual_convs"] is True
    assert m["skip_after_st_block"] is True


# ---------------------------------------------------------------------------
# 2. Graph WaveNet exact parameter counts, dead-param fix & gradient audit
# ---------------------------------------------------------------------------


def test_gwnet_metr_la_exact_parameter_counts_and_zero_dead_gradients() -> None:
    torch.manual_seed(42)
    exp_cfg = json.loads((REPO_ROOT / "configs" / "experiment_matrix.json").read_text(encoding="utf-8"))
    supports = _make_dummy_doubletransition_supports(207, seed=42)
    model = build_gwnet(exp_cfg["model"], num_nodes=207, supports=supports)

    # Architectural checks
    assert model.total_layers == 8
    assert model.dilations == (1, 2, 1, 2, 1, 2, 1, 2)
    assert model.receptive_field == 13
    assert model.supports_len == 3
    assert model.residual_convs is None
    assert all("residual_convs" not in name for name, _ in model.named_parameters())

    # Exact active parameter counts on METR-LA
    counts = model.parameter_group_counts()
    assert counts["G1"] == 4140
    assert counts["G2"] == 33280
    assert counts["G3"] == 57600
    assert counts["C"] == 205932
    assert counts["total"] == 300952
    assert sum(p.numel() for p in model.parameters()) == 300952

    # Strict disjoint & exhaustive partition (Eqs. 5a-5b)
    named_groups = model.get_parameter_groups(named=True)
    assert tuple(named_groups.keys()) == PARAMETER_GROUP_ORDER
    group_id_sets = [{id(p) for _, p in named_groups[g]} for g in PARAMETER_GROUP_ORDER]
    for i in range(len(group_id_sets)):
        for j in range(i + 1, len(group_id_sets)):
            assert group_id_sets[i].isdisjoint(group_id_sets[j])
    union_ids = set().union(*group_id_sets)
    all_trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert union_ids == all_trainable_ids

    # Forward + backward with T=12 directly (NO external F.pad)
    x = torch.randn(4, 2, 207, 12)
    y_true = torch.rand(4, 12, 207) * 60.0 + 5.0
    y_true[0, 0, :15] = 0.0  # missing readings

    model.train()
    out = model(x)
    assert out.shape == (4, 12, 207, 1)

    loss = masked_mae(out.squeeze(-1), y_true, null_val=0.0)
    loss.backward()

    # Zero parameters without gradients (including final layer gconv.7 & bn.7)!
    missing_grad = [name for name, p in model.named_parameters() if p.grad is None]
    assert missing_grad == []
    for name, p in model.named_parameters():
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name}"
        assert p.grad.abs().sum().item() > 0.0, f"All-zero gradient in {name}"


def test_gwnet_pems_bay_exact_parameter_counts_and_zero_dead_gradients() -> None:
    torch.manual_seed(7)
    supports = _make_dummy_doubletransition_supports(325, seed=7)
    model = gwnet(num_nodes=325, supports=supports)

    counts = model.parameter_group_counts()
    assert counts == {
        "G1": 6500,
        "G2": 33280,
        "G3": 57600,
        "C": 205932,
        "total": 303312,
    }
    assert model.residual_convs is None

    x = torch.randn(2, 2, 325, 12)
    out = model(x)
    assert out.shape == (2, 12, 325, 1)
    out.mean().backward()
    assert [name for name, p in model.named_parameters() if p.grad is None] == []


def test_gwnet_residual_convs_initialized_only_when_gcn_inactive() -> None:
    # Fallback mode: gcn_bool=False -> residual_convs MUST be active and receive gradients, gconv MUST be None
    model_no_gcn = gwnet(num_nodes=20, supports=None, gcn_bool=False, addaptadj=False)
    assert model_no_gcn.residual_convs is not None
    assert len(model_no_gcn.residual_convs) == 8
    assert model_no_gcn.gconv is None

    counts = model_no_gcn.parameter_group_counts()
    assert counts["G1"] == 0
    assert counts["G3"] == 0
    assert counts["C"] == 205932 + 8 * (32 * 32 + 32)

    x = torch.randn(2, 2, 20, 12)
    out = model_no_gcn(x)
    assert out.shape == (2, 12, 20, 1)
    out.mean().backward()
    assert [name for name, p in model_no_gcn.named_parameters() if p.grad is None] == []

    # Adaptive-only GCN (gcn_bool=True, supports=None, addaptadj=True) -> gconv active, residual_convs None
    model_adp_only = gwnet(num_nodes=20, supports=None, gcn_bool=True, addaptadj=True)
    assert model_adp_only.residual_convs is None
    assert model_adp_only.gconv is not None
    assert model_adp_only.supports_len == 1
    out2 = model_adp_only(x)
    out2.mean().backward()
    assert [name for name, p in model_adp_only.named_parameters() if p.grad is None] == []


def test_gwnet_single_internal_temporal_padding() -> None:
    torch.manual_seed(99)
    supports = _make_dummy_doubletransition_supports(20, seed=99)
    model = gwnet(num_nodes=20, supports=supports)
    model.eval()

    x_12 = torch.randn(3, 2, 20, 12)
    x_13_manual = F.pad(x_12, (1, 0, 0, 0))

    with torch.no_grad():
        out_from_12 = model(x_12)
        out_from_13 = model(x_13_manual)

    assert out_from_12.shape == (3, 12, 20, 1)
    assert torch.allclose(out_from_12, out_from_13, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. return_intermediates=True & Functional Drift contract (Eqs. 12-13b)
# ---------------------------------------------------------------------------


def test_gwnet_return_intermediates_contract_and_functional_drift_identities() -> None:
    torch.manual_seed(123)
    num_nodes = 207
    batch_size = 2
    supports = _make_dummy_doubletransition_supports(num_nodes, seed=123)
    model = gwnet(num_nodes=num_nodes, supports=supports)
    model.eval()

    x = torch.randn(batch_size, 2, num_nodes, 12, requires_grad=True)
    out_plain = model(x, return_intermediates=False)
    out_inter, inter = model(x, return_intermediates=True)

    assert torch.allclose(out_plain, out_inter, atol=1e-6)
    assert set(inter.keys()) == {"adp", "g2_inputs", "g2_outputs", "g3_inputs", "g3_outputs"}

    # Adaptive adjacency checks (Eq. 3 & Eq. 13a)
    adp = inter["adp"]
    assert adp is not None
    assert adp.shape == (num_nodes, num_nodes)
    assert not adp.requires_grad and adp.grad_fn is None
    assert torch.allclose(adp.sum(dim=1), torch.ones(num_nodes), atol=1e-5)

    # Layer-wise intermediate shapes & detachment checks
    expected_t_in = [13, 12, 10, 9, 7, 6, 4, 3]
    expected_t_out = [12, 10, 9, 7, 6, 4, 3, 1]
    assert len(inter["g2_inputs"]) == 8
    assert len(inter["g2_outputs"]) == 8
    assert len(inter["g3_inputs"]) == 8
    assert len(inter["g3_outputs"]) == 8

    prop = nconv()
    for l_idx in range(8):
        g2_in = inter["g2_inputs"][l_idx]
        g2_out = inter["g2_outputs"][l_idx]
        g3_in = inter["g3_inputs"][l_idx]
        g3_out = inter["g3_outputs"][l_idx]

        for tensor in (g2_in, g2_out, g3_in, g3_out):
            assert not tensor.requires_grad and tensor.grad_fn is None

        assert g2_in.shape == (batch_size, 32, num_nodes, expected_t_in[l_idx])
        assert g2_out.shape == (batch_size, 32, num_nodes, expected_t_out[l_idx])
        assert g3_in.shape == (batch_size, 224, num_nodes, expected_t_out[l_idx])
        assert g3_out.shape == (batch_size, 32, num_nodes, expected_t_out[l_idx])

        # Verify exact Eq. (12) identities: applying layer l reproduces recorded output
        with torch.no_grad():
            re_g2 = model.apply_g2_layer(l_idx, g2_in)
            re_g3 = model.apply_g3_layer(l_idx, g3_in)
            # Verify Eq. (13b) propagation operator P(H_l, A_adp) runs on H_l = g2_outputs[l]
            propagated = prop(g2_out, adp)

        assert torch.allclose(re_g2, g2_out, atol=1e-6)
        assert torch.allclose(re_g3, g3_out, atol=1e-6)
        assert propagated.shape == g2_out.shape


# ---------------------------------------------------------------------------
# 4. Preprocessing invariants, zero-leakage & loader contract
# ---------------------------------------------------------------------------


def test_preprocessing_zero_leakage_and_exact_missing_preservation(tmp_path: Path) -> None:
    df = _make_synthetic_traffic_df(num_timesteps=240, num_nodes=12)
    out_dir = tmp_path / "processed"

    meta = preprocess_dataframe(
        df=df,
        output_dir=out_dir,
        dataset_name="SYNTH",
        seq_length_x=12,
        seq_length_y=12,
        y_start=1,
        train_ratio=0.7,
        val_ratio=0.1,
        test_ratio=0.2,
        expected_num_nodes=12,
    )

    # Check chronological 70/10/20 split sizes
    total_windows = 240 - 23  # min_t=11, max_t=240-12=228 -> 217 windows
    exp_test = round(total_windows * 0.2)
    exp_train = round(total_windows * 0.7)
    exp_val = total_windows - exp_test - exp_train
    assert meta["splits"]["train"]["samples"] == exp_train
    assert meta["splits"]["val"]["samples"] == exp_val
    assert meta["splits"]["test"]["samples"] == exp_test

    # Reconstruct raw chronological train speed windows to verify pure train-only scaler
    raw_speed = df.values.astype(np.float32)
    raw_time_ind = (
        (df.index.to_numpy(dtype="datetime64[ns]") - df.index.to_numpy(dtype="datetime64[ns]").astype("datetime64[D]"))
        / np.timedelta64(1, "D")
    ).astype(np.float32)

    raw_x_train_speed = np.stack([raw_speed[i : i + 12] for i in range(exp_train)], axis=0)
    expected_mean = float(np.mean(raw_x_train_speed, dtype=np.float64))
    expected_std = float(np.std(raw_x_train_speed, dtype=np.float64))
    full_mean = float(np.mean(raw_speed, dtype=np.float64))

    assert meta["mean"] == pytest.approx(expected_mean, rel=1e-7, abs=1e-7)
    assert meta["std"] == pytest.approx(expected_std, rel=1e-7, abs=1e-7)
    assert abs(meta["mean"] - full_mean) > 1.0  # confirms no val/test leakage

    # Verify saved .npz arrays for all splits
    split_offsets = {
        "train": (0, exp_train),
        "val": (exp_train, exp_train + exp_val),
        "test": (exp_train + exp_val, total_windows),
    }
    for split_name, (start_i, end_i) in split_offsets.items():
        with np.load(out_dir / f"{split_name}.npz") as npz:
            x = npz["x"]
            y = npz["y"]
            assert bool(npz["x_speed_normalized"].item()) is True
            assert x.dtype == np.float32 and y.dtype == np.float32

            raw_x_speed = np.stack([raw_speed[i : i + 12] for i in range(start_i, end_i)], axis=0)
            raw_x_tod = np.stack(
                [np.broadcast_to(raw_time_ind[i : i + 12, None], (12, 12)) for i in range(start_i, end_i)],
                axis=0,
            )
            raw_y_speed = np.stack([raw_speed[i + 12 : i + 24] for i in range(start_i, end_i)], axis=0)
            raw_y_tod = np.stack(
                [
                    np.broadcast_to(raw_time_ind[i + 12 : i + 24, None], (12, 12))
                    for i in range(start_i, end_i)
                ],
                axis=0,
            )

            # 1) x[..., 0] is z-score normalized using train mean & std
            expected_x0 = ((raw_x_speed.astype(np.float64) - expected_mean) / expected_std).astype(
                np.float32
            )
            assert np.allclose(x[..., 0], expected_x0, atol=1e-6)

            # 2) x[..., 1] (time_in_day) is untouched in [0, 1)
            assert np.array_equal(x[..., 1], raw_x_tod)
            assert float(x[..., 1].min()) >= 0.0 and float(x[..., 1].max()) < 1.0

            # 3) y[..., 0] and y[..., 1] are bit-exact original scale; missing 0.0 stays EXACT 0.0
            assert np.array_equal(y[..., 0], raw_y_speed)
            assert np.array_equal(y[..., 1], raw_y_tod)
            assert np.array_equal(y[..., 0] == 0.0, raw_y_speed == 0.0)
            assert int(np.sum(y[..., 0] == 0.0)) > 0

    # Verify load_dataset does NOT double-normalize already-preprocessed .npz files
    loaded = load_dataset(out_dir, batch_size=16)
    scaler: StandardScaler = loaded["scaler"]
    assert scaler.mean == pytest.approx(expected_mean, rel=1e-7, abs=1e-7)
    assert scaler.std == pytest.approx(expected_std, rel=1e-7, abs=1e-7)
    assert float(loaded["x_train"][..., 0].mean()) == pytest.approx(0.0, abs=1e-5)
    assert float(loaded["x_train"][..., 0].std()) == pytest.approx(1.0, abs=1e-4)

    # Confirm loader batch preparation aligns with gwnet(x) without external F.pad
    x_batch, y_batch = next(loaded["train_loader"].get_iterator())
    x_model, y_speed = prepare_batch(x_batch, y_batch)
    assert x_model.shape == (len(x_batch), 2, 12, 12)
    assert y_speed.shape == (len(x_batch), 12, 12)


def test_loader_handles_legacy_unnormalized_npz_single_scaling(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    x_train_raw = rng.uniform(30.0, 70.0, size=(40, 12, 5, 2)).astype(np.float32)
    x_train_raw[..., 1] = rng.uniform(0.0, 1.0, size=(40, 12, 5)).astype(np.float32)
    y_train_raw = rng.uniform(30.0, 70.0, size=(40, 12, 5, 2)).astype(np.float32)
    y_train_raw[0, 0, 0, 0] = 0.0

    for split in ("train", "val", "test"):
        np.savez(tmp_path / f"{split}.npz", x=x_train_raw, y=y_train_raw)

    loaded = load_dataset(tmp_path, batch_size=16)
    assert float(loaded["x_train"][..., 0].mean()) == pytest.approx(0.0, abs=1e-5)
    assert float(loaded["x_train"][..., 0].std()) == pytest.approx(1.0, abs=1e-4)
    assert np.array_equal(loaded["x_train"][..., 1], x_train_raw[..., 1])
    assert loaded["y_train"][0, 0, 0, 0] == 0.0


def test_h5py_fallback_reader_with_pytables_layout(tmp_path: Path) -> None:
    df = _make_synthetic_traffic_df(num_timesteps=80, num_nodes=6)
    h5_file = tmp_path / "synthetic_metr.h5"
    with h5py.File(h5_file, "w") as f:
        grp = f.create_group("df")
        grp.create_dataset("axis0", data=np.asarray(df.columns, dtype="S16"))
        grp.create_dataset("axis1", data=df.index.to_numpy(dtype="datetime64[ns]").astype(np.int64))
        grp.create_dataset("block0_values", data=df.values.astype(np.float32))

    out_dir = tmp_path / "out_h5"
    meta = preprocess_dataset(
        h5_path=h5_file,
        output_dir=out_dir,
        dataset_name="SYNTH_H5",
        expected_num_nodes=6,
    )
    assert meta["num_nodes"] == 6
    assert (out_dir / "train.npz").is_file()
    assert (out_dir / "val.npz").is_file()
    assert (out_dir / "test.npz").is_file()
    assert (out_dir / "scaler.json").is_file()


# ---------------------------------------------------------------------------
# 5. Adjacency supports, deterministic subsampling & masked metrics
# ---------------------------------------------------------------------------


def test_doubletransition_supports_and_isolated_node_safety() -> None:
    adj = np.array(
        [
            [0.0, 2.0, 1.0, 0.0],
            [0.5, 0.0, 0.5, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],  # isolated zero-degree node
        ],
        dtype=np.float32,
    )
    supports = build_supports(adj, adj_type="doubletransition")
    assert len(supports) == 2
    for mat in supports:
        assert mat.shape == (4, 4)
        assert np.isfinite(mat).all()
        assert np.allclose(mat[:3].sum(axis=1), 1.0, atol=1e-6)
        assert np.allclose(mat[3], 0.0)


def test_sample_fixed_subset_determinism() -> None:
    x = np.arange(200 * 2, dtype=np.float32).reshape(200, 2)
    y = x * 2.0
    x1, y1, idx1 = sample_fixed_subset(x, y, num_samples=64, seed=42)
    x2, y2, idx2 = sample_fixed_subset(x, y, num_samples=64, seed=42)
    _, _, idx3 = sample_fixed_subset(x, y, num_samples=64, seed=99)

    assert len(idx1) == 64
    assert np.array_equal(idx1, idx2)
    assert np.array_equal(x1, x2) and np.array_equal(y1, y2)
    assert not np.array_equal(idx1, idx3)


def test_masked_metrics_exact_zero_exclusion_and_finite_gradients() -> None:
    preds = torch.tensor([[[10.0, 999.0], [20.0, 30.0]]], requires_grad=True)  # (1, 2, 2)
    labels = torch.tensor([[[12.0, 0.0], [18.0, 30.0]]])

    # Only 3 valid entries: |10-12|=2, |20-18|=2, |30-30|=0 -> MAE = 4/3, RMSE = sqrt(8/3)
    mae = masked_mae(preds, labels, null_val=0.0)
    rmse = masked_rmse(preds, labels, null_val=0.0)
    mape = masked_mape(preds, labels, null_val=0.0, as_percent=True)

    assert mae.item() == pytest.approx(4.0 / 3.0, rel=1e-6)
    assert rmse.item() == pytest.approx(np.sqrt(8.0 / 3.0), rel=1e-6)
    expected_mape_pct = ((2.0 / 12.0) + (2.0 / 18.0) + 0.0) / 3.0 * 100.0
    assert mape.item() == pytest.approx(expected_mape_pct, rel=1e-6)

    # Ensure backward through masked_mape has zero NaNs on the 0.0-label position!
    (mae + mape).backward()
    assert preds.grad is not None
    assert torch.isfinite(preds.grad).all()
    assert preds.grad[0, 0, 1].item() == 0.0

    # Horizon aggregation check on (B, 12, N)
    p12 = torch.full((2, 12, 4), 50.0)
    y12 = torch.full((2, 12, 4), 48.0)
    y12[:, 0, 0] = 0.0
    metrics = compute_horizon_metrics(p12, y12, horizons=(3, 6, 12), mape_in_percent=True)
    assert set(metrics.keys()) == {"horizon_3", "horizon_6", "horizon_12", "average_all"}
    assert metrics["horizon_3"]["mae"] == pytest.approx(2.0, rel=1e-6)
    assert metrics["average_all"]["mae"] == pytest.approx(2.0, rel=1e-6)
