"""Unit tests for src/diagnostics/ (Eqs. 10-16 hooks & Section IV-C stability metrics)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import StandardScaler, build_supports  # noqa: E402
from src.diagnostics import (  # noqa: E402
    CSV_FIELDNAMES,
    ComponentDiagnosticsHook,
    build_diagnostic_steps,
    compute_stability_metrics,
    is_diverged,
    sd10_val_mae,
    spike_count,
    updates_to_target,
)
from src.models import PARAMETER_GROUP_ORDER, gwnet  # noqa: E402
from src.optimizers import ServerAdamTrainer  # noqa: E402
from src.schedules import FixedDelayFIFOSchedule  # noqa: E402


def _make_small_gwnet(num_nodes: int = 12, seed: int = 42) -> gwnet:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    adj = rng.random((num_nodes, num_nodes), dtype=np.float32)
    adj = (adj > 0.65).astype(np.float32) * adj
    np.fill_diagonal(adj, 1.0)
    supports = [torch.as_tensor(m, dtype=torch.float32) for m in build_supports(adj, "doubletransition")]
    return gwnet(num_nodes=num_nodes, supports=supports, dropout=0.3)


def _make_synthetic_batch(
    batch_size: int = 4,
    num_nodes: int = 12,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.empty((batch_size, 12, num_nodes, 2), dtype=np.float32)
    x[..., 0] = rng.normal(0.0, 1.0, size=(batch_size, 12, num_nodes)).astype(np.float32)
    x[..., 1] = rng.uniform(0.0, 1.0, size=(batch_size, 12, num_nodes)).astype(np.float32)

    y = np.empty((batch_size, 12, num_nodes, 2), dtype=np.float32)
    y[..., 0] = rng.uniform(20.0, 70.0, size=(batch_size, 12, num_nodes)).astype(np.float32)
    y[..., 1] = rng.uniform(0.0, 1.0, size=(batch_size, 12, num_nodes)).astype(np.float32)
    y[0, 0, :3, 0] = 0.0
    return x, y


# ---------------------------------------------------------------------------
# 1. tau == 0 identities: FD == 0, PD == 0, CS ≈ 1.0, RGE ≈ 0.0
# ---------------------------------------------------------------------------


def test_diagnostics_at_tau_zero_exact_identities() -> None:
    model = _make_small_gwnet(num_nodes=12, seed=11)
    scaler = StandardScaler(mean=50.0, std=10.0)
    trainer = ServerAdamTrainer(
        model=model,
        scaler=scaler,
        mode="sync_adam",
        schedule=FixedDelayFIFOSchedule(tau=0),
    )

    probe_x, probe_y = _make_synthetic_batch(batch_size=8, num_nodes=12, seed=101)
    val_x, val_y = _make_synthetic_batch(batch_size=16, num_nodes=12, seed=102)

    hook = ComponentDiagnosticsHook(
        probe_x=probe_x,
        probe_y=probe_y,
        val_subset_x=val_x,
        val_subset_y=val_y,
        enable_diagnostics=True,
        diagnostic_steps=[0, 1],
        eval_batch_size=8,
        metadata={"run_id": "sync_test", "dataset": "SYNTH", "schedule": "fifo", "seed": 11, "tau_config": 0},
    )

    # Run 2 synchronous steps with diagnostics hook attached
    for step_i in range(2):
        x_b, y_b = _make_synthetic_batch(batch_size=4, num_nodes=12, seed=200 + step_i)
        res = trainer.step(x_b, y_b, store_batch=True, pre_apply_hook=hook)
        assert res is not None
        assert res["staleness"] == 0

    assert len(hook.events) == 2
    for ev in hook.events:
        assert ev["tau"] == 0
        assert ev["DA"] == 0.0
        assert ev["DP"] == 0.0
        for group in PARAMETER_GROUP_ORDER:
            g = ev["groups"][group]
            assert g["FD"] == 0.0
            assert g["PD"] == 0.0
            assert g["GAP"] == 0.0
            assert g["CS"] == pytest.approx(1.0, abs=1e-4)
            assert g["RGE"] == pytest.approx(0.0, abs=1e-5)
            assert g["delta_L_val"] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 2. tau > 0: finite & non-zero metrics + zero mutation of server state
# ---------------------------------------------------------------------------


def test_diagnostics_at_tau_gt_zero_finite_nonzero_and_zero_state_mutation() -> None:
    model = _make_small_gwnet(num_nodes=12, seed=22)
    scaler = StandardScaler(mean=50.0, std=10.0)
    schedule = FixedDelayFIFOSchedule(tau=4)
    trainer = ServerAdamTrainer(
        model=model,
        scaler=scaler,
        mode="plain_async_adam",
        schedule=schedule,
        lr=1e-2,  # slightly larger lr so 4-step drift & counterfactual impact are clearly non-zero
    )

    probe_x, probe_y = _make_synthetic_batch(batch_size=8, num_nodes=12, seed=301)
    val_x, val_y = _make_synthetic_batch(batch_size=16, num_nodes=12, seed=302)

    hook = ComponentDiagnosticsHook(
        probe_x=probe_x,
        probe_y=probe_y,
        val_subset_x=val_x,
        val_subset_y=val_y,
        enable_diagnostics=True,
        eval_batch_size=8,
        metadata={"run_id": "async_tau4", "dataset": "SYNTH", "schedule": "fifo", "seed": 22, "tau_config": 4},
    )

    # Prime queue and advance to steady state (s >= 4 so tau == 4 exact)
    for i in range(10):
        x_b, y_b = _make_synthetic_batch(batch_size=4, num_nodes=12, seed=400 + i)
        trainer.step(x_b, y_b, store_batch=True)

    assert trainer.server_step >= 5
    # Take the next ready stale packet from schedule without applying it yet
    w_id = schedule.next_worker_id()
    snap = trainer.capture_snapshot()
    schedule.record_snapshot(snap)
    x_new, y_new = _make_synthetic_batch(batch_size=4, num_nodes=12, seed=499)
    new_pkt = trainer.compute_worker_packet(x_new, y_new, worker_id=w_id, snapshot=snap, store_batch=True)
    stale_pkt = schedule.submit(new_pkt)
    assert stale_pkt is not None
    assert trainer.server_step - stale_pkt.snapshot_version == 4

    # Snapshot EVERY piece of server state & RNG before invoking diagnostics hook
    params_before = {n: p.detach().clone() for n, p in trainer.model.named_parameters()}
    bn_before = {
        k: (
            m.running_mean.detach().clone(),
            m.running_var.detach().clone(),
            m.num_batches_tracked.detach().clone(),
        )
        for k, m in trainer.bn_modules.items()
    }
    m_before = {n: t.detach().clone() for n, t in trainer.m.items()}
    r_before = {n: t.detach().clone() for n, t in trainer.r.items()}
    c_before = {n: t.detach().clone() for n, t in trainer.c_running.items()}
    step_before = trainer.server_step
    rng_before = torch.get_rng_state().clone()

    ev = hook(trainer, stale_pkt, force=True)
    assert ev is not None
    assert ev["tau"] == 4

    # 1) All metrics finite and strictly non-zero for tau = 4
    assert math.isfinite(ev["DA"]) and ev["DA"] > 0.0
    assert math.isfinite(ev["DP"]) and ev["DP"] > 0.0
    assert ev["groups"]["G1"]["FD"] == ev["DP"]

    for group in PARAMETER_GROUP_ORDER:
        g = ev["groups"][group]
        for key in ("CS", "RGE", "FD", "PD", "GAP", "delta_L_val", "val_loss_stale", "val_loss_fresh"):
            assert math.isfinite(g[key]), f"Non-finite {key} for {group}"
        assert g["FD"] > 0.0, f"Expected FD > 0 for {group}"
        assert g["PD"] > 0.0, f"Expected PD > 0 for {group}"
        assert g["GAP"] > 0.0, f"Expected GAP > 0 for {group}"
        assert g["RGE"] > 0.0, f"Expected RGE > 0 for {group}"
        assert -1.0 <= g["CS"] <= 1.0 + 1e-6

    # 2) Server weights, BN buffers, Adam moments, c_running, step, and RNG 100% identical!
    assert trainer.server_step == step_before
    assert torch.equal(torch.get_rng_state(), rng_before)
    for n, p in trainer.model.named_parameters():
        assert torch.equal(p, params_before[n]), f"Model param {n} was mutated by diagnostics!"
    for k, m in trainer.bn_modules.items():
        rm, rv, nbt = bn_before[k]
        assert torch.equal(m.running_mean, rm)
        assert torch.equal(m.running_var, rv)
        assert torch.equal(m.num_batches_tracked, nbt)
    for n in trainer.m:
        assert torch.equal(trainer.m[n], m_before[n]), f"Adam m[{n}] was mutated!"
        assert torch.equal(trainer.r[n], r_before[n]), f"Adam r[{n}] was mutated!"
        assert torch.equal(trainer.c_running[n], c_before[n]), f"c_running[{n}] was mutated!"


# ---------------------------------------------------------------------------
# 3. Event scheduling (N_ev = 200) & CSV export for statsmodels / R lme4
# ---------------------------------------------------------------------------


def test_diagnostics_event_scheduling_and_csv_export(tmp_path: Path) -> None:
    steps = build_diagnostic_steps(total_updates=10000, num_events=200)
    assert len(steps) == 200
    assert min(steps) == 0
    assert max(steps) == 9999

    model = _make_small_gwnet(num_nodes=12, seed=33)
    scaler = StandardScaler(mean=50.0, std=10.0)
    trainer = ServerAdamTrainer(model=model, scaler=scaler, mode="sync_adam")
    probe_x, _ = _make_synthetic_batch(batch_size=4, num_nodes=12, seed=501)
    val_x, val_y = _make_synthetic_batch(batch_size=8, num_nodes=12, seed=502)

    # Disabled hook records nothing
    disabled_hook = ComponentDiagnosticsHook(
        probe_x=probe_x,
        val_subset_x=val_x,
        val_subset_y=val_y,
        enable_diagnostics=False,
        total_updates=10,
        num_events=5,
    )
    x0, y0 = _make_synthetic_batch(batch_size=4, num_nodes=12, seed=503)
    trainer.step(x0, y0, store_batch=True, pre_apply_hook=disabled_hook)
    assert len(disabled_hook.records) == 0

    # Enabled hook with 2 evenly spaced events over 4 steps
    enabled_hook = ComponentDiagnosticsHook(
        probe_x=probe_x,
        val_subset_x=val_x,
        val_subset_y=val_y,
        enable_diagnostics=True,
        diagnostic_steps=[1, 2],
        metadata={"run_id": "r1", "dataset": "METR-LA", "schedule": "fifo", "seed": 42, "tau_config": 0},
    )
    for i in range(3):
        xb, yb = _make_synthetic_batch(batch_size=4, num_nodes=12, seed=510 + i)
        trainer.step(xb, yb, store_batch=True, pre_apply_hook=enabled_hook)

    assert len(enabled_hook.events) == 2
    assert len(enabled_hook.records) == 8  # 2 events x 4 groups (G1, G2, G3, C)

    csv_all = enabled_hook.export_csv(tmp_path / "diag_all.csv", include_control=True)
    df_all = pd.read_csv(csv_all)
    assert tuple(df_all.columns) == CSV_FIELDNAMES
    assert len(df_all) == 8
    assert set(df_all["group"]) == {"G1", "G2", "G3", "C"}
    assert df_all.loc[df_all["group"] == "G1", "DA"].notna().all()
    assert df_all.loc[df_all["group"] != "G1", "DA"].isna().all()

    csv_func = enabled_hook.export_csv(tmp_path / "diag_func.csv", include_control=False)
    df_func = pd.read_csv(csv_func)
    assert len(df_func) == 6
    assert set(df_func["group"]) == {"G1", "G2", "G3"}


# ---------------------------------------------------------------------------
# 4. Stability & update-efficiency metrics (Section IV-C)
# ---------------------------------------------------------------------------


def test_stability_metrics_exact_values_on_dummy_data() -> None:
    # 12 epochs of dummy val_mae
    history = [5.0, 4.5, 4.0, 3.8, 3.6, 3.5, 4.2, 3.4, 3.3, 3.2, 4.0, 3.1]
    updates = [100 * (i + 1) for i in range(len(history))]
    sync_baseline = 3.2  # target <= 3.2 * 1.05 = 3.36 -> first reached at idx 8 (val=3.3, upd=900)

    # sd10_val_mae: sample std (ddof=1) of last 10 entries
    expected_sd10 = float(np.std(history[-10:], ddof=1))
    assert sd10_val_mae(history) == pytest.approx(expected_sd10, rel=1e-12)

    # spike_count: check e in 5..11 where val[e] > 1.10 * median(val[e-5:e])
    # e=5: 3.5 vs 1.1*median([5.0,4.5,4.0,3.8,3.6]=4.0)=4.4 -> False
    # e=6: 4.2 vs 1.1*median([4.5,4.0,3.8,3.6,3.5]=3.8)=4.18 -> True (spike #1)
    # e=7: 3.4 vs 1.1*median([4.0,3.8,3.6,3.5,4.2]=3.8)=4.18 -> False
    # e=8: 3.3 vs 1.1*median([3.8,3.6,3.5,4.2,3.4]=3.6)=3.96 -> False
    # e=9: 3.2 vs 1.1*median([3.6,3.5,4.2,3.4,3.3]=3.5)=3.85 -> False
    # e=10: 4.0 vs 1.1*median([3.5,4.2,3.4,3.3,3.2]=3.4)=3.74 -> True (spike #2)
    # e=11: 3.1 vs 1.1*median([4.2,3.4,3.3,3.2,4.0]=3.4)=3.74 -> False
    assert spike_count(history) == 2

    # is_diverged: False for healthy run, True for NaN, Inf, or final > 2.0 * baseline
    assert is_diverged(history, sync_baseline_val_mae=sync_baseline) is False
    assert is_diverged([3.5, float("nan"), 3.2], sync_baseline_val_mae=sync_baseline) is True
    assert is_diverged([3.5, float("inf"), 3.2], sync_baseline_val_mae=sync_baseline) is True
    assert is_diverged([3.5, 3.6, 6.41], sync_baseline_val_mae=sync_baseline) is True
    assert is_diverged([3.5, 3.6, 6.40], sync_baseline_val_mae=sync_baseline) is False

    # updates_to_target: reached at 900, None if never reached
    assert updates_to_target(history, updates, sync_baseline_val_mae=sync_baseline) == 900
    assert updates_to_target([5.0, 4.5, 4.0], [100, 200, 300], sync_baseline_val_mae=3.0) is None

    # Aggregator matches individual functions
    agg = compute_stability_metrics(history, updates, sync_baseline_val_mae=sync_baseline)
    assert agg == {
        "sd10_val_mae": expected_sd10,
        "spike_count": 2,
        "is_diverged": False,
        "updates_to_target": 900,
    }
