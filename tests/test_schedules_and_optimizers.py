"""Unit tests for src/schedules/ (FIFO & Event-Driven) and src/optimizers/ (ServerAdamTrainer)."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import StandardScaler, build_supports, masked_mae, prepare_batch  # noqa: E402
from src.models import gwnet  # noqa: E402
from src.optimizers import ASYNC_MODES, SYNC_MODES, VALID_MODES, ServerAdamTrainer  # noqa: E402
from src.schedules import (  # noqa: E402
    ALLOWED_FIXED_TAUS,
    EventDrivenSchedule,
    FixedDelayFIFOSchedule,
    GradientPacket,
)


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
    """Generate (x, y) where x[..., 0] is z-scored, x[..., 1] is time_in_day, y is mph with exact 0.0 missing."""
    rng = np.random.default_rng(seed)
    x = np.empty((batch_size, 12, num_nodes, 2), dtype=np.float32)
    x[..., 0] = rng.normal(0.0, 1.0, size=(batch_size, 12, num_nodes)).astype(np.float32)
    x[..., 1] = rng.uniform(0.0, 1.0, size=(batch_size, 12, num_nodes)).astype(np.float32)

    y = np.empty((batch_size, 12, num_nodes, 2), dtype=np.float32)
    y[..., 0] = rng.uniform(20.0, 70.0, size=(batch_size, 12, num_nodes)).astype(np.float32)
    y[..., 1] = rng.uniform(0.0, 1.0, size=(batch_size, 12, num_nodes)).astype(np.float32)
    # Inject exact 0.0 missing readings
    y[0, 0, :3, 0] = 0.0
    y[-1, -1, -2:, 0] = 0.0
    return x, y


# ---------------------------------------------------------------------------
# 1. 1-based Adam bias correction (t = s + 1)
# ---------------------------------------------------------------------------


def test_one_based_adam_bias_correction_first_step() -> None:
    model = _make_small_gwnet(num_nodes=12, seed=1)
    scaler = StandardScaler(mean=50.0, std=10.0)
    beta1, beta2 = 0.9, 0.999
    lr = 1e-3
    eps = 1e-8
    wd = 1e-4

    trainer = ServerAdamTrainer(
        model=model,
        scaler=scaler,
        mode="sync_adam",
        lr=lr,
        weight_decay=wd,
        betas=(beta1, beta2),
        adam_eps=eps,
        gradient_clip_norm=5.0,
    )

    x0, y0 = _make_synthetic_batch(seed=10)
    theta0 = {name: p.detach().clone() for name, p in model.named_parameters()}
    pkt0 = trainer.compute_worker_packet(x0, y0, worker_id=0)
    res0 = trainer.apply_packet(pkt0)

    # First step s = 0 uses t = s + 1 = 1 -> no division by zero
    assert res0["server_step"] == 1
    assert res0["bias_correction1"] == pytest.approx(1.0 - beta1**1, rel=1e-12)
    assert res0["bias_correction2"] == pytest.approx(1.0 - beta2**1, rel=1e-12)

    # Verify exact numerical match against manual 1-based Adam formula on step s = 0
    for name, p in model.named_parameters():
        g_eff = pkt0.grads[name] + wd * theta0[name]
        m1 = (1.0 - beta1) * g_eff
        r1 = (1.0 - beta2) * (g_eff * g_eff)
        m_hat = m1 / (1.0 - beta1**1)
        r_hat = r1 / (1.0 - beta2**1)
        expected_p = theta0[name] - lr * m_hat / (torch.sqrt(r_hat) + eps)
        assert torch.isfinite(p).all()
        assert torch.allclose(p, expected_p, atol=1e-6, rtol=1e-5), f"Mismatch in {name} at s=0"

    # Second step s = 1 uses t = s + 1 = 2
    x1, y1 = _make_synthetic_batch(seed=11)
    res1 = trainer.step(x1, y1)
    assert res1 is not None
    assert res1["server_step"] == 2
    assert res1["bias_correction1"] == pytest.approx(1.0 - beta1**2, rel=1e-12)
    assert res1["bias_correction2"] == pytest.approx(1.0 - beta2**2, rel=1e-12)


# ---------------------------------------------------------------------------
# 2. BatchNorm worker stats & server EMA folding
# ---------------------------------------------------------------------------


def test_batchnorm_worker_stats_and_server_ema_folding() -> None:
    model = _make_small_gwnet(num_nodes=12, seed=2)
    scaler = StandardScaler(mean=50.0, std=10.0)
    schedule = FixedDelayFIFOSchedule(tau=2)
    trainer = ServerAdamTrainer(
        model=model,
        scaler=scaler,
        mode="plain_async_adam",
        schedule=schedule,
    )

    init_means = {k: m.running_mean.detach().clone() for k, m in trainer.bn_modules.items()}
    init_vars = {k: m.running_var.detach().clone() for k, m in trainer.bn_modules.items()}

    # Submit first 2 packets (queued while filling FIFO of tau=2) -> server BN buffers MUST stay untouched
    x0, y0 = _make_synthetic_batch(seed=20)
    x1, y1 = _make_synthetic_batch(seed=21)
    assert trainer.step(x0, y0) is None
    assert trainer.step(x1, y1) is None

    for k, m in trainer.bn_modules.items():
        assert torch.equal(m.running_mean, init_means[k])
        assert torch.equal(m.running_var, init_vars[k])
        assert int(m.num_batches_tracked.item()) == 0

    # Inspect queued packet 0's BN stats before applying
    queued_pkt0 = schedule._packet_queue[0]
    assert len(queued_pkt0.bn_stats) == 8
    bm0, bv0 = queued_pkt0.bn_stats["bn.0"]

    # 3rd submission pops packet 0 and folds its batch_mean/batch_var into server BN via EMA
    x2, y2 = _make_synthetic_batch(seed=22)
    res = trainer.step(x2, y2)
    assert res is not None

    bn0 = trainer.bn_modules["bn.0"]
    mom = float(bn0.momentum)
    expected_mean = (1.0 - mom) * init_means["bn.0"] + mom * bm0
    expected_var = (1.0 - mom) * init_vars["bn.0"] + mom * bv0
    assert torch.allclose(bn0.running_mean, expected_mean, atol=1e-6)
    assert torch.allclose(bn0.running_var, expected_var, atol=1e-6)
    assert int(bn0.num_batches_tracked.item()) == 1


# ---------------------------------------------------------------------------
# 3. Predictions inverse_transformed, targets untouched in mph
# ---------------------------------------------------------------------------


def test_predictions_inverse_transformed_and_targets_untouched() -> None:
    model = _make_small_gwnet(num_nodes=12, seed=3)
    scaler = StandardScaler(mean=54.5, std=12.3)
    trainer = ServerAdamTrainer(model=model, scaler=scaler, mode="sync_adam")

    x, y = _make_synthetic_batch(seed=30)
    y_before = y.copy()

    # Run evaluation and check exact match with manual inverse_transform(pred) vs raw y
    eval_metrics = trainer.evaluate(x, y)
    assert np.array_equal(y, y_before)

    model.eval()
    with torch.no_grad():
        x_model, y_speed = prepare_batch(x, y)
        out = model(x_model)  # no external F.pad
        preds_mph = scaler.inverse_transform(out.squeeze(-1))
        expected_mae = float(masked_mae(preds_mph, y_speed, null_val=0.0).item())
        wrong_mae_if_y_scaled = float(
            masked_mae(preds_mph, scaler.inverse_transform(y_speed), null_val=0.0).item()
        )

    assert eval_metrics["mae"] == pytest.approx(expected_mae, rel=1e-6)
    assert abs(eval_metrics["mae"] - wrong_mae_if_y_scaled) > 100.0


# ---------------------------------------------------------------------------
# 4. Fixed-delay FIFO schedule tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tau", ALLOWED_FIXED_TAUS)
def test_fifo_schedule_exact_staleness_and_buffer_bounds(tau: int) -> None:
    schedule = FixedDelayFIFOSchedule(tau=tau)
    assert schedule.num_workers == tau + 1
    assert schedule.is_async == (tau > 0)

    model = _make_small_gwnet(num_nodes=8, seed=4)
    server_version = 0
    total_submissions = tau + 25

    for _ in range(total_submissions):
        w_id = schedule.next_worker_id()
        assert 0 <= w_id < tau + 1
        schedule.record_snapshot(model, version=server_version)
        assert schedule.num_snapshots <= tau + 1

        pkt = GradientPacket(worker_id=w_id, snapshot_version=server_version, grads={}, bn_stats={})
        ready = schedule.submit(pkt)
        assert schedule.num_queued <= tau

        if ready is not None:
            staleness = server_version - ready.snapshot_version
            schedule.record_applied(staleness, worker_id=ready.worker_id)
            server_version += 1

    # Flush remaining queued packets
    for ready in schedule.flush():
        staleness = server_version - ready.snapshot_version
        schedule.record_applied(staleness, worker_id=ready.worker_id)
        server_version += 1

    assert schedule.num_queued == 0
    applied = schedule.applied_staleness
    assert len(applied) == total_submissions

    if tau == 0:
        assert all(s == 0 for s in applied)
    else:
        # Ramp-up s < tau: staleness = s; steady-state s >= tau (and flushed): staleness == tau exact!
        assert applied[:tau] == list(range(tau))
        assert all(s == tau for s in applied[tau:])


def test_fifo_schedule_rejects_invalid_tau() -> None:
    with pytest.raises(ValueError):
        FixedDelayFIFOSchedule(tau=3)
    with pytest.raises(ValueError):
        FixedDelayFIFOSchedule(tau=-1)


# ---------------------------------------------------------------------------
# 5. Event-driven schedule (W = 4) heterogeneous delays
# ---------------------------------------------------------------------------


def test_event_driven_schedule_w4_heterogeneous_delays() -> None:
    schedule = EventDrivenSchedule(
        num_workers=4,
        speed_ratios=(1.0, 0.85, 0.70, 0.55),
        jitter_cv=0.25,
        seed=42,
    )
    assert schedule.num_workers == 4
    assert schedule.is_async is True

    server_version = 0
    for _ in range(250):
        w_id = schedule.next_worker_id()
        pkt = GradientPacket(worker_id=w_id, snapshot_version=server_version, grads={}, bn_stats={})
        ready = schedule.submit(pkt)
        if ready is not None:
            staleness = server_version - ready.snapshot_version
            schedule.record_applied(staleness, worker_id=ready.worker_id)
            server_version += 1

    stats = schedule.stats()
    assert stats["count"] > 200
    assert 2.0 <= stats["mean"] <= 4.0  # E[tau] ≈ W - 1 = 3.0
    assert stats["std"] > 0.0
    assert stats["max"] > stats["mean"]
    assert sum(stats["histogram"].values()) == stats["count"]
    assert any(k > 0 for k in stats["histogram"])

    # Slowest worker (idx 3) should experience higher average staleness than fastest worker (idx 0)
    assert stats["per_worker_mean"][3] > stats["per_worker_mean"][0]

    # Lightweight trace calibration helper is deterministic for same seed
    trace_a = schedule.simulate_staleness_trace(num_steps=300, warmup_steps=20, seed=99)
    trace_b = schedule.simulate_staleness_trace(num_steps=300, warmup_steps=20, seed=99)
    assert trace_a == trace_b
    assert 2.0 <= float(np.mean(trace_a)) <= 4.0


# ---------------------------------------------------------------------------
# 6. All 9 modes run cleanly without NaN/Inf
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", VALID_MODES)
def test_all_nine_modes_run_without_nan(mode: str) -> None:
    model = _make_small_gwnet(num_nodes=12, seed=100)
    init_params = {n: p.detach().clone() for n, p in model.named_parameters()}
    scaler = StandardScaler(mean=50.0, std=10.0)

    if mode in SYNC_MODES:
        schedule = FixedDelayFIFOSchedule(tau=0)
    elif mode == "pgsg_adam":
        schedule = EventDrivenSchedule(num_workers=4, seed=42)
    else:
        schedule = FixedDelayFIFOSchedule(tau=2)

    trainer = ServerAdamTrainer(
        model=model,
        scaler=scaler,
        mode=mode,
        schedule=schedule,
        lr=1e-3,
        weight_decay=1e-4,
        gradient_clip_norm=5.0,
        global_lambda=0.1,
        group_lambdas={"G1": 0.2, "G2": 0.05, "G3": 0.1},
        group_multipliers={"G1": 0.5, "G2": 0.8, "G3": 0.7},
        ga_alpha=1.0,
    )

    applied_steps = 0
    batch_idx = 0
    while applied_steps < 14:
        x, y = _make_synthetic_batch(batch_size=4, num_nodes=12, seed=200 + batch_idx)
        res = trainer.step(x, y)
        batch_idx += 1
        if res is not None:
            applied_steps += 1
            assert math.isfinite(res["loss"])
            assert res["gates"]["C"] == 1.0 or mode in ("staleness_aware", "dasgd")

    assert trainer.server_step == 14
    if mode in ASYNC_MODES:
        assert trainer.mean_applied_staleness > 0.0

    # Verify zero NaN/Inf across all parameters, Adam moments, and C_j; verify parameters moved
    moved = 0
    for name, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"Non-finite parameter {name} in mode {mode}"
        assert torch.isfinite(trainer.m[name]).all()
        assert torch.isfinite(trainer.r[name]).all()
        assert torch.isfinite(trainer.c_running[name]).all()
        if not torch.equal(p, init_params[name]):
            moved += 1
    assert moved == len(init_params)

    if mode == "adam_ga":
        # Running average C_j must be strictly positive after updates
        assert all(float(c.mean().item()) > 0.0 for c in trainer.c_running.values())


# ---------------------------------------------------------------------------
# 7. Group C gate strictly 1.0 on global_exp_adam, pgsg_adam, const_mult
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,kwargs",
    [
        ("global_exp_adam", {"global_lambda": 0.25}),
        ("pgsg_adam", {"group_lambdas": {"G1": 0.4, "G2": 0.1, "G3": 0.2}}),
        ("async_const_mult", {"group_multipliers": {"G1": 0.25, "G2": 0.5, "G3": 0.75}}),
        ("sync_const_mult", {"group_multipliers": {"G1": 0.25, "G2": 0.5, "G3": 0.75}}),
    ],
)
def test_group_c_gate_strictly_one_and_matches_unattenuated_adam(
    mode: str, kwargs: dict
) -> None:
    base_model = _make_small_gwnet(num_nodes=12, seed=55)
    scaler = StandardScaler(mean=50.0, std=10.0)
    tau = 0 if mode in SYNC_MODES else 4

    ref_mode = "sync_adam" if mode in SYNC_MODES else "plain_async_adam"
    ref_trainer = ServerAdamTrainer(
        model=copy.deepcopy(base_model),
        scaler=scaler,
        mode=ref_mode,
        schedule=FixedDelayFIFOSchedule(tau=tau),
    )
    test_trainer = ServerAdamTrainer(
        model=copy.deepcopy(base_model),
        scaler=scaler,
        mode=mode,
        schedule=FixedDelayFIFOSchedule(tau=tau),
        **kwargs,
    )

    gates = test_trainer.compute_group_gates(tau=4)
    assert gates["C"] == 1.0
    if mode == "global_exp_adam":
        expected = math.exp(-0.25 * 4)
        assert gates["G1"] == pytest.approx(expected)
        assert gates["G2"] == pytest.approx(expected)
        assert gates["G3"] == pytest.approx(expected)
    elif mode == "pgsg_adam":
        assert gates["G1"] == pytest.approx(math.exp(-0.4 * 4))
        assert gates["G2"] == pytest.approx(math.exp(-0.1 * 4))
        assert gates["G3"] == pytest.approx(math.exp(-0.2 * 4))

    # Apply the exact same packet sequence to both trainers and compare Group C bit-for-bit
    x0, y0 = _make_synthetic_batch(seed=500)
    pkt0 = ref_trainer.compute_worker_packet(x0, y0, worker_id=0)
    ref_trainer.apply_packet(pkt0)
    test_trainer.apply_packet(pkt0)

    # Craft a second packet (stale with tau=1 for async modes, tau=0 for sync mode)
    x1, y1 = _make_synthetic_batch(seed=501)
    snap_ver = 1 if mode in SYNC_MODES else 0
    pkt1 = ref_trainer.compute_worker_packet(x1, y1, worker_id=1)
    pkt1.snapshot_version = snap_ver
    ref_trainer.apply_packet(pkt1)
    test_trainer.apply_packet(pkt1)

    for name, ref_p in ref_trainer.param_map.items():
        test_p = test_trainer.param_map[name]
        group = test_trainer.param_to_group[name]
        if group == "C":
            assert torch.allclose(test_p, ref_p, atol=1e-7), f"Group C param {name} diverged in {mode}"
        else:
            # Functional groups G1/G2/G3 are attenuated/scaled differently from plain Adam
            assert not torch.allclose(test_p, ref_p, atol=1e-7), (
                f"Group {group} param {name} was unexpectedly unscaled in {mode}"
            )


# ---------------------------------------------------------------------------
# 8. Async mode zero-staleness validation guard (>10 updates -> ValueError)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["plain_async_adam", "pgsg_adam"])
def test_async_mode_zero_staleness_guard_raises_after_10_updates(mode: str) -> None:
    model = _make_small_gwnet(num_nodes=12, seed=77)
    scaler = StandardScaler(mean=50.0, std=10.0)
    trainer = ServerAdamTrainer(
        model=model,
        scaler=scaler,
        mode=mode,
        schedule=FixedDelayFIFOSchedule(tau=0),  # Misconfigured zero-delay schedule
        group_lambdas={"G1": 0.1, "G2": 0.1, "G3": 0.1},
    )

    # First 10 updates (server_step 1..10) do not raise yet
    for i in range(10):
        x, y = _make_synthetic_batch(seed=700 + i)
        res = trainer.step(x, y)
        assert res is not None
        assert res["staleness"] == 0

    assert trainer.server_step == 10
    assert trainer.mean_applied_staleness == 0.0

    # 11th update (>10 updates with mean_applied_staleness == 0.0) MUST raise ValueError
    x11, y11 = _make_synthetic_batch(seed=711)
    with pytest.raises(ValueError, match="mean_applied_staleness == 0.0"):
        trainer.step(x11, y11)
