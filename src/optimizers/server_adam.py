"""Unified server-side Adam trainer supporting 9 synchronous/asynchronous modes.

Implements:
1) ``sync_adam`` (tau = 0)
2) ``plain_async_adam``
3) ``staleness_aware`` (effective lr eta / (1 + tau))
4) ``global_exp_adam`` (h(tau) = exp(-lambda * tau) on G1/G2/G3; Group C gate = 1.0)
5) ``dasgd`` (penalty W / (tau + W) & dynamic momentum tau / (tau + W) in server-side Adam)
6) ``adam_ga`` (per-parameter running avg C_j of |delta_theta|, gap_j = |theta_curr - theta_snap| / (C_j + eps))
7) ``pgsg_adam`` (h_k(tau) = exp(-lambda_k * tau) after bias correction on G1/G2/G3; Group C gate = 1.0)
8) ``sync_const_mult`` (constant per-group multipliers c_k on G1/G2/G3; Group C gate = 1.0; tau = 0)
9) ``async_const_mult`` (constant per-group multipliers c_k on G1/G2/G3; Group C gate = 1.0; async)

Mandatory invariants:
- 1-based Adam bias correction: t = s + 1 (denominators 1 - beta1^(s+1), 1 - beta2^(s+1)).
- BatchNorm: worker forward passes run in train() mode and send (batch_mean, batch_var);
  server folds them into running buffers via EMA only when applying the packet.
- Predictions are inverse_transformed to original mph scale; targets y are ALREADY in mph
  and are NEVER inverse_transformed.
- Single temporal padding happens inside gwnet.forward() — no external F.pad.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Optional, Union

import numpy as np
import torch
import torch.nn as nn

from src.data.loader import (
    StandardScaler,
    masked_mae,
    masked_mape,
    masked_rmse,
    prepare_batch,
)
from src.models.gwnet import PARAMETER_GROUP_ORDER, gwnet
from src.schedules.fifo import (
    FixedDelayFIFOSchedule,
    GradientPacket,
    ModelSnapshot,
    capture_model_snapshot,
)


SYNC_MODES: tuple[str, ...] = ("sync_adam", "sync_const_mult")
ASYNC_MODES: tuple[str, ...] = (
    "plain_async_adam",
    "staleness_aware",
    "global_exp_adam",
    "dasgd",
    "adam_ga",
    "pgsg_adam",
    "async_const_mult",
)
VALID_MODES: tuple[str, ...] = SYNC_MODES + ASYNC_MODES
FUNCTIONAL_GROUPS: tuple[str, ...] = ("G1", "G2", "G3")


def _compute_grad_list_norm(grad_list: list[torch.Tensor]) -> tuple[float, bool]:
    """Compute global L2 norm of a list of tensors using _foreach_norm + 1 .item() when homogeneous."""
    if not grad_list:
        return 0.0, True
    first_dev = grad_list[0].device
    same_device = all(g.device == first_dev for g in grad_list)
    if same_device:
        norms = torch._foreach_norm(grad_list, ord=2)
        total_norm = float(torch.linalg.vector_norm(torch.stack(norms).float()).item())
        return total_norm, True

    total_sq = 0.0
    for g in grad_list:
        total_sq += float(torch.sum(g.float() ** 2).item())
    return math.sqrt(total_sq), False


def _clip_grad_dict_(
    grads: dict[str, torch.Tensor],
    max_norm: Optional[float],
) -> float:
    """In-place global L2 norm gradient clipping over a dict of gradient tensors."""
    if not grads:
        return 0.0
    grad_list = [g.detach() for g in grads.values()]
    total_norm, same_device = _compute_grad_list_norm(grad_list)
    if max_norm is not None and max_norm > 0.0 and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        if same_device:
            torch._foreach_mul_(grad_list, scale)
        else:
            for g in grad_list:
                g.mul_(scale)
    return total_norm


class ServerAdamTrainer:
    """Unified parameter-server trainer for Graph WaveNet across all 9 experimental modes."""

    def __init__(
        self,
        model: gwnet,
        scaler: StandardScaler,
        mode: str = "sync_adam",
        schedule: Optional[Any] = None,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        adam_eps: float = 1e-8,
        gradient_clip_norm: Optional[float] = 5.0,
        global_lambda: float = 0.0,
        group_lambdas: Optional[dict[str, float]] = None,
        group_multipliers: Optional[dict[str, float]] = None,
        ga_alpha: float = 1.0,
        gap_eps: float = 1e-8,
        num_workers: Optional[int] = None,
        device: Optional[Union[torch.device, str]] = None,
        use_amp: bool = False,
        track_c_running: Optional[bool] = None,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode '{mode}'. Expected one of {VALID_MODES}.")
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {weight_decay}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid Adam betas: {betas}")
        if adam_eps <= 0.0 or gap_eps <= 0.0:
            raise ValueError(f"adam_eps and gap_eps must be > 0, got {adam_eps}, {gap_eps}")
        if global_lambda < 0.0:
            raise ValueError(f"global_lambda must be >= 0, got {global_lambda}")
        if ga_alpha < 0.0:
            raise ValueError(f"ga_alpha must be >= 0, got {ga_alpha}")

        self.mode: str = mode
        self.scaler: StandardScaler = scaler
        self.lr: float = float(lr)
        self.weight_decay: float = float(weight_decay)
        self.betas: tuple[float, float] = (float(betas[0]), float(betas[1]))
        self.adam_eps: float = float(adam_eps)
        self.gradient_clip_norm: Optional[float] = (
            None if gradient_clip_norm is None else float(gradient_clip_norm)
        )
        self.global_lambda: float = float(global_lambda)
        self.ga_alpha: float = float(ga_alpha)
        self.gap_eps: float = float(gap_eps)

        # Validate functional-group lambdas (Group C is ALWAYS 1.0, never attenuated)
        parsed_lambdas: dict[str, float] = {g: 0.0 for g in FUNCTIONAL_GROUPS}
        if group_lambdas is not None:
            for k, v in group_lambdas.items():
                if k == "C":
                    if float(v) != 0.0:
                        raise ValueError("Group C cannot be attenuated; lambda_C must remain 0.0.")
                    continue
                if k not in FUNCTIONAL_GROUPS:
                    raise ValueError(f"Invalid group '{k}' in group_lambdas.")
                if float(v) < 0.0:
                    raise ValueError(f"group_lambdas['{k}'] must be >= 0.0, got {v}")
                parsed_lambdas[k] = float(v)
        self.group_lambdas: dict[str, float] = parsed_lambdas

        # Validate constant per-group multipliers (Group C is ALWAYS 1.0)
        parsed_mults: dict[str, float] = {g: 1.0 for g in FUNCTIONAL_GROUPS}
        if group_multipliers is not None:
            for k, v in group_multipliers.items():
                if k == "C":
                    if float(v) != 1.0:
                        raise ValueError("Group C multiplier must remain strictly 1.0.")
                    continue
                if k not in FUNCTIONAL_GROUPS:
                    raise ValueError(f"Invalid group '{k}' in group_multipliers.")
                if float(v) <= 0.0:
                    raise ValueError(f"group_multipliers['{k}'] must be > 0.0, got {v}")
                parsed_mults[k] = float(v)
        self.group_multipliers: dict[str, float] = parsed_mults

        if schedule is None and mode in SYNC_MODES:
            self.schedule: Optional[Any] = FixedDelayFIFOSchedule(tau=0)
        else:
            self.schedule = schedule

        if num_workers is not None:
            self.num_workers: int = int(num_workers)
        elif self.schedule is not None and hasattr(self.schedule, "num_workers"):
            self.num_workers = int(self.schedule.num_workers)
        else:
            self.num_workers = 1
        if self.num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {self.num_workers}")

        if device is not None:
            self.device = torch.device(device)
        else:
            first_param = next(model.parameters(), None)
            self.device = first_param.device if first_param is not None else torch.device("cpu")

        self.model: gwnet = model.to(self.device)
        self.param_map: dict[str, nn.Parameter] = {
            name: param for name, param in self.model.named_parameters() if param.requires_grad
        }
        self.param_to_group: dict[str, str] = {
            name: self.model.classify_parameter_name(name) for name in self.param_map
        }
        self.bn_modules: dict[str, nn.BatchNorm2d] = {
            name: mod for name, mod in self.model.named_modules() if isinstance(mod, nn.BatchNorm2d)
        }

        # Reusable worker model copy (avoids per-step deepcopy overhead)
        self._worker_model: gwnet = copy.deepcopy(self.model).to(self.device)
        self._worker_param_map: dict[str, nn.Parameter] = {
            name: param
            for name, param in self._worker_model.named_parameters()
            if param.requires_grad
        }
        self._worker_bn_modules: dict[str, nn.BatchNorm2d] = {
            name: mod
            for name, mod in self._worker_model.named_modules()
            if isinstance(mod, nn.BatchNorm2d)
        }

        # Server-side Adam moment estimates and Gap-Aware running average C_j
        self.m: dict[str, torch.Tensor] = {
            name: torch.zeros_like(param, device=self.device)
            for name, param in self.param_map.items()
        }
        self.r: dict[str, torch.Tensor] = {
            name: torch.zeros_like(param, device=self.device)
            for name, param in self.param_map.items()
        }
        self.c_running: dict[str, torch.Tensor] = {
            name: torch.zeros_like(param, device=self.device)
            for name, param in self.param_map.items()
        }

        self.server_step: int = 0
        self.applied_staleness: list[int] = []
        self.last_gap_by_group: dict[str, float] = {g: 0.0 for g in PARAMETER_GROUP_ORDER}

        # Optional FP16 autocast (CUDA only; disabled by default) & conditional c_running tracking
        self.use_amp: bool = bool(use_amp) and (self.device.type == "cuda")
        self.track_c_running: bool = (
            (self.mode == "adam_ga") if track_c_running is None else bool(track_c_running)
        )
        if self.use_amp:
            self._grad_scaler: Optional[torch.amp.GradScaler] = torch.amp.GradScaler(
                "cuda", enabled=True
            )
            self._amp_dummy_opt: Optional[torch.optim.Optimizer] = torch.optim.SGD(
                list(self._worker_param_map.values()), lr=0.0
            )
        else:
            self._grad_scaler = None
            self._amp_dummy_opt = None

        # Precomputed per-group tensor lists for vectorized torch._foreach_* Adam updates
        self._group_names: dict[str, list[str]] = {g: [] for g in PARAMETER_GROUP_ORDER}
        for name in self.param_map:
            self._group_names[self.param_to_group[name]].append(name)
        self._group_params: dict[str, list[nn.Parameter]] = {
            g: [self.param_map[n] for n in names] for g, names in self._group_names.items()
        }
        self._group_m: dict[str, list[torch.Tensor]] = {
            g: [self.m[n] for n in names] for g, names in self._group_names.items()
        }
        self._group_r: dict[str, list[torch.Tensor]] = {
            g: [self.r[n] for n in names] for g, names in self._group_names.items()
        }
        self._group_c: dict[str, list[torch.Tensor]] = {
            g: [self.c_running[n] for n in names] for g, names in self._group_names.items()
        }

        # Register persistent BN forward_pre_hooks once (toggled via _capture_bn_stats)
        self._capture_bn_stats: bool = False
        self._captured_bn_stats: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._bn_hook_handles: list[Any] = []
        for bn_name, bn_mod in self._worker_bn_modules.items():
            def _make_bn_hook(layer_name: str):
                def _pre_hook(_module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
                    if not self._capture_bn_stats:
                        return
                    inp = inputs[0]
                    with torch.no_grad():
                        n_elems = inp.shape[0] * inp.shape[2] * inp.shape[3]
                        b_var, b_mean = torch.var_mean(
                            inp.float(), dim=(0, 2, 3), unbiased=(n_elems > 1)
                        )
                        self._captured_bn_stats[layer_name] = (b_mean.detach(), b_var.detach())

                return _pre_hook

            self._bn_hook_handles.append(
                bn_mod.register_forward_pre_hook(_make_bn_hook(bn_name))
            )

    @property
    def mean_applied_staleness(self) -> float:
        if not self.applied_staleness:
            return 0.0
        return float(np.mean(self.applied_staleness))

    def compute_group_gates(self, tau: int) -> dict[str, float]:
        """Return effective scalar gate per parameter group for staleness ``tau``."""
        tau_f = float(tau)
        if self.mode in ("sync_adam", "plain_async_adam", "adam_ga"):
            return {g: 1.0 for g in PARAMETER_GROUP_ORDER}
        if self.mode == "staleness_aware":
            gate = 1.0 / (1.0 + tau_f)
            return {g: gate for g in PARAMETER_GROUP_ORDER}
        if self.mode == "global_exp_adam":
            gate = math.exp(-self.global_lambda * tau_f)
            return {"G1": gate, "G2": gate, "G3": gate, "C": 1.0}
        if self.mode == "dasgd":
            w_f = float(self.num_workers)
            gate = w_f / (tau_f + w_f)
            return {g: gate for g in PARAMETER_GROUP_ORDER}
        if self.mode == "pgsg_adam":
            return {
                "G1": math.exp(-self.group_lambdas["G1"] * tau_f),
                "G2": math.exp(-self.group_lambdas["G2"] * tau_f),
                "G3": math.exp(-self.group_lambdas["G3"] * tau_f),
                "C": 1.0,
            }
        if self.mode in ("sync_const_mult", "async_const_mult"):
            return {
                "G1": self.group_multipliers["G1"],
                "G2": self.group_multipliers["G2"],
                "G3": self.group_multipliers["G3"],
                "C": 1.0,
            }
        raise ValueError(f"Unsupported mode: {self.mode}")

    def capture_snapshot(self) -> ModelSnapshot:
        """Capture current server parameters and BN running buffers at ``self.server_step``."""
        return capture_model_snapshot(self.model, version=self.server_step)

    def _load_snapshot_into_worker(self, snapshot: ModelSnapshot) -> None:
        with torch.no_grad():
            for name, param in self._worker_param_map.items():
                param.copy_(snapshot.params[name].to(device=param.device, dtype=param.dtype))
            for bn_name, bn_mod in self._worker_bn_modules.items():
                bufs = snapshot.bn_buffers.get(bn_name, {})
                if bn_mod.running_mean is not None and "running_mean" in bufs:
                    bn_mod.running_mean.copy_(bufs["running_mean"].to(device=bn_mod.running_mean.device))
                if bn_mod.running_var is not None and "running_var" in bufs:
                    bn_mod.running_var.copy_(bufs["running_var"].to(device=bn_mod.running_var.device))
                if bn_mod.num_batches_tracked is not None and "num_batches_tracked" in bufs:
                    bn_mod.num_batches_tracked.copy_(
                        bufs["num_batches_tracked"].to(device=bn_mod.num_batches_tracked.device)
                    )

    def compute_worker_packet(
        self,
        x_batch: Any,
        y_batch: Any,
        worker_id: int = 0,
        snapshot: Optional[ModelSnapshot] = None,
        store_batch: bool = False,
    ) -> GradientPacket:
        """Run a worker forward/backward pass in train() mode and construct a GradientPacket.

        - Captures per-BN-layer ``(batch_mean, batch_var)`` via forward_pre_hook.
        - Applies ``scaler.inverse_transform`` ONLY to model predictions (NEVER to target ``y``).
        - Feeds ``(B, 2, N, 12)`` directly to ``gwnet`` without external ``F.pad``.
        """
        snap = self.capture_snapshot() if snapshot is None else snapshot
        self._load_snapshot_into_worker(snap)
        self._worker_model.train()
        self._worker_model.zero_grad(set_to_none=True)

        self._captured_bn_stats = {}
        self._capture_bn_stats = True
        rng_state: Optional[dict[str, torch.Tensor]] = None
        try:
            x_model, y_speed = prepare_batch(x_batch, y_batch, device=self.device)
            if store_batch:
                rng_state = {"cpu": torch.get_rng_state()}
                if self.device.type == "cuda":
                    rng_state["cuda"] = torch.cuda.get_rng_state(self.device)

            if self.use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    output = self._worker_model(x_model)  # (B, 12, N, 1); internal padding only
                preds_mph = self.scaler.inverse_transform(output.float().squeeze(-1))
            else:
                output = self._worker_model(x_model)  # (B, 12, N, 1); internal padding only
                preds_mph = self.scaler.inverse_transform(output.squeeze(-1))  # (B, 12, N) in mph

            loss = masked_mae(preds_mph, y_speed, null_val=0.0)

            if self.use_amp:
                assert self._grad_scaler is not None and self._amp_dummy_opt is not None
                self._grad_scaler.scale(loss).backward()
                self._grad_scaler.unscale_(self._amp_dummy_opt)
            else:
                loss.backward()
        finally:
            self._capture_bn_stats = False

        bn_stats = self._captured_bn_stats
        self._captured_bn_stats = {}

        grads: dict[str, torch.Tensor] = {}
        for name, param in self._worker_param_map.items():
            if param.grad is None:
                raise RuntimeError(f"Worker parameter '{name}' received grad=None.")
            grads[name] = param.grad.detach().clone()

        if self.use_amp:
            assert self._grad_scaler is not None and self._amp_dummy_opt is not None
            self._grad_scaler.step(self._amp_dummy_opt)  # lr=0.0 no-op; tracks overflow state
            self._grad_scaler.update()

        grad_norm = _clip_grad_dict_(grads, self.gradient_clip_norm)
        if self.use_amp and not math.isfinite(grad_norm):
            torch._foreach_zero_(list(grads.values()))

        return GradientPacket(
            worker_id=int(worker_id),
            snapshot_version=snap.version,
            grads=grads,
            bn_stats=bn_stats,
            loss=float(loss.item()),
            snapshot_params=snap.params,
            batch_x=x_model.detach().clone() if store_batch else None,
            batch_y=y_speed.detach().clone() if store_batch else None,
            rng_state=rng_state,
        )

    def _fold_bn_stats(
        self, bn_stats: dict[str, tuple[torch.Tensor, torch.Tensor]]
    ) -> None:
        """Fold worker batch_mean & batch_var into server BN running buffers via EMA."""
        with torch.no_grad():
            for bn_name, (batch_mean, batch_var) in bn_stats.items():
                bn_mod = self.bn_modules.get(bn_name)
                if bn_mod is None or not bn_mod.track_running_stats:
                    continue
                momentum = 0.1 if bn_mod.momentum is None else float(bn_mod.momentum)
                if bn_mod.running_mean is not None:
                    bm = batch_mean.to(
                        device=bn_mod.running_mean.device, dtype=bn_mod.running_mean.dtype
                    )
                    bn_mod.running_mean.mul_(1.0 - momentum).add_(bm, alpha=momentum)
                if bn_mod.running_var is not None:
                    bv = batch_var.to(
                        device=bn_mod.running_var.device, dtype=bn_mod.running_var.dtype
                    )
                    bn_mod.running_var.mul_(1.0 - momentum).add_(bv, alpha=momentum)
                if bn_mod.num_batches_tracked is not None:
                    bn_mod.num_batches_tracked.add_(1)

    def apply_packet(
        self,
        packet: GradientPacket,
        update_c_running: Optional[bool] = None,
    ) -> dict[str, Any]:
        """Apply an arriving GradientPacket to the server model using 1-based bias-corrected Adam."""
        tau = self.server_step - int(packet.snapshot_version)
        if tau < 0:
            raise ValueError(
                f"Invalid negative staleness tau={tau} "
                f"(server_step={self.server_step}, snapshot_version={packet.snapshot_version})."
            )
        if self.mode in SYNC_MODES and tau != 0:
            raise ValueError(f"Mode '{self.mode}' requires staleness == 0, got tau={tau}.")

        # Gather gradients without unnecessary .clone() unless clipping is actually required
        grads: dict[str, torch.Tensor] = {}
        for name, param in self.param_map.items():
            if name not in packet.grads:
                raise KeyError(f"GradientPacket is missing gradient for parameter '{name}'.")
            g = packet.grads[name].detach()
            if g.device != param.device or g.dtype != param.dtype:
                g = g.to(device=param.device, dtype=param.dtype)
            grads[name] = g

        grad_list_all = list(grads.values())
        grad_norm, same_device = _compute_grad_list_norm(grad_list_all)
        if (
            self.gradient_clip_norm is not None
            and self.gradient_clip_norm > 0.0
            and grad_norm > self.gradient_clip_norm
        ):
            scale = self.gradient_clip_norm / (grad_norm + 1e-6)
            clipped_list = [g.clone() for g in grad_list_all]
            if same_device:
                torch._foreach_mul_(clipped_list, scale)
            else:
                for g in clipped_list:
                    g.mul_(scale)
            grads = dict(zip(grads.keys(), clipped_list))

        # Fold worker BN statistics into server running buffers at application time
        if packet.bn_stats:
            self._fold_bn_stats(packet.bn_stats)

        s = self.server_step
        t = s + 1  # 1-based Adam bias correction counter (no div-by-zero at s = 0)
        beta1, beta2 = self.betas
        bc1 = 1.0 - (beta1 ** t)
        bc2 = 1.0 - (beta2 ** t)
        sqrt_bc2 = math.sqrt(bc2)
        group_gates = self.compute_group_gates(tau)
        do_update_c = self.track_c_running if update_c_running is None else bool(update_c_running)

        gap_sums: dict[str, float] = {g: 0.0 for g in PARAMETER_GROUP_ORDER}
        gap_counts: dict[str, int] = {g: 0 for g in PARAMETER_GROUP_ORDER}

        with torch.no_grad():
            if self.mode == "adam_ga":
                for name, param in self.param_map.items():
                    group = self.param_to_group[name]
                    g_eff = grads[name]
                    if self.weight_decay != 0.0:
                        g_eff = g_eff.add(param, alpha=self.weight_decay)

                    m_state = self.m[name]
                    r_state = self.r[name]
                    m_state.mul_(beta1).add_(g_eff, alpha=1.0 - beta1)
                    r_state.mul_(beta2).addcmul_(g_eff, g_eff, value=1.0 - beta2)

                    m_hat = m_state / bc1
                    r_hat = r_state / bc2
                    base_step = m_hat / (torch.sqrt(r_hat) + self.adam_eps)

                    if (
                        tau > 0
                        and s > 0
                        and packet.snapshot_params is not None
                        and name in packet.snapshot_params
                    ):
                        snap_p = packet.snapshot_params[name].to(
                            device=param.device, dtype=param.dtype
                        )
                        disp = (param - snap_p).abs()
                        gap = disp / (self.c_running[name] + self.gap_eps)
                        penalty = 1.0 / (1.0 + self.ga_alpha * gap)
                        delta = -self.lr * penalty * base_step
                        gap_sums[group] += float(gap.sum().item())
                        gap_counts[group] += int(gap.numel())
                    else:
                        delta = -self.lr * base_step

                    param.add_(delta)

                    abs_update = delta.abs()
                    c_state = self.c_running[name]
                    c_state.mul_(float(s) / float(t)).add_(abs_update, alpha=1.0 / float(t))
            else:
                # Vectorized torch._foreach_* Adam update per group (G1, G2, G3, C)
                is_dasgd = self.mode == "dasgd"
                if is_dasgd:
                    w_f = float(self.num_workers)
                    dasgd_alpha = w_f / (float(tau) + w_f)
                    dasgd_gamma = float(tau) / (float(tau) + w_f)

                for group in PARAMETER_GROUP_ORDER:
                    names = self._group_names[group]
                    if not names:
                        continue
                    params_g = self._group_params[group]
                    m_g = self._group_m[group]
                    r_g = self._group_r[group]
                    g_list = [grads[n] for n in names]

                    if self.weight_decay != 0.0:
                        g_eff = torch._foreach_add(g_list, params_g, alpha=self.weight_decay)
                    else:
                        g_eff = g_list

                    if is_dasgd:
                        g_eff = torch._foreach_mul(g_eff, dasgd_alpha)
                        torch._foreach_add_(g_eff, m_g, alpha=dasgd_gamma)

                    torch._foreach_mul_(m_g, beta1)
                    torch._foreach_add_(m_g, g_eff, alpha=1.0 - beta1)
                    torch._foreach_mul_(r_g, beta2)
                    torch._foreach_addcmul_(r_g, g_eff, g_eff, value=1.0 - beta2)

                    denom = torch._foreach_sqrt(r_g)
                    torch._foreach_div_(denom, sqrt_bc2)
                    torch._foreach_add_(denom, self.adam_eps)

                    step_size = -self.lr * group_gates[group] / bc1
                    if do_update_c:
                        deltas = torch._foreach_div(m_g, denom)
                        torch._foreach_mul_(deltas, step_size)
                        torch._foreach_add_(params_g, deltas)
                        abs_deltas = torch._foreach_abs(deltas)
                        c_g = self._group_c[group]
                        torch._foreach_mul_(c_g, float(s) / float(t))
                        torch._foreach_add_(c_g, abs_deltas, alpha=1.0 / float(t))
                    else:
                        torch._foreach_addcdiv_(params_g, m_g, denom, value=step_size)

        self.last_gap_by_group = {
            g: (gap_sums[g] / gap_counts[g] if gap_counts[g] > 0 else 0.0)
            for g in PARAMETER_GROUP_ORDER
        }

        self.server_step += 1
        self.applied_staleness.append(int(tau))

        # Validation guard: async modes must observe non-zero staleness after >10 updates
        if self.mode in ASYNC_MODES and self.server_step > 10 and self.mean_applied_staleness == 0.0:
            raise ValueError(
                f"Async mode '{self.mode}' recorded mean_applied_staleness == 0.0 "
                f"after {self.server_step} updates. Check that an asynchronous schedule "
                "(tau > 0 or W > 1) is attached."
            )

        return {
            "server_step": self.server_step,
            "staleness": int(tau),
            "loss": packet.loss,
            "grad_norm": grad_norm,
            "gates": group_gates,
            "bias_correction1": bc1,
            "bias_correction2": bc2,
            "gap_by_group": dict(self.last_gap_by_group),
        }

    def step(
        self,
        x_batch: Any,
        y_batch: Any,
        store_batch: bool = False,
        pre_apply_hook: Optional[Callable[["ServerAdamTrainer", GradientPacket], Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Dispatch one worker mini-batch through the attached schedule and apply ready packet."""
        if self.schedule is None:
            raise ValueError(
                f"Cannot call step() without an attached schedule in mode '{self.mode}'."
            )

        worker_id = self.schedule.next_worker_id()
        snapshot = self.capture_snapshot()
        self.schedule.record_snapshot(snapshot)

        packet = self.compute_worker_packet(
            x_batch=x_batch,
            y_batch=y_batch,
            worker_id=worker_id,
            snapshot=snapshot,
            store_batch=store_batch,
        )
        ready_packet = self.schedule.submit(packet)
        if ready_packet is None:
            return None

        if pre_apply_hook is not None:
            pre_apply_hook(self, ready_packet)

        need_c = True if (store_batch or pre_apply_hook is not None) else None
        result = self.apply_packet(ready_packet, update_c_running=need_c)
        self.schedule.record_applied(result["staleness"], worker_id=ready_packet.worker_id)
        return result

    def flush(
        self,
        pre_apply_hook: Optional[Callable[["ServerAdamTrainer", GradientPacket], Any]] = None,
    ) -> list[dict[str, Any]]:
        """Drain and apply all remaining queued packets from the attached schedule."""
        if self.schedule is None:
            return []
        results: list[dict[str, Any]] = []
        for pkt in self.schedule.flush():
            if pre_apply_hook is not None:
                pre_apply_hook(self, pkt)
            res = self.apply_packet(pkt)
            self.schedule.record_applied(res["staleness"], worker_id=pkt.worker_id)
            results.append(res)
        return results

    def evaluate(self, x_batch: Any, y_batch: Any) -> dict[str, float]:
        """Evaluate server model in eval() mode using server BN running buffers."""
        self.model.eval()
        with torch.no_grad():
            x_model, y_speed = prepare_batch(x_batch, y_batch, device=self.device)
            output = self.model(x_model)
            preds_mph = self.scaler.inverse_transform(output.squeeze(-1))
            mae = float(masked_mae(preds_mph, y_speed, null_val=0.0).item())
            rmse = float(masked_rmse(preds_mph, y_speed, null_val=0.0).item())
            mape = float(masked_mape(preds_mph, y_speed, null_val=0.0, as_percent=True).item())
        return {"mae": mae, "rmse": rmse, "mape": mape}
