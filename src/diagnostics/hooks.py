"""Component-level staleness diagnostics for RQ1 & RQ2 (Eqs. 10-16).

Runs only on ``N_ev = 200`` evenly spaced server steps when ``enable_diagnostics=True``,
and NEVER mutates server model weights, BatchNorm buffers, Adam state, or RNG state.

Computes for groups ``G1``, ``G2``, ``G3``, and control reference ``C``:
- Gradient alignment: ``CS_k`` (Eq. 10) & ``RGE_k`` (Eq. 11)
- Functional drift on fixed probe batch ``X_probe`` (``n_probe = 64``):
  ``FD_G2``, ``FD_G3`` (Eq. 12), ``D_A`` & ``D_P`` (``FD_G1``, Eqs. 13a-13b), and ``FD_C``
- One-step counterfactual validation-loss impact ``Delta_L_val_k`` (Eq. 14) on fixed
  validation subset ``V = 1024`` in ``eval()`` mode
- Parameter displacement ``PD_k`` (Eq. 15) & Gap-Aware ``GAP_k`` (Eq. 16)
- Long-format CSV export ready for ``statsmodels`` / ``R lme4`` mixed-effects models.
"""

from __future__ import annotations

import copy
import csv
import math
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn

from src.data.loader import masked_mae, prepare_batch
from src.models.gwnet import PARAMETER_GROUP_ORDER, gwnet, nconv
from src.optimizers.server_adam import ServerAdamTrainer, _clip_grad_dict_
from src.schedules.fifo import GradientPacket, ModelSnapshot


CSV_FIELDNAMES: tuple[str, ...] = (
    "run_id",
    "dataset",
    "schedule",
    "mode",
    "seed",
    "tau_config",
    "event_idx",
    "server_step",
    "worker_id",
    "snapshot_version",
    "tau",
    "group",
    "CS",
    "RGE",
    "FD",
    "DA",
    "DP",
    "PD",
    "GAP",
    "delta_L_val",
    "val_loss_stale",
    "val_loss_fresh",
)


def build_diagnostic_steps(
    total_updates: int,
    num_events: int = 200,
    start_step: int = 0,
) -> set[int]:
    """Build up to ``num_events`` evenly spaced integer server step indices in ``[start_step, total_updates - 1]``."""
    if total_updates <= start_step or num_events <= 0:
        return set()
    span = total_updates - start_step
    count = min(int(num_events), span)
    if count == 1:
        return {int(start_step)}
    raw = np.linspace(start_step, total_updates - 1, num=count)
    steps = {int(round(v)) for v in raw.tolist()}
    return steps


def _save_rng_state(device: torch.device) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng_state(state: dict[str, torch.Tensor], device: torch.device) -> None:
    if "cpu" in state:
        torch.set_rng_state(state["cpu"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device=device)


def _load_params_and_bn(
    model: nn.Module,
    params: dict[str, torch.Tensor],
    bn_buffers: dict[str, dict[str, torch.Tensor]],
) -> None:
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in params:
                param.copy_(params[name].to(device=param.device, dtype=param.dtype))
        for bn_name, mod in model.named_modules():
            if isinstance(mod, nn.BatchNorm2d) and bn_name in bn_buffers:
                bufs = bn_buffers[bn_name]
                if mod.running_mean is not None and "running_mean" in bufs:
                    mod.running_mean.copy_(bufs["running_mean"].to(device=mod.running_mean.device))
                if mod.running_var is not None and "running_var" in bufs:
                    mod.running_var.copy_(bufs["running_var"].to(device=mod.running_var.device))
                if mod.num_batches_tracked is not None and "num_batches_tracked" in bufs:
                    mod.num_batches_tracked.copy_(
                        bufs["num_batches_tracked"].to(device=mod.num_batches_tracked.device)
                    )


def _prepare_model_input_x(
    x: Union[np.ndarray, torch.Tensor],
    in_dim: int,
    device: torch.device,
) -> torch.Tensor:
    x_t = torch.as_tensor(x, dtype=torch.float32, device=device)
    if x_t.ndim != 4:
        raise ValueError(f"Expected 4D input tensor, got shape {tuple(x_t.shape)}")
    # Raw .npz layout is (B, T, N, C); model layout is (B, C, N, T)
    if x_t.shape[1] != in_dim and x_t.shape[3] == in_dim:
        return x_t.transpose(1, 3).contiguous()
    return x_t.contiguous()


def _prepare_val_subset(
    val_x: Union[np.ndarray, torch.Tensor],
    val_y: Union[np.ndarray, torch.Tensor],
    in_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_t = torch.as_tensor(val_x, dtype=torch.float32, device=device)
    y_t = torch.as_tensor(val_y, dtype=torch.float32, device=device)
    if x_t.shape[1] != in_dim and x_t.shape[3] == in_dim:
        return prepare_batch(x_t, y_t, device=device)
    y_speed = y_t[..., 0].contiguous() if y_t.ndim == 4 else y_t.contiguous()
    return x_t.contiguous(), y_speed


class ComponentDiagnosticsHook:
    """Non-invasive diagnostic observer evaluating Eqs. 10-16 before packet application."""

    def __init__(
        self,
        probe_x: Union[np.ndarray, torch.Tensor],
        val_subset_x: Union[np.ndarray, torch.Tensor],
        val_subset_y: Union[np.ndarray, torch.Tensor],
        probe_y: Optional[Union[np.ndarray, torch.Tensor]] = None,
        enable_diagnostics: bool = True,
        total_updates: Optional[int] = None,
        num_events: int = 200,
        diagnostic_steps: Optional[Sequence[int]] = None,
        eps: float = 1e-8,
        eval_batch_size: int = 64,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self._raw_probe_x = probe_x
        self._raw_probe_y = probe_y
        self._raw_val_x = val_subset_x
        self._raw_val_y = val_subset_y

        self.enable_diagnostics: bool = bool(enable_diagnostics)
        self.eps: float = float(eps)
        self.eval_batch_size: int = int(eval_batch_size)
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}

        if diagnostic_steps is not None:
            self.diagnostic_steps: Optional[set[int]] = {int(s) for s in diagnostic_steps}
        elif total_updates is not None:
            self.diagnostic_steps = build_diagnostic_steps(
                total_updates=int(total_updates), num_events=int(num_events)
            )
        else:
            self.diagnostic_steps = None

        self.records: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self._event_counter: int = 0

        self._nconv = nconv()
        self._scratch_cur_model: Optional[gwnet] = None
        self._scratch_old_model: Optional[gwnet] = None
        self._cached_device: Optional[torch.device] = None
        self._probe_x_dev: Optional[torch.Tensor] = None
        self._val_x_dev: Optional[torch.Tensor] = None
        self._val_y_dev: Optional[torch.Tensor] = None

    def should_run(self, server_step: int) -> bool:
        """Return True iff diagnostics should run at ``server_step``."""
        if not self.enable_diagnostics:
            return False
        if self.diagnostic_steps is not None:
            return int(server_step) in self.diagnostic_steps
        return True

    def _ensure_scratch_and_tensors(self, trainer: ServerAdamTrainer) -> None:
        dev = trainer.device
        if self._scratch_cur_model is None or self._cached_device != dev:
            self._scratch_cur_model = copy.deepcopy(trainer.model).to(dev)
            self._scratch_old_model = copy.deepcopy(trainer.model).to(dev)
            self._probe_x_dev = _prepare_model_input_x(
                self._raw_probe_x, in_dim=trainer.model.in_dim, device=dev
            )
            self._val_x_dev, self._val_y_dev = _prepare_val_subset(
                self._raw_val_x, self._raw_val_y, in_dim=trainer.model.in_dim, device=dev
            )
            self._cached_device = dev

    def _compute_fresh_gradients(
        self,
        trainer: ServerAdamTrainer,
        cur_snap: ModelSnapshot,
        packet: GradientPacket,
    ) -> dict[str, torch.Tensor]:
        if packet.batch_x is None or packet.batch_y is None:
            raise ValueError(
                "GradientPacket must contain batch_x and batch_y (pass store_batch=True) "
                "to compute fresh reference gradients for CS/RGE/counterfactual diagnostics."
            )

        assert self._scratch_cur_model is not None
        cur_model = self._scratch_cur_model
        _load_params_and_bn(cur_model, cur_snap.params, cur_snap.bn_buffers)
        cur_model.train()
        cur_model.zero_grad(set_to_none=True)

        batch_x = packet.batch_x.to(device=trainer.device, dtype=torch.float32)
        batch_y = packet.batch_y.to(device=trainer.device, dtype=torch.float32)

        saved_rng = _save_rng_state(trainer.device)
        try:
            if packet.rng_state is not None:
                _restore_rng_state(packet.rng_state, trainer.device)
            output = cur_model(batch_x)
            preds_mph = trainer.scaler.inverse_transform(output.squeeze(-1))
            loss = masked_mae(preds_mph, batch_y, null_val=0.0)
            loss.backward()
        finally:
            _restore_rng_state(saved_rng, trainer.device)

        fresh_grads: dict[str, torch.Tensor] = {}
        for name, param in cur_model.named_parameters():
            if param.requires_grad:
                if param.grad is None:
                    raise RuntimeError(f"Fresh diagnostic pass produced grad=None for '{name}'.")
                fresh_grads[name] = param.grad.detach().clone()

        _clip_grad_dict_(fresh_grads, trainer.gradient_clip_norm)
        return fresh_grads

    def _compute_gradient_alignment(
        self,
        stale_grads: dict[str, torch.Tensor],
        fresh_grads: dict[str, torch.Tensor],
        param_to_group: dict[str, str],
    ) -> dict[str, dict[str, float]]:
        results: dict[str, dict[str, float]] = {}
        for group in PARAMETER_GROUP_ORDER:
            names = [n for n, g in param_to_group.items() if g == group]
            if not names:
                results[group] = {"CS": 0.0, "RGE": 0.0}
                continue

            g_stale = torch.cat([stale_grads[n].detach().double().reshape(-1) for n in names])
            g_fresh = torch.cat([fresh_grads[n].detach().double().reshape(-1) for n in names])

            dot = float(torch.dot(g_stale, g_fresh).item())
            norm_s = float(torch.linalg.vector_norm(g_stale).item())
            norm_f = float(torch.linalg.vector_norm(g_fresh).item())
            diff_norm = float(torch.linalg.vector_norm(g_stale - g_fresh).item())

            cs = dot / (norm_s * norm_f + self.eps)
            rge = diff_norm / (norm_f + self.eps)
            results[group] = {"CS": float(cs), "RGE": float(rge)}
        return results

    def _compute_functional_drift(
        self,
        trainer: ServerAdamTrainer,
        cur_snap: ModelSnapshot,
        old_params: dict[str, torch.Tensor],
    ) -> dict[str, Any]:
        assert self._scratch_cur_model is not None
        assert self._scratch_old_model is not None
        assert self._probe_x_dev is not None

        cur_model = self._scratch_cur_model
        old_model = self._scratch_old_model
        probe_x = self._probe_x_dev

        _load_params_and_bn(cur_model, cur_snap.params, cur_snap.bn_buffers)
        _load_params_and_bn(old_model, old_params, cur_snap.bn_buffers)
        cur_model.eval()
        old_model.eval()

        with torch.no_grad():
            cur_out, cur_inter = cur_model(probe_x, return_intermediates=True)

            # G1: Adjacency drift D_A (Eq. 13a) & propagation drift D_P = FD_G1 (Eq. 13b)
            adp_cur = cur_inter["adp"]
            adp_old = old_model.compute_adaptive_adj()
            if adp_cur is not None and adp_old is not None:
                da_num = float(torch.linalg.norm(adp_old - adp_cur, ord="fro").item())
                da_den = float(torch.linalg.norm(adp_cur, ord="fro").item())
                d_a = da_num / (da_den + self.eps)

                dp_layers: list[float] = []
                for l_idx in range(cur_model.total_layers):
                    h_l = cur_inter["g2_outputs"][l_idx]
                    p_old = self._nconv(h_l, adp_old)
                    p_cur = self._nconv(h_l, adp_cur)
                    num = float(torch.linalg.vector_norm((p_old - p_cur).double()).item())
                    den = float(torch.linalg.vector_norm(p_cur.double()).item())
                    dp_layers.append(num / (den + self.eps))
                d_p = float(np.mean(dp_layers))
            else:
                d_a = 0.0
                d_p = 0.0

            # G2: Layer-wise gated TCN functional drift (Eq. 12)
            fd_g2_layers: list[float] = []
            for l_idx in range(cur_model.total_layers):
                z_in = cur_inter["g2_inputs"][l_idx]
                phi_cur = cur_inter["g2_outputs"][l_idx]
                phi_old = old_model.apply_g2_layer(l_idx, z_in)
                num = float(torch.linalg.vector_norm((phi_old - phi_cur).double()).item())
                den = float(torch.linalg.vector_norm(phi_cur.double()).item())
                fd_g2_layers.append(num / (den + self.eps))
            fd_g2 = float(np.mean(fd_g2_layers))

            # G3: Layer-wise GCN MLP functional drift (Eq. 12)
            fd_g3_layers: list[float] = []
            if cur_model.gconv is not None and cur_inter["g3_inputs"]:
                for l_idx in range(cur_model.total_layers):
                    h_in = cur_inter["g3_inputs"][l_idx]
                    phi_cur = cur_inter["g3_outputs"][l_idx]
                    phi_old = old_model.apply_g3_layer(l_idx, h_in)
                    num = float(torch.linalg.vector_norm((phi_old - phi_cur).double()).item())
                    den = float(torch.linalg.vector_norm(phi_cur.double()).item())
                    fd_g3_layers.append(num / (den + self.eps))
                fd_g3 = float(np.mean(fd_g3_layers))
            else:
                fd_g3 = 0.0

            # Group C (reference): swap ONLY Group C parameters to snapshot values
            cur_param_dict = dict(cur_model.named_parameters())
            c_names = [n for n, g in trainer.param_to_group.items() if g == "C"]
            for name in c_names:
                cur_param_dict[name].copy_(
                    old_params[name].to(
                        device=cur_param_dict[name].device, dtype=cur_param_dict[name].dtype
                    )
                )
            c_old_out = cur_model(probe_x)
            for name in c_names:
                cur_param_dict[name].copy_(
                    cur_snap.params[name].to(
                        device=cur_param_dict[name].device, dtype=cur_param_dict[name].dtype
                    )
                )
            c_num = float(torch.linalg.vector_norm((c_old_out - cur_out).double()).item())
            c_den = float(torch.linalg.vector_norm(cur_out.double()).item())
            fd_c = c_num / (c_den + self.eps)

        return {
            "DA": float(d_a),
            "DP": float(d_p),
            "FD": {
                "G1": float(d_p),
                "G2": float(fd_g2),
                "G3": float(fd_g3),
                "C": float(fd_c),
            },
        }

    def _eval_masked_mae_on_subset(
        self,
        model: gwnet,
        trainer: ServerAdamTrainer,
    ) -> float:
        assert self._val_x_dev is not None and self._val_y_dev is not None
        model.eval()
        total_samples = self._val_x_dev.shape[0]
        total_abs_err = 0.0
        total_valid = 0.0

        with torch.no_grad():
            for start in range(0, total_samples, self.eval_batch_size):
                end = min(total_samples, start + self.eval_batch_size)
                x_chunk = self._val_x_dev[start:end]
                y_chunk = self._val_y_dev[start:end]
                out = model(x_chunk)
                preds_mph = trainer.scaler.inverse_transform(out.squeeze(-1))
                mask = (y_chunk != 0.0).to(dtype=preds_mph.dtype)
                total_abs_err += float((torch.abs(preds_mph - y_chunk) * mask).sum().item())
                total_valid += float(mask.sum().item())

        if total_valid == 0.0:
            return 0.0
        return total_abs_err / total_valid

    def _compute_counterfactual_impact(
        self,
        trainer: ServerAdamTrainer,
        cur_snap: ModelSnapshot,
        stale_grads: dict[str, torch.Tensor],
        fresh_grads: dict[str, torch.Tensor],
    ) -> dict[str, dict[str, float]]:
        assert self._scratch_cur_model is not None
        eval_model = self._scratch_cur_model
        _load_params_and_bn(eval_model, cur_snap.params, cur_snap.bn_buffers)
        eval_model.eval()

        eval_params = dict(eval_model.named_parameters())
        t = trainer.server_step + 1
        beta1, beta2 = trainer.betas
        bc1 = 1.0 - (beta1 ** t)
        bc2 = 1.0 - (beta2 ** t)

        def _one_step_adam(
            param_names: list[str],
            grad_source: dict[str, torch.Tensor],
        ) -> None:
            with torch.no_grad():
                for name in param_names:
                    theta_cur = cur_snap.params[name].to(
                        device=trainer.device, dtype=eval_params[name].dtype
                    )
                    g = grad_source[name].to(device=trainer.device, dtype=theta_cur.dtype)
                    if trainer.weight_decay != 0.0:
                        g = g + trainer.weight_decay * theta_cur
                    m_copy = trainer.m[name].detach().clone()
                    r_copy = trainer.r[name].detach().clone()
                    m_new = m_copy.mul(beta1).add(g, alpha=1.0 - beta1)
                    r_new = r_copy.mul(beta2).addcmul(g, g, value=1.0 - beta2)
                    m_hat = m_new / bc1
                    r_hat = r_new / bc2
                    theta_plus = theta_cur - trainer.lr * (
                        m_hat / (torch.sqrt(r_hat) + trainer.adam_eps)
                    )
                    eval_params[name].copy_(theta_plus)

        def _restore_group(param_names: list[str]) -> None:
            with torch.no_grad():
                for name in param_names:
                    eval_params[name].copy_(
                        cur_snap.params[name].to(
                            device=eval_params[name].device, dtype=eval_params[name].dtype
                        )
                    )

        results: dict[str, dict[str, float]] = {}
        for group in PARAMETER_GROUP_ORDER:
            names = [n for n, g in trainer.param_to_group.items() if g == group]
            if not names:
                results[group] = {
                    "val_loss_stale": 0.0,
                    "val_loss_fresh": 0.0,
                    "delta_L_val": 0.0,
                }
                continue

            _one_step_adam(names, stale_grads)
            loss_stale = self._eval_masked_mae_on_subset(eval_model, trainer)

            _one_step_adam(names, fresh_grads)
            loss_fresh = self._eval_masked_mae_on_subset(eval_model, trainer)

            _restore_group(names)

            results[group] = {
                "val_loss_stale": float(loss_stale),
                "val_loss_fresh": float(loss_fresh),
                "delta_L_val": float(loss_stale - loss_fresh),
            }

        return results

    def _compute_displacement(
        self,
        trainer: ServerAdamTrainer,
        cur_snap: ModelSnapshot,
        old_params: dict[str, torch.Tensor],
    ) -> dict[str, dict[str, float]]:
        results: dict[str, dict[str, float]] = {}
        for group in PARAMETER_GROUP_ORDER:
            names = [n for n, g in trainer.param_to_group.items() if g == group]
            if not names:
                results[group] = {"PD": 0.0, "GAP": 0.0}
                continue

            cur_vec = torch.cat([cur_snap.params[n].detach().double().reshape(-1) for n in names])
            old_vec = torch.cat(
                [
                    old_params[n].detach().to(device=cur_vec.device).double().reshape(-1)
                    for n in names
                ]
            )
            c_vec = torch.cat(
                [
                    trainer.c_running[n].detach().to(device=cur_vec.device).double().reshape(-1)
                    for n in names
                ]
            )

            diff_norm = float(torch.linalg.vector_norm(cur_vec - old_vec).item())
            cur_norm = float(torch.linalg.vector_norm(cur_vec).item())
            pd_k = diff_norm / (cur_norm + self.eps)

            gap_entries = torch.abs(cur_vec - old_vec) / (c_vec + self.eps)
            gap_k = float(gap_entries.mean().item())
            results[group] = {"PD": float(pd_k), "GAP": float(gap_k)}
        return results

    def __call__(
        self,
        trainer: ServerAdamTrainer,
        packet: GradientPacket,
        force: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Evaluate all component diagnostics (Eqs. 10-16) without modifying server state."""
        if not force and not self.should_run(trainer.server_step):
            return None

        self._ensure_scratch_and_tensors(trainer)

        cur_snap = trainer.capture_snapshot()
        old_params = packet.snapshot_params if packet.snapshot_params is not None else cur_snap.params
        tau = int(trainer.server_step - int(packet.snapshot_version))

        # Clone stale grads and ensure identical clipping parity with fresh grads
        stale_grads: dict[str, torch.Tensor] = {
            name: packet.grads[name].detach().to(device=trainer.device).clone()
            for name in trainer.param_map
        }
        _clip_grad_dict_(stale_grads, trainer.gradient_clip_norm)

        fresh_grads = self._compute_fresh_gradients(trainer, cur_snap, packet)
        align = self._compute_gradient_alignment(stale_grads, fresh_grads, trainer.param_to_group)
        drift = self._compute_functional_drift(trainer, cur_snap, old_params)
        cf = self._compute_counterfactual_impact(trainer, cur_snap, stale_grads, fresh_grads)
        disp = self._compute_displacement(trainer, cur_snap, old_params)

        event_idx = self._event_counter
        self._event_counter += 1

        event_groups: dict[str, dict[str, float]] = {}
        for group in PARAMETER_GROUP_ORDER:
            is_g1 = group == "G1"
            da_val: float = drift["DA"] if is_g1 else math.nan
            dp_val: float = drift["DP"] if is_g1 else math.nan

            row = {
                "run_id": self.metadata.get("run_id", ""),
                "dataset": self.metadata.get("dataset", ""),
                "schedule": self.metadata.get("schedule", ""),
                "mode": self.metadata.get("mode", trainer.mode),
                "seed": self.metadata.get("seed", ""),
                "tau_config": self.metadata.get("tau_config", ""),
                "event_idx": event_idx,
                "server_step": int(trainer.server_step),
                "worker_id": int(packet.worker_id),
                "snapshot_version": int(packet.snapshot_version),
                "tau": tau,
                "group": group,
                "CS": align[group]["CS"],
                "RGE": align[group]["RGE"],
                "FD": drift["FD"][group],
                "DA": da_val,
                "DP": dp_val,
                "PD": disp[group]["PD"],
                "GAP": disp[group]["GAP"],
                "delta_L_val": cf[group]["delta_L_val"],
                "val_loss_stale": cf[group]["val_loss_stale"],
                "val_loss_fresh": cf[group]["val_loss_fresh"],
            }
            self.records.append(row)
            event_groups[group] = {
                "CS": row["CS"],
                "RGE": row["RGE"],
                "FD": row["FD"],
                "DA": row["DA"],
                "DP": row["DP"],
                "PD": row["PD"],
                "GAP": row["GAP"],
                "delta_L_val": row["delta_L_val"],
                "val_loss_stale": row["val_loss_stale"],
                "val_loss_fresh": row["val_loss_fresh"],
            }

        event_summary: dict[str, Any] = {
            "event_idx": event_idx,
            "server_step": int(trainer.server_step),
            "worker_id": int(packet.worker_id),
            "snapshot_version": int(packet.snapshot_version),
            "tau": tau,
            "DA": drift["DA"],
            "DP": drift["DP"],
            "groups": event_groups,
        }
        self.events.append(event_summary)
        return event_summary

    def export_csv(
        self,
        csv_path: Union[str, Path],
        include_control: bool = True,
    ) -> Path:
        """Export recorded diagnostic events to tidy CSV ready for statsmodels / R lme4."""
        out_path = Path(csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        rows = (
            self.records
            if include_control
            else [r for r in self.records if r["group"] != "C"]
        )

        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(CSV_FIELDNAMES))
            writer.writeheader()
            for row in rows:
                formatted = {}
                for k in CSV_FIELDNAMES:
                    v = row[k]
                    if isinstance(v, float) and math.isnan(v):
                        formatted[k] = ""
                    else:
                        formatted[k] = v
                writer.writerow(formatted)

        return out_path
