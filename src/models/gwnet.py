"""Graph WaveNet implementation for Phase 2 Component-Wise Gradient Staleness experiments.

Aligned 100% with Phase 1 paper Sections III-B, III-D (Eqs. 3-5b, 12-13b) and IV-B:
- 8 layers (4 blocks x 2 layers, dilations [1, 2, 1, 2, 1, 2, 1, 2], receptive_field = 13).
- hidden_dim = 32 (residual_channels = dilation_channels = 32), skip_channels = 256,
  end_channels = 512, kernel_size = 2, diffusion order K = 2, node_emb_dim = 10, dropout = 0.3.
- Dead-parameter bug fix:
  1. ``self.residual_convs`` is ONLY initialized when
     ``not (gcn_bool and supports is not None)`` (and ``self.gconv`` only when active).
  2. ``self.skip_convs[i]`` is applied AFTER ``gconv[i] + residual + bn[i]`` (matching
     Wu et al., IJCAI 2019 Fig. 2), ensuring the final layer ``gconv[7]`` and ``bn[7]``
     are connected to the loss rather than discarded.
  Together this yields exactly 300,952 active trainable parameters on METR-LA
  (G1: 4,140 | G2: 33,280 | G3: 57,600 | C: 205,932) and 303,312 on PEMS-BAY,
  with 0 zero-gradient / dead parameters and all 8 G3 layers active in diagnostics.
- Single causal temporal padding is performed internally inside ``gwnet.forward()``;
  callers must NOT apply external ``F.pad`` outside the model.
- ``return_intermediates=True`` returns detached activations (``adp``, ``g2_inputs``,
  ``g2_outputs``, ``g3_inputs``, ``g3_outputs``) for Functional Drift diagnostics (Eqs. 12-13b).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


PARAMETER_GROUP_ORDER: tuple[str, ...] = ("G1", "G2", "G3", "C")


class nconv(nn.Module):
    """Parameter-free graph propagation operator P(H, A) used in diffusion convolution."""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        x = torch.einsum("ncvl,vw->ncwl", x, A)
        return x.contiguous()


class linear(nn.Module):
    """1x1 convolutional feature transformation (G3 MLP module)."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.mlp = nn.Conv2d(
            in_channels=c_in,
            out_channels=c_out,
            kernel_size=(1, 1),
            padding=(0, 0),
            stride=(1, 1),
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class gcn(nn.Module):
    """K-order diffusion graph convolution layer over predefined and adaptive supports."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        dropout: float,
        support_len: int = 3,
        order: int = 2,
    ) -> None:
        super().__init__()
        self.nconv = nconv()
        self.support_len = int(support_len)
        self.order = int(order)
        c_in_eff = (self.order * self.support_len + 1) * c_in
        self.mlp = linear(c_in_eff, c_out)
        self.dropout = float(dropout)

    def propagate_and_concat(
        self, x: torch.Tensor, support: Sequence[torch.Tensor]
    ) -> torch.Tensor:
        """Apply parameter-free K-order diffusion propagation across all supports."""
        out = [x]
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)
            for _ in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2
        return torch.cat(out, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        support: Sequence[torch.Tensor],
        return_mlp_io: bool = False,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        h_in = self.propagate_and_concat(x, support)
        mlp_out = self.mlp(h_in)
        h_out = F.dropout(mlp_out, self.dropout, training=self.training)
        if return_mlp_io:
            return h_out, h_in.detach(), mlp_out.detach()
        return h_out


class gwnet(nn.Module):
    """Graph WaveNet with dead-parameter fix, functional grouping, and drift diagnostics hooks."""

    def __init__(
        self,
        num_nodes: int,
        dropout: float = 0.3,
        supports: Optional[Sequence[torch.Tensor]] = None,
        gcn_bool: bool = True,
        addaptadj: bool = True,
        aptinit: Optional[torch.Tensor] = None,
        in_dim: int = 2,
        out_dim: int = 12,
        residual_channels: int = 32,
        dilation_channels: int = 32,
        skip_channels: int = 256,
        end_channels: int = 512,
        kernel_size: int = 2,
        blocks: int = 4,
        layers: int = 2,
        diffusion_order: int = 2,
        node_emb_dim: int = 10,
        device: Optional[Union[torch.device, str]] = None,
    ) -> None:
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.dropout = float(dropout)
        self.blocks = int(blocks)
        self.layers = int(layers)
        self.total_layers = self.blocks * self.layers
        self.gcn_bool = bool(gcn_bool)
        self.addaptadj = bool(addaptadj)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.residual_channels = int(residual_channels)
        self.dilation_channels = int(dilation_channels)
        self.skip_channels = int(skip_channels)
        self.end_channels = int(end_channels)
        self.kernel_size = int(kernel_size)
        self.diffusion_order = int(diffusion_order)
        self.node_emb_dim = int(node_emb_dim)

        target_device: Optional[torch.device] = None
        if device is not None:
            target_device = torch.device(device)
        elif supports is not None and len(supports) > 0:
            target_device = torch.as_tensor(supports[0]).device

        # Register static graph supports as buffers so .to(device) & state_dict stay in sync
        self._num_static_supports = 0
        self._supports_present = False
        self.supports_len = 0

        if supports is not None:
            self._supports_present = True
            self._num_static_supports = len(supports)
            self.supports_len += self._num_static_supports
            for idx, sup in enumerate(supports):
                sup_t = torch.as_tensor(sup, dtype=torch.float32, device=target_device).detach().clone()
                if tuple(sup_t.shape) != (self.num_nodes, self.num_nodes):
                    raise ValueError(
                        f"Support matrix {idx} has shape {tuple(sup_t.shape)}, "
                        f"expected ({self.num_nodes}, {self.num_nodes})."
                    )
                self.register_buffer(f"_static_support_{idx}", sup_t)

        # Group G1: Adaptive graph structure node embeddings (Eq. 3)
        if self.gcn_bool and self.addaptadj:
            self._supports_present = True
            if aptinit is None:
                emb1 = torch.randn(self.num_nodes, self.node_emb_dim, device=target_device)
                emb2 = torch.randn(self.node_emb_dim, self.num_nodes, device=target_device)
            else:
                apt_t = torch.as_tensor(aptinit, dtype=torch.float32, device=target_device)
                u_mat, s_vec, vh_mat = torch.linalg.svd(apt_t, full_matrices=False)
                s_sqrt = torch.sqrt(torch.clamp(s_vec[: self.node_emb_dim], min=0.0))
                emb1 = u_mat[:, : self.node_emb_dim] * s_sqrt.unsqueeze(0)
                emb2 = s_sqrt.unsqueeze(1) * vh_mat[: self.node_emb_dim, :]
            self.nodevec1 = nn.Parameter(emb1, requires_grad=True)
            self.nodevec2 = nn.Parameter(emb2, requires_grad=True)
            self.supports_len += 1
        else:
            self.register_parameter("nodevec1", None)
            self.register_parameter("nodevec2", None)

        # Active spatial path check (fixes the 8,448 dead-parameter bug in original GWNet)
        self._use_gcn = bool(self.gcn_bool and self.supports is not None)

        self.start_conv = nn.Conv2d(
            in_channels=self.in_dim,
            out_channels=self.residual_channels,
            kernel_size=(1, 1),
        )

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()

        # residual_convs is ONLY initialized when NOT (gcn_bool and supports is not None)
        self.residual_convs: Optional[nn.ModuleList] = None if self._use_gcn else nn.ModuleList()
        self.gconv: Optional[nn.ModuleList] = nn.ModuleList() if self._use_gcn else None

        receptive_field = 1
        dilations: list[int] = []

        for _ in range(self.blocks):
            additional_scope = self.kernel_size - 1
            new_dilation = 1
            for _ in range(self.layers):
                dilations.append(new_dilation)

                # Group G2: Gated dilated causal temporal convolutions (Eq. 4)
                self.filter_convs.append(
                    nn.Conv2d(
                        in_channels=self.residual_channels,
                        out_channels=self.dilation_channels,
                        kernel_size=(1, self.kernel_size),
                        dilation=(1, new_dilation),
                    )
                )
                self.gate_convs.append(
                    nn.Conv2d(
                        in_channels=self.residual_channels,
                        out_channels=self.dilation_channels,
                        kernel_size=(1, self.kernel_size),
                        dilation=(1, new_dilation),
                    )
                )

                # Control set C: 1x1 residual fallback (ONLY if GCN path is inactive)
                if self.residual_convs is not None:
                    self.residual_convs.append(
                        nn.Conv2d(
                            in_channels=self.dilation_channels,
                            out_channels=self.residual_channels,
                            kernel_size=(1, 1),
                        )
                    )

                # Control set C: skip connection (applied after full ST block) & BatchNorm
                self.skip_convs.append(
                    nn.Conv2d(
                        in_channels=self.residual_channels,
                        out_channels=self.skip_channels,
                        kernel_size=(1, 1),
                    )
                )
                self.bn.append(nn.BatchNorm2d(self.residual_channels))

                # Group G3: Diffusion graph convolution MLP
                if self.gconv is not None:
                    self.gconv.append(
                        gcn(
                            c_in=self.dilation_channels,
                            c_out=self.residual_channels,
                            dropout=self.dropout,
                            support_len=self.supports_len,
                            order=self.diffusion_order,
                        )
                    )

                new_dilation *= 2
                receptive_field += additional_scope
                additional_scope *= 2

        self.dilations: tuple[int, ...] = tuple(dilations)
        self.receptive_field = receptive_field

        # Control set C: Output readout projections
        self.end_conv_1 = nn.Conv2d(
            in_channels=self.skip_channels,
            out_channels=self.end_channels,
            kernel_size=(1, 1),
            bias=True,
        )
        self.end_conv_2 = nn.Conv2d(
            in_channels=self.end_channels,
            out_channels=self.out_dim,
            kernel_size=(1, 1),
            bias=True,
        )

        if target_device is not None:
            self.to(target_device)

    @property
    def supports(self) -> Optional[list[torch.Tensor]]:
        """Return registered static support matrices on the model's current device, or None."""
        if not self._supports_present:
            return None
        return [getattr(self, f"_static_support_{idx}") for idx in range(self._num_static_supports)]

    def compute_adaptive_adj(self) -> Optional[torch.Tensor]:
        """Compute adaptive adjacency matrix A_adp = softmax(ReLU(E1 E2^T)) (Eq. 3)."""
        if not (self._use_gcn and self.addaptadj):
            return None
        assert self.nodevec1 is not None and self.nodevec2 is not None
        return F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)

    def apply_g2_layer(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Apply gated dilated temporal convolution layer l (Eq. 4)."""
        filt = torch.tanh(self.filter_convs[layer_idx](x))
        gate = torch.sigmoid(self.gate_convs[layer_idx](x))
        return filt * gate

    def apply_g3_layer(self, layer_idx: int, h_concat: torch.Tensor) -> torch.Tensor:
        """Apply G3 MLP transformation ``gconv[l].mlp`` to concatenated diffusion features."""
        if self.gconv is None:
            raise RuntimeError("G3 graph convolution layers are not active in this model.")
        return self.gconv[layer_idx].mlp(h_concat)

    def forward(
        self,
        input: torch.Tensor,
        return_intermediates: bool = False,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, dict[str, Any]]]:
        """Run Graph WaveNet forward pass with single internal causal padding.

        Args:
            input: Tensor of shape ``(B, in_dim, num_nodes, T)``, typically ``T = 12``.
                Do NOT apply external ``F.pad`` before calling ``forward()``; left causal
                padding to ``self.receptive_field`` (13) is applied here once.
            return_intermediates: When True, returns ``(output, intermediates)`` where
                ``intermediates`` is a dict with detached tensors:
                - ``adp``: ``(N, N)`` adaptive adjacency matrix (Eq. 13a) or ``None``.
                - ``g2_inputs``: list of 8 inputs to G2 layers ``(B, 32, N, T_in_l)`` (Eq. 12).
                - ``g2_outputs``: list of 8 outputs of G2 layers ``(B, 32, N, T_out_l)``;
                  also serves as ``H_l`` (input to ``nconv``) for G1 propagation drift (Eq. 13b).
                - ``g3_inputs``: list of 8 concatenated diffusion tensors entering
                  ``gconv[l].mlp`` ``(B, (K*S+1)*32, N, T_out_l)`` (Eq. 12).
                - ``g3_outputs``: list of 8 pre-dropout outputs of ``gconv[l].mlp``
                  ``(B, 32, N, T_out_l)`` (Eq. 12).
        """
        in_len = input.size(3)
        if in_len < self.receptive_field:
            x = F.pad(input, (self.receptive_field - in_len, 0, 0, 0))
        else:
            x = input

        x = self.start_conv(x)
        skip: Optional[torch.Tensor] = None

        adp: Optional[torch.Tensor] = None
        active_supports: Optional[list[torch.Tensor]] = None
        if self._use_gcn:
            base_supports = self.supports
            assert base_supports is not None
            if self.addaptadj:
                adp = self.compute_adaptive_adj()
                assert adp is not None
                active_supports = base_supports + [adp]
            else:
                active_supports = base_supports

        g2_inputs: list[torch.Tensor] = []
        g2_outputs: list[torch.Tensor] = []
        g3_inputs: list[torch.Tensor] = []
        g3_outputs: list[torch.Tensor] = []

        for i in range(self.total_layers):
            residual = x
            if return_intermediates:
                g2_inputs.append(residual.detach())

            # Gated dilated temporal convolution (G2)
            x = self.apply_g2_layer(i, residual)
            if return_intermediates:
                g2_outputs.append(x.detach())

            # Spatial diffusion graph convolution (G3) or fallback 1x1 residual conv (C)
            if self._use_gcn:
                assert self.gconv is not None and active_supports is not None
                if return_intermediates:
                    x, g3_in, g3_out = self.gconv[i](x, active_supports, return_mlp_io=True)
                    g3_inputs.append(g3_in)
                    g3_outputs.append(g3_out)
                else:
                    x = self.gconv[i](x, active_supports)
            else:
                assert self.residual_convs is not None
                x = self.residual_convs[i](x)

            # Residual connection and BatchNorm (C)
            x = x + residual[:, :, :, -x.size(3) :]
            x = self.bn[i](x)

            # Parametrized skip connection after full ST block (Wu et al., IJCAI 2019 Fig. 2)
            # Ensures gconv[7] and bn[7] contribute to the readout (0 dead parameters).
            s = self.skip_convs[i](x)
            if skip is None:
                skip = s
            else:
                skip = skip[:, :, :, -s.size(3) :] + s

        assert skip is not None
        out = F.relu(skip)
        out = F.relu(self.end_conv_1(out))
        out = self.end_conv_2(out)

        if return_intermediates:
            intermediates: dict[str, Any] = {
                "adp": adp.detach() if adp is not None else None,
                "g2_inputs": g2_inputs,
                "g2_outputs": g2_outputs,
                "g3_inputs": g3_inputs,
                "g3_outputs": g3_outputs,
            }
            return out, intermediates

        return out

    @staticmethod
    def classify_parameter_name(name: str) -> str:
        """Map an active trainable parameter name to its functional group (G1, G2, G3, C)."""
        if name in ("nodevec1", "nodevec2"):
            return "G1"
        if name.startswith("filter_convs.") or name.startswith("gate_convs."):
            return "G2"
        if name.startswith("gconv.") and ".mlp." in name:
            return "G3"
        if name.startswith(
            ("start_conv.", "skip_convs.", "bn.", "end_conv_1.", "end_conv_2.", "residual_convs.")
        ):
            return "C"
        raise ValueError(f"Unrecognized Graph WaveNet parameter name: '{name}'")

    def get_parameter_groups(
        self, named: bool = False
    ) -> dict[str, list[Any]]:
        """Return a strictly disjoint, exhaustive partition of active trainable parameters (Eqs. 5a-5b)."""
        groups: dict[str, list[Any]] = {g: [] for g in PARAMETER_GROUP_ORDER}
        seen_ids: set[int] = set()

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            param_id = id(param)
            if param_id in seen_ids:
                raise RuntimeError(f"Duplicate trainable parameter encountered: {name}")
            seen_ids.add(param_id)

            group = self.classify_parameter_name(name)
            groups[group].append((name, param) if named else param)

        return groups

    def parameter_group_counts(self) -> dict[str, int]:
        """Return trainable parameter counts per group and total active parameter count."""
        groups = self.get_parameter_groups(named=False)
        counts = {g: int(sum(p.numel() for p in params)) for g, params in groups.items()}
        counts["total"] = int(sum(counts.values()))
        return counts


# Clean PEP-8 alias alongside reference class name `gwnet`
GraphWaveNet = gwnet


def build_gwnet(
    model_cfg: dict[str, Any],
    num_nodes: int,
    supports: Optional[Sequence[torch.Tensor]] = None,
    device: Optional[Union[torch.device, str]] = None,
) -> gwnet:
    """Instantiate ``gwnet`` from an experiment_matrix.json ``model`` config block."""
    hidden_dim = int(model_cfg.get("hidden_dim", 32))
    return gwnet(
        num_nodes=num_nodes,
        dropout=float(model_cfg.get("dropout", 0.3)),
        supports=supports,
        gcn_bool=bool(model_cfg.get("gcn_bool", True)),
        addaptadj=bool(model_cfg.get("addaptadj", True)),
        in_dim=int(model_cfg.get("in_dim", 2)),
        out_dim=int(model_cfg.get("out_dim", 12)),
        residual_channels=int(model_cfg.get("residual_channels", hidden_dim)),
        dilation_channels=int(model_cfg.get("dilation_channels", hidden_dim)),
        skip_channels=int(model_cfg.get("skip_channels", 256)),
        end_channels=int(model_cfg.get("end_channels", 512)),
        kernel_size=int(model_cfg.get("kernel_size", 2)),
        blocks=int(model_cfg.get("blocks", 4)),
        layers=int(model_cfg.get("layers_per_block", model_cfg.get("layers", 2))),
        diffusion_order=int(model_cfg.get("diffusion_order", 2)),
        node_emb_dim=int(model_cfg.get("node_emb_dim", 10)),
        device=device,
    )
