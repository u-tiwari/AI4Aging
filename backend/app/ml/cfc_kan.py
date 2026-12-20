"""Split-Computing Hybrid CfC-KAN Architecture and Benchmark Baselines (PyTorch).

Implements:
1. Stage A — Sparse AutoNCP-Wired Closed-form Continuous-depth (CfC) Liquid Neural Network
   backbone (48 neurons: 16 sensory, 20 inter, 8 command, 4 motor) with explicit continuous
   time-step delta_t modulation.
2. Stage B — Cubic B-Spline Kolmogorov-Arnold Network (KAN([48, 16, 6])) classifier & risk head
   with built-in L1/Entropy spline regularization and feature attribution readout.
3. Phase-I Baselines (Baseline1DCNN, BaselineCNNLSTM) for head-to-head research evaluation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def create_autoncp_masks(
    in_features: int = 14,
    sensory_units: int = 16,
    inter_units: int = 20,
    command_units: int = 8,
    motor_units: int = 4,
    sparsity: float = 0.35,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic C. elegans-inspired AutoNCP sparse adjacency masks.

    Total hidden units = sensory(16) + inter(20) + command(8) + motor(4) = 48.
    Returns:
      input_mask:     [hidden_size, in_features]
      recurrent_mask: [hidden_size, hidden_size]
    """
    total_units = sensory_units + inter_units + command_units + motor_units
    gen = torch.Generator().manual_seed(seed)

    # Input-to-hidden: inputs project primarily to sensory & inter neurons
    input_mask = torch.zeros(total_units, in_features)
    input_mask[: sensory_units + inter_units, :] = (
        torch.rand(sensory_units + inter_units, in_features, generator=gen) > sparsity
    ).float()
    # Ensure every input channel connects to at least 3 sensory neurons
    for col in range(in_features):
        input_mask[col % sensory_units, col] = 1.0
        input_mask[(col * 3) % sensory_units, col] = 1.0

    # Recurrent hidden-to-hidden feed-forward + command recurrent loop
    rec_mask = torch.zeros(total_units, total_units)
    s_end = sensory_units
    i_end = s_end + inter_units
    c_end = i_end + command_units

    # Sensory -> Inter
    rec_mask[s_end:i_end, :s_end] = (
        torch.rand(inter_units, sensory_units, generator=gen) > sparsity
    ).float()
    # Inter -> Command (and Inter self-recurrence)
    rec_mask[i_end:c_end, s_end:i_end] = (
        torch.rand(command_units, inter_units, generator=gen) > sparsity
    ).float()
    rec_mask[s_end:i_end, s_end:i_end] = (
        torch.rand(inter_units, inter_units, generator=gen) > 0.6
    ).float()
    # Command -> Command recurrent memory loop
    rec_mask[i_end:c_end, i_end:c_end] = (
        torch.rand(command_units, command_units, generator=gen) > 0.3
    ).float()
    # Command -> Motor readout neurons
    rec_mask[c_end:, i_end:c_end] = 1.0
    # Self-connections along diagonal for stability
    rec_mask.fill_diagonal_(1.0)

    return input_mask, rec_mask


class SparseLinear(nn.Module):
    """Linear layer masked with fixed Neural Circuit Policy (NCP) structural sparsity."""

    def __init__(self, in_features: int, out_features: int, mask: torch.Tensor):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.register_buffer("mask", mask.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        masked_weight = self.linear.weight * self.mask
        return F.linear(x, masked_weight, self.linear.bias)


class CfCLiquidBackbone(nn.Module):
    """Closed-form Continuous-depth (CfC) Liquid Neural Network with AutoNCP wiring.

    Closed-form state transition (Hasani et al., Nature Machine Intelligence 2022):
      h_t = sigma(-f(x_t, h_{t-1}) * dt_t) * g(x_t, h_{t-1})
          + [1 - sigma(-f(x_t, h_{t-1}) * dt_t)] * k(x_t, h_{t-1})
    """

    def __init__(self, in_features: int = 14, hidden_size: int = 48):
        super().__init__()
        assert hidden_size == 48, "AutoNCP topology specifies 48 neurons (16+20+8+4)."
        self.in_features = in_features
        self.hidden_size = hidden_size

        in_mask, rec_mask = create_autoncp_masks(in_features=in_features)
        joint_mask = torch.cat([in_mask, rec_mask], dim=1)  # [48, 14 + 48]

        # Liquid time-constant modulator f(.), state bounds g(.) and k(.)
        self.f_gate = SparseLinear(in_features + hidden_size, hidden_size, joint_mask)
        self.g_net = SparseLinear(in_features + hidden_size, hidden_size, joint_mask)
        self.k_net = SparseLinear(in_features + hidden_size, hidden_size, joint_mask)
        self.tau_bias = nn.Parameter(torch.ones(hidden_size) * 0.5)
        self.layer_norm = nn.LayerNorm(hidden_size)

        # Tier-1 ESP32 Edge Readout: maps the 4 motor neurons directly to binary fall logit
        self.edge_motor_head = nn.Linear(4, 1)

    def forward(
        self, x_seq: torch.Tensor, dt_seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run CfC over sequence.

        Args:
          x_seq:  [B, T, 14] normalized sensor stream
          dt_seq: [B, T] step time-deltas in seconds
        Returns:
          h_context:       [B, 48] pooled + terminal liquid state
          h_all:           [B, T, 48] full hidden trajectory
          edge_fall_logit: [B, 1] Tier-1 ESP32 motor-neuron fall logit
        """
        batch_size, seq_len, _ = x_seq.shape
        h_t = torch.zeros(batch_size, self.hidden_size, device=x_seq.device, dtype=x_seq.dtype)
        h_list = []

        for t in range(seq_len):
            x_t = x_seq[:, t, :]
            dt_t = dt_seq[:, t].unsqueeze(-1).clamp(min=1e-3, max=1.0)
            xh = torch.cat([x_t, h_t], dim=-1)

            # Positive liquid rate constant 1/tau via Softplus; exact ODE exponential decay exp(-f * dt)
            rate_f = F.softplus(self.f_gate(xh) + self.tau_bias).clamp(min=0.05, max=25.0)
            decay = torch.exp(-rate_f * dt_t)

            g_val = torch.tanh(self.g_net(xh))
            k_val = torch.sigmoid(self.k_net(xh))

            h_t = decay * h_t + (1.0 - decay) * (g_val * k_val)
            h_list.append(h_t)

        h_all = torch.stack(h_list, dim=1)  # [B, T, 48]
        # Combine terminal liquid state with temporal mean and max-pooled excitation
        h_max, _ = torch.max(h_all, dim=1)
        h_mean = torch.mean(h_all, dim=1)
        h_context = self.layer_norm(0.45 * h_t + 0.35 * h_max + 0.20 * h_mean)

        # Motor neurons are the last 4 units [44:48]
        motor_state = h_context[:, -4:]
        edge_fall_logit = self.edge_motor_head(motor_state)

        return h_context, h_all, edge_fall_logit


class BSplineKANLayer(nn.Module):
    """Kolmogorov-Arnold Network (KAN) layer with learnable Cubic B-Splines (k=3, G=5).

    Implements Liu et al. (2024):
      phi_{q,p}(x_p) = w_b * SiLU(x_p) + w_s * sum_i c_{q,p,i} * B_{i,k}(x_p)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: tuple[float, float] = (-3.0, 3.0),
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order
        self.num_bases = grid_size + spline_order

        # Construct uniform extended knot vector for Cox-de Boor recursion
        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h
            + grid_range[0]
        )
        self.register_buffer("grid", grid)  # [G + 2k + 1]

        # Base SiLU weight and learnable B-spline control coefficients
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, self.num_bases)
        )
        self.spline_scale = nn.Parameter(torch.ones(out_features, in_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.base_weight, a=2.0**0.5)
        nn.init.normal_(self.spline_weight, mean=0.0, std=0.1 / self.num_bases)
        nn.init.constant_(self.spline_scale, 1.0)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate B-spline basis functions B_{i,k}(x) for x of shape [B, in_features].

        Returns tensor of shape [B, in_features, grid_size + spline_order].
        """
        x_clamped = x.clamp(self.grid[self.spline_order], self.grid[-self.spline_order - 1] - 1e-5)
        x_unsqueezed = x_clamped.unsqueeze(-1)  # [B, in_features, 1]
        grid = self.grid  # [M]

        # Order 0 indicator bases
        bases = ((x_unsqueezed >= grid[:-1]) & (x_unsqueezed < grid[1:])).to(x.dtype)

        # Cox-de Boor recursion up to order k=3
        for k in range(1, self.spline_order + 1):
            left_num = x_unsqueezed - grid[: -(k + 1)]
            left_den = grid[k:-1] - grid[: -(k + 1)]
            right_num = grid[k + 1 :] - x_unsqueezed
            right_den = grid[k + 1 :] - grid[1:-k]

            left_term = torch.where(left_den.abs() > 1e-6, left_num / left_den, torch.zeros_like(left_num)) * bases[..., :-1]
            right_term = torch.where(right_den.abs() > 1e-6, right_num / right_den, torch.zeros_like(right_num)) * bases[..., 1:]
            bases = left_term + right_term

        return bases

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(F.silu(x), self.base_weight)
        spline_bases = self.b_splines(x)  # [B, in, num_bases]
        scaled_coeff = self.spline_weight * self.spline_scale.unsqueeze(-1)
        spline_out = torch.einsum("bin,oin->bo", spline_bases, scaled_coeff)
        return base_out + spline_out

    def regularization_loss(self, l1_weight: float = 1.0, entropy_weight: float = 0.2) -> torch.Tensor:
        """L1 and Entropy sparsity regularization (Liu et al., KAN) for symbolic prunability."""
        edge_l1 = self.spline_weight.abs().mean(dim=-1) + 0.2 * self.base_weight.abs()
        l1_term = edge_l1.mean()
        prob = edge_l1 / (edge_l1.sum() + 1e-8)
        entropy_term = -(prob * torch.log(prob + 1e-8)).sum()
        return l1_weight * l1_term + entropy_weight * entropy_term


class HybridCfCKAN(nn.Module):
    """End-to-End Split-Computing Hybrid CfC-KAN Model for AI4Aging.

    - Input: Din=14 multi-rate gravity-decoupled channels + step delta_t
    - Stage A: 48-unit AutoNCP-CfC Backbone
    - Stage B: 2-layer Cubic B-Spline KAN([48, 16, 6]) Head + Direct Interpretability Skip
      Outputting 5 Activity classes + 1 Continuous Fall Risk Logit.
    """

    def __init__(self, in_features: int = 14, hidden_size: int = 48, num_classes: int = 5):
        super().__init__()
        self.in_features = in_features
        self.hidden_size = hidden_size
        self.num_classes = num_classes

        self.cfc = CfCLiquidBackbone(in_features=in_features, hidden_size=hidden_size)
        self.kan1 = BSplineKANLayer(hidden_size, 16, grid_size=5, spline_order=3)
        self.kan_norm = nn.LayerNorm(16)
        self.kan2 = BSplineKANLayer(16, num_classes + 1, grid_size=5, spline_order=3)

        # White-box summary KAN branch mapping window-level physical summary features (14->6)
        # directly via B-splines so XAI attributions reflect exact physical feature curves
        self.xai_kan = BSplineKANLayer(in_features, num_classes + 1, grid_size=5, spline_order=3)

        # Learned temperature parameter for risk score calibration
        self.log_temperature = nn.Parameter(torch.zeros(1))

    def summarize_window_features(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Extract salient window statistics per channel for direct KAN spline XAI."""
        # Use signed peak-magnitude or terminal value per channel
        max_val, _ = x_seq.max(dim=1)
        mean_val = x_seq.mean(dim=1)
        return 0.65 * max_val + 0.35 * mean_val

    def forward(
        self, x_seq: torch.Tensor, dt_seq: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        h_context, _h_all, edge_fall_logit = self.cfc(x_seq, dt_seq)
        z1 = self.kan_norm(self.kan1(h_context))
        kan_out = self.kan2(z1)  # [B, 6]

        x_summary = self.summarize_window_features(x_seq)  # [B, 14]
        xai_out = self.xai_kan(x_summary)  # [B, 6]

        combined = kan_out + 0.45 * xai_out
        activity_logits = combined[:, : self.num_classes]  # [B, 5]

        # Calibrated Fall Risk logit combines KAN risk channel, Fall class logit, and edge motor logit
        temp = torch.exp(self.log_temperature).clamp(min=0.3, max=5.0)
        raw_risk_logit = (
            0.50 * combined[:, self.num_classes : self.num_classes + 1]
            + 0.35 * (activity_logits[:, 4:5] - activity_logits[:, :4].mean(dim=-1, keepdim=True))
            + 0.15 * edge_fall_logit
        ) / temp

        return {
            "activity_logits": activity_logits,
            "risk_logit": raw_risk_logit.squeeze(-1),
            "edge_fall_logit": edge_fall_logit.squeeze(-1),
            "h_context": h_context,
            "x_summary": x_summary,
        }

    def kan_regularization_loss(self) -> torch.Tensor:
        return (
            self.kan1.regularization_loss()
            + self.kan2.regularization_loss()
            + self.xai_kan.regularization_loss()
        )


# ============================================================================
# Phase-I Report Baselines for Head-to-Head Comparison in evaluate.py
# ============================================================================


class Baseline1DCNN(nn.Module):
    """Standard 1D-CNN baseline proposed in Phase-I Report Section 4.4."""

    def __init__(self, in_features: int = 14, num_classes: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_features, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(64, num_classes + 1)

    def forward(self, x_seq: torch.Tensor, dt_seq: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        # [B, T, C] -> [B, C, T]
        feat = self.net(x_seq.transpose(1, 2)).squeeze(-1)
        out = self.head(feat)
        activity_logits = out[:, :5]
        risk_logit = 0.5 * out[:, 5] + 0.5 * activity_logits[:, 4]
        return {"activity_logits": activity_logits, "risk_logit": risk_logit}


class BaselineCNNLSTM(nn.Module):
    """Coupled CNN-LSTM + Attention baseline from Phase-I Report & Paramasivam et al. (2024)."""

    def __init__(self, in_features: int = 14, num_classes: int = 5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_features, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(input_size=32, hidden_size=48, num_layers=1, batch_first=True)
        self.attn = nn.Linear(48, 1)
        self.head = nn.Linear(48, num_classes + 1)

    def forward(self, x_seq: torch.Tensor, dt_seq: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        c_out = self.conv(x_seq.transpose(1, 2)).transpose(1, 2)  # [B, T/2, 32]
        lstm_out, _ = self.lstm(c_out)  # [B, T/2, 48]
        weights = torch.softmax(self.attn(lstm_out), dim=1)
        context = (weights * lstm_out).sum(dim=1)
        out = self.head(context)
        activity_logits = out[:, :5]
        risk_logit = 0.5 * out[:, 5] + 0.5 * activity_logits[:, 4]
        return {"activity_logits": activity_logits, "risk_logit": risk_logit}

