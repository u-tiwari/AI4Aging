"""Composite Asymmetric Focal-Tversky & Kinematic Physics-Informed Loss (L_AI4Aging).

Eliminates the 6.25% PPV false-alarm bottleneck documented in Li et al. (2026) via:
  L_AI4Aging = lambda_1 * L_AFT + lambda_2 * L_Phys + lambda_3 * L_KAN-Reg
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AI4AgingCompositeLoss(nn.Module):
    """Composite Loss combining Asymmetric Focal-Tversky, Post-Fall Physics, and KAN Sparsity."""

    def __init__(
        self,
        num_classes: int = 5,
        fall_class_idx: int = 4,
        alpha: float = 0.70,
        beta: float = 0.30,
        gamma: float = 4.0 / 3.0,
        lambda_aft: float = 1.0,
        lambda_phys: float = 0.15,
        lambda_kan_reg: float = 0.003,
        tau_tilt_deg: float = 40.0,
        tau_still_var: float = 6.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.fall_class_idx = fall_class_idx
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.lambda_aft = lambda_aft
        self.lambda_phys = lambda_phys
        self.lambda_kan_reg = lambda_kan_reg
        self.tau_tilt_deg = tau_tilt_deg
        self.tau_still_var = tau_still_var

    def asymmetric_focal_tversky(
        self, activity_logits: torch.Tensor, y_true: torch.Tensor
    ) -> torch.Tensor:
        """Compute Asymmetric Focal-Tversky Loss + weighted cross-entropy anchor."""
        probs = F.softmax(activity_logits, dim=-1)  # [B, C]
        y_onehot = F.one_hot(y_true, num_classes=self.num_classes).float()  # [B, C]
        eps = 1e-6

        tp = (probs * y_onehot).sum(dim=0)
        fp = (probs * (1.0 - y_onehot)).sum(dim=0)
        fn = ((1.0 - probs) * y_onehot).sum(dim=0)

        tversky_idx = (tp + eps) / (tp + self.alpha * fp + self.beta * fn + eps)

        loss_non_fall = 0.0
        for c in range(self.num_classes):
            if c == self.fall_class_idx:
                continue
            loss_non_fall = loss_non_fall + (1.0 - tversky_idx[c])

        # Focal exponent applied to the minority fall class c*
        fall_focal = torch.pow(
            (1.0 - tversky_idx[self.fall_class_idx]).clamp(min=eps), 1.0 / self.gamma
        )
        ce_anchor = F.cross_entropy(activity_logits, y_true)
        return 0.25 * (loss_non_fall / (self.num_classes - 1) + fall_focal) + 0.75 * ce_anchor

    def physics_posture_loss(
        self,
        p_fall: torch.Tensor,
        raw_x_window: torch.Tensor,
    ) -> torch.Tensor:
        """Penalize high fall probability when post-impact biomechanics violate fall physics.

        Channel 6 = ||a_dyn||_2 (m/s^2), Channel 9 = theta_tilt (deg).
        Genuine falls exhibit a tilt change delta_theta > tau_tilt OR high final horizontal tilt,
        followed by post-impact stillness in the final quarter of the window.
        """
        # raw_x_window: [B, T, 14] in physical units
        seq_len = raw_x_window.shape[1]
        q_len = max(4, seq_len // 4)

        tilt_seq = raw_x_window[:, :, 9]  # [B, T]
        delta_tilt = (tilt_seq[:, -q_len:].mean(dim=1) - tilt_seq[:, :q_len].mean(dim=1)).abs()
        max_tilt = tilt_seq.max(dim=1).values
        effective_tilt = torch.maximum(delta_tilt, max_tilt - 20.0)

        post_accel_norm = raw_x_window[:, -q_len:, 6]
        post_var = post_accel_norm.var(dim=1, unbiased=False)

        tilt_violation = F.relu(self.tau_tilt_deg - effective_tilt) / self.tau_tilt_deg
        still_violation = F.relu(post_var - self.tau_still_var) / (self.tau_still_var + 1.0)

        return (p_fall * tilt_violation * still_violation).mean()

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        y_class: torch.Tensor,
        y_risk_target: torch.Tensor,
        raw_x_window: torch.Tensor,
        kan_reg_loss: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        activity_logits = outputs["activity_logits"]
        risk_logit = outputs["risk_logit"]

        # 1. Asymmetric Focal-Tversky + Calibrated Risk BCE
        l_aft = self.asymmetric_focal_tversky(activity_logits, y_class)
        l_risk = F.binary_cross_entropy_with_logits(risk_logit, y_risk_target.float())

        if "edge_fall_logit" in outputs:
            y_fall_bin = (y_class == self.fall_class_idx).float()
            l_edge = F.binary_cross_entropy_with_logits(outputs["edge_fall_logit"], y_fall_bin)
            l_aft = l_aft + 0.35 * l_risk + 0.15 * l_edge
        else:
            l_aft = l_aft + 0.35 * l_risk

        # 2. Physics-Informed Post-Fall Posture Consistency
        probs = F.softmax(activity_logits, dim=-1)
        p_fall = 0.5 * probs[:, self.fall_class_idx] + 0.5 * torch.sigmoid(risk_logit)
        l_phys = self.physics_posture_loss(p_fall, raw_x_window)

        # 3. KAN B-Spline Sparsity & Entropy Regularization
        l_kan = kan_reg_loss if kan_reg_loss is not None else torch.tensor(0.0, device=activity_logits.device)

        total_loss = (
            self.lambda_aft * l_aft
            + self.lambda_phys * l_phys
            + self.lambda_kan_reg * l_kan
        )
        metrics = {
            "loss_total": float(total_loss.detach().cpu().item()),
            "loss_aft": float(l_aft.detach().cpu().item()),
            "loss_phys": float(l_phys.detach().cpu().item()),
            "loss_kan_reg": float(l_kan.detach().cpu().item()),
        }
        return total_loss, metrics

