"""White-box Kolmogorov-Arnold Network (KAN) Spline Attribution Extractor (XAI).

Addresses the black-box opacity gap identified in Paramasivam et al. (2024) and Li et al. (2026)
by evaluating exact univariate B-spline edge activations on the 14 physical sensor channels.
"""

import numpy as np
import torch

from app.config import settings
from app.ml.cfc_kan import HybridCfCKAN
from app.schemas import XaiAttributionItem


def extract_kan_xai_attributions(
    model: HybridCfCKAN,
    x_norm_window: torch.Tensor,
    raw_x_window: np.ndarray,
    predicted_class_idx: int,
    risk_tier: str,
    fall_risk_score: float,
) -> tuple[str, list[XaiAttributionItem]]:
    """Compute top-3 KAN B-Spline feature attributions and human-readable clinical rationale.

    Args:
      model:              Trained HybridCfCKAN instance
      x_norm_window:      [1, T, 14] normalized input tensor
      raw_x_window:       [T, 14] physical-unit window array
      predicted_class_idx: Predicted activity index (0..4)
      risk_tier:          "LOW" | "MEDIUM" | "HIGH"
      fall_risk_score:    Calibrated risk score in [0, 1]
    """
    with torch.no_grad():
        x_summary = model.summarize_window_features(x_norm_window)  # [1, 14]
        kan_layer = model.xai_kan

        # Evaluate univariate B-spline + SiLU edge functions phi_{q,p}(x_p) for each of the 14 channels
        bases = kan_layer.b_splines(x_summary)  # [1, 14, num_bases]
        scaled_coeff = kan_layer.spline_weight * kan_layer.spline_scale.unsqueeze(-1)  # [6, 14, num_bases]

        # Per-edge spline evaluation: [6, 14]
        spline_edge_vals = torch.einsum("bin,oin->boi", bases, scaled_coeff).squeeze(0)
        base_edge_vals = kan_layer.base_weight * torch.nn.functional.silu(x_summary)  # [6, 14]
        edge_activations = (spline_edge_vals + base_edge_vals).abs()  # [6, 14]

        # Combine attribution for the predicted activity logit and the continuous risk logit (index 5)
        target_attrib = (
            0.55 * edge_activations[5, :]
            + 0.45 * edge_activations[predicted_class_idx, :]
        ) * x_summary.squeeze(0).abs().clamp(min=0.25)

        scores = target_attrib.cpu().numpy()
        # Exclude the binary mask channel (13) from clinical attribution ranking
        scores[13] = 0.0
        total_score = float(np.sum(scores)) + 1e-8
        norm_scores = scores / total_score

    top_indices = np.argsort(norm_scores)[::-1][:3]
    attributions: list[XaiAttributionItem] = []
    rationale_parts: list[str] = []

    for idx in top_indices:
        fkey = settings.FEATURE_NAMES[int(idx)]
        flabel = settings.FEATURE_LABELS.get(fkey, fkey)
        weight = float(norm_scores[int(idx)])

        # Physical representative value from raw_x_window[:, idx]
        col = raw_x_window[:, int(idx)]
        if idx in (6, 7, 8, 9):  # norms, jerk, tilt -> peak in window
            phys_val = float(np.max(col))
        elif idx in (10, 11, 12):  # HR, RMSSD, SpO2 -> terminal/latest value
            phys_val = float(col[-1])
        else:
            phys_val = float(col[np.argmax(np.abs(col))])

        attributions.append(
            XaiAttributionItem(
                feature_key=fkey,
                feature_label=flabel,
                spline_importance=round(weight, 3),
                window_peak_or_mean=round(phys_val, 2),
            )
        )
        short_name = flabel.split("(")[0].strip()
        rationale_parts.append(f"{short_name} ({phys_val:.1f}) [w={weight:.2f}]")

    pct = int(round(fall_risk_score * 100))
    act_name = settings.ACTIVITY_CLASSES[predicted_class_idx]
    xai_summary = (
        f"{risk_tier} Risk ({pct}%) | Activity: {act_name} — "
        f"KAN Spline Drivers: {' + '.join(rationale_parts)}"
    )
    return xai_summary, attributions

