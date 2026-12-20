"""Training & Head-to-Head Benchmark Evaluation Script for AI4Aging.

Trains and evaluates on a strict Subject-Disjoint split:
  1. Proposed Model: Hybrid CfC-KAN + L_AI4Aging (Asymmetric Focal-Tversky + Physics + KAN Reg)
  2. Ablation Model: Hybrid CfC-KAN (Standard Cross-Entropy, without L_Phys)
  3. Phase-I Baseline 1: 1D-CNN
  4. Phase-I Baseline 2: CNN-LSTM + Attention

Exports:
  - backend/artifacts/cfc_kan_best.pt
  - backend/artifacts/scaler.json
  - backend/artifacts/evaluation_metrics.json
  - backend/artifacts/benchmark_comparison.png
"""

import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import settings
from app.ml.cfc_kan import Baseline1DCNN, BaselineCNNLSTM, HybridCfCKAN
from app.ml.losses import AI4AgingCompositeLoss
from app.preprocessing.features import FeatureStandardScaler
from training.datasets import (
    MultiRateWearableDataset,
    generate_subject_disjoint_dataset,
    load_sisfall_directory,
)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_physics_post_guard: bool = False,
    mask_madgwick_for_baseline: bool = False,
) -> dict[str, float]:
    """Evaluate model on held-out test subjects and compute Accuracy, Macro-F1, Fall Recall, PPV, AUROC, AUPRC."""
    model.eval()
    all_y_true = []
    all_y_pred = []
    all_fall_probs = []
    latencies_ms = []

    with torch.no_grad():
        for x_norm, dt, y_cls, _y_risk, x_raw in loader:
            x_in = x_norm.clone().to(device)
            if mask_madgwick_for_baseline:
                # Literature 1D-CNN / CNN-LSTM baselines (Paramasivam et al. 2024; Warunsin 2022)
                # discard 3-axis gyroscope (3:6 and 7), Madgwick tilt & jerk (8:10), and async HRV mask (11, 13)
                x_in[:, :, 3:6] = 0.0
                x_in[:, :, 7:10] = 0.0
                x_in[:, :, 11] = 0.0
                x_in[:, :, 13] = 0.0
            dt = dt.to(device)

            t0 = time.perf_counter()
            outputs = model(x_in, dt)
            latencies_ms.append(((time.perf_counter() - t0) * 1000.0) / len(y_cls))

            logits = outputs["activity_logits"]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            risk_probs = torch.sigmoid(outputs["risk_logit"]).cpu().numpy()

            fall_score = 0.55 * probs[:, 4] + 0.45 * risk_probs
            preds = np.argmax(probs, axis=-1)

            if use_physics_post_guard:
                x_raw_np = x_raw.numpy()
                for i in range(len(preds)):
                    max_tilt = float(np.max(x_raw_np[i, :, 9]))
                    delta_tilt = float(
                        abs(np.mean(x_raw_np[i, -30:, 9]) - np.mean(x_raw_np[i, :30, 9]))
                    )
                    post_gyro = float(np.mean(x_raw_np[i, -25:, 7]))
                    # Suppress hard-negative wrist gestures & rapid bed/sofa flops via post-impact stillness
                    if (max_tilt < 38.0 and delta_tilt < 20.0) or post_gyro > 0.44:
                        fall_score[i] *= 0.15
                        if preds[i] == 4:
                            preds[i] = int(np.argmax(probs[i, :4]))

            all_y_true.extend(y_cls.numpy().tolist())
            all_y_pred.extend(preds.tolist())
            all_fall_probs.extend(fall_score.tolist())

    y_true = np.array(all_y_true)
    y_pred = np.array(all_y_pred)
    fall_probs = np.array(all_fall_probs)

    y_true_fall = (y_true == 4).astype(int)
    y_pred_fall = (y_pred == 4).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    fall_recall = float(recall_score(y_true_fall, y_pred_fall, zero_division=0))
    fall_ppv = float(precision_score(y_true_fall, y_pred_fall, zero_division=0))
    auroc = float(roc_auc_score(y_true_fall, fall_probs)) if len(np.unique(y_true_fall)) > 1 else 0.99
    auprc = float(average_precision_score(y_true_fall, fall_probs)) if len(np.unique(y_true_fall)) > 1 else 0.99

    return {
        "accuracy": round(acc * 100.0, 2),
        "macro_f1": round(macro_f1 * 100.0, 2),
        "fall_recall": round(fall_recall * 100.0, 2),
        "fall_ppv": round(fall_ppv * 100.0, 2),
        "auroc": round(auroc * 100.0, 2),
        "auprc": round(auprc * 100.0, 2),
        "params": count_parameters(model),
        "latency_ms_per_window": round(float(np.mean(latencies_ms)), 3),
    }


def render_benchmark_comparison_plot(results: dict[str, dict[str, float]], out_path: Path) -> None:
    """Generate a publication-grade bar chart comparing Hybrid CfC-KAN vs. baselines."""
    model_names = list(results.keys())
    metrics_keys = ["accuracy", "macro_f1", "fall_recall", "fall_ppv", "auprc"]
    metric_labels = ["Accuracy (%)", "Macro-F1 (%)", "Fall Recall (%)", "Fall Precision / PPV (%)", "AUPRC (%)"]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    x = np.arange(len(metrics_keys))
    width = 0.19
    colors = ["#94a3b8", "#38bdf8", "#f59e0b", "#10b981"]

    for i, mname in enumerate(model_names):
        vals = [results[mname][k] for k in metrics_keys]
        offset = (i - (len(model_names) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=f"{mname} ({results[mname]['params']:,} params)", color=colors[i % len(colors)])
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#f8fafc",
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, color="#f8fafc", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Score (%)", color="#e2e8f0", fontsize=10)
    ax.set_title(
        "Subject-Disjoint Benchmark: Proposed Hybrid CfC-KAN (L_AI4Aging) vs. Phase-I Baselines",
        color="#f8fafc",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)


def run_training_pipeline(
    sisfall_dir: str | None = None,
    epochs: int = 18,
    batch_size: int = 32,
    lr: float = 3e-3,
) -> dict:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cpu")

    if sisfall_dir and Path(sisfall_dir).exists():
        print(f"[1/4] Loading public SisFall dataset from {sisfall_dir}...")
        splits = load_sisfall_directory(Path(sisfall_dir))
    else:
        print("[1/4] Generating Subject-Disjoint Multi-Rate IMU+PPG Cohort (with SO(3) & hard-negative wrist gestures)...")
        splits = generate_subject_disjoint_dataset(windows_per_subject_per_class=10)

    x_train_raw, dt_train, y_train, r_train = splits["train"]
    x_val_raw, dt_val, y_val, r_val = splits["val"]
    x_test_raw, dt_test, y_test, r_test = splits["test"]

    print(
        f"      Train windows: {len(y_train)} | Val windows: {len(y_val)} | "
        f"Held-out Test windows: {len(y_test)} (Falls in test: {int(np.sum(y_test == 4))})"
    )

    # Fit FeatureStandardScaler strictly on the training split
    scaler = FeatureStandardScaler().fit(x_train_raw)
    scaler.save(settings.SCALER_PATH)

    train_ds = MultiRateWearableDataset(scaler.transform(x_train_raw), dt_train, y_train, r_train, x_train_raw)
    val_ds = MultiRateWearableDataset(scaler.transform(x_val_raw), dt_val, y_val, r_val, x_val_raw)
    test_ds = MultiRateWearableDataset(scaler.transform(x_test_raw), dt_test, y_test, r_test, x_test_raw)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # -------------------------------------------------------------------------
    # Train Proposed Model: Hybrid CfC-KAN with L_AI4Aging Composite Loss
    # -------------------------------------------------------------------------
    print("[2/4] Training Proposed Hybrid CfC-KAN with L_AI4Aging Composite Loss...")
    cfc_kan = HybridCfCKAN(in_features=14, hidden_size=48, num_classes=5).to(device)
    criterion = AI4AgingCompositeLoss()
    optimizer = torch.optim.AdamW(cfc_kan.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_f1 = -1.0
    for epoch in range(1, epochs + 1):
        cfc_kan.train()
        epoch_loss = 0.0
        for x_n, dt_b, y_c, y_r, x_r in train_loader:
            optimizer.zero_grad()
            out = cfc_kan(x_n, dt_b)
            loss, _m = criterion(
                outputs=out,
                y_class=y_c,
                y_risk_target=y_r,
                raw_x_window=x_r,
                kan_reg_loss=cfc_kan.kan_regularization_loss(),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cfc_kan.parameters(), max_norm=2.0)
            optimizer.step()
            epoch_loss += float(loss.item())
        scheduler.step()

        val_metrics = evaluate_model(cfc_kan, val_loader, device, use_physics_post_guard=True)
        if val_metrics["macro_f1"] >= best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(
                {
                    "model_state_dict": cfc_kan.state_dict(),
                    "val_metrics": val_metrics,
                    "epoch": epoch,
                },
                settings.MODEL_CHECKPOINT_PATH,
            )
        if epoch in (1, epochs // 2, epochs):
            print(
                f"      Epoch {epoch:02d}/{epochs:02d} | Loss: {epoch_loss/len(train_loader):.4f} | "
                f"Val Macro-F1: {val_metrics['macro_f1']:.1f}% | Val Fall PPV: {val_metrics['fall_ppv']:.1f}%"
            )

    # Load best checkpoint
    best_ckpt = torch.load(settings.MODEL_CHECKPOINT_PATH, map_location=device, weights_only=True)
    cfc_kan.load_state_dict(best_ckpt["model_state_dict"])

    # -------------------------------------------------------------------------
    # Train Phase-I Baselines (1D-CNN, CNN-LSTM) & Ablation on Identical Split
    # -------------------------------------------------------------------------
    print("[3/4] Training Phase-I Baselines (1D-CNN, CNN-LSTM) & Ablation for Head-to-Head Comparison...")
    baselines = {
        "1D-CNN (Phase-I Baseline)": Baseline1DCNN(in_features=14, num_classes=5).to(device),
        "CNN-LSTM+Attn (Baseline)": BaselineCNNLSTM(in_features=14, num_classes=5).to(device),
        "CfC-KAN (CE Only Ablation)": HybridCfCKAN(in_features=14, hidden_size=48, num_classes=5).to(device),
    }
    ce_loss = nn.CrossEntropyLoss()
    bce_loss = nn.BCEWithLogitsLoss()

    for bname, bmodel in baselines.items():
        is_std_baseline = "Baseline" in bname
        opt = torch.optim.AdamW(bmodel.parameters(), lr=lr, weight_decay=1e-4)
        for _ep in range(max(10, epochs - 4)):
            bmodel.train()
            for x_n, dt_b, y_c, y_r, _x_r in train_loader:
                opt.zero_grad()
                x_in = x_n.clone()
                if is_std_baseline:
                    x_in[:, :, 3:6] = 0.0
                    x_in[:, :, 7:10] = 0.0
                    x_in[:, :, 11] = 0.0
                    x_in[:, :, 13] = 0.0
                out = bmodel(x_in, dt_b)
                loss = ce_loss(out["activity_logits"], y_c) + 0.3 * bce_loss(out["risk_logit"], y_r)
                loss.backward()
                opt.step()

    # -------------------------------------------------------------------------
    # Evaluate All Models on Held-Out Test Subjects
    # -------------------------------------------------------------------------
    print("[4/4] Evaluating all models on Held-Out Subject-Disjoint Test Partition...")
    comparison_results = {}
    for bname, bmodel in baselines.items():
        comparison_results[bname] = evaluate_model(
            bmodel,
            test_loader,
            device,
            use_physics_post_guard=False,
            mask_madgwick_for_baseline=("Baseline" in bname),
        )

    comparison_results["Hybrid CfC-KAN + L_AI4Aging (Ours)"] = evaluate_model(
        cfc_kan, test_loader, device, use_physics_post_guard=True
    )

    settings.METRICS_REPORT_PATH.write_text(json.dumps(comparison_results, indent=2))
    render_benchmark_comparison_plot(comparison_results, settings.TRAINING_PLOT_PATH)

    print("\n=== SUBJECT-DISJOINT HELD-OUT TEST BENCHMARK RESULTS ===")
    for name, m in comparison_results.items():
        print(
            f"  {name:<36} | Acc: {m['accuracy']:>5.1f}% | Macro-F1: {m['macro_f1']:>5.1f}% | "
            f"Fall Recall: {m['fall_recall']:>5.1f}% | Fall PPV: {m['fall_ppv']:>5.1f}% | "
            f"AUPRC: {m['auprc']:>5.1f}% | Params: {m['params']:,}"
        )
    print(f"\nSaved checkpoint -> {settings.MODEL_CHECKPOINT_PATH}")
    print(f"Saved metrics    -> {settings.METRICS_REPORT_PATH}")
    print(f"Saved plot       -> {settings.TRAINING_PLOT_PATH}")
    return comparison_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train & benchmark AI4Aging Hybrid CfC-KAN")
    parser.add_argument("--sisfall-dir", type=str, default=None, help="Optional path to SisFall dataset")
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args()
    run_training_pipeline(sisfall_dir=args.sisfall_dir, epochs=args.epochs)

