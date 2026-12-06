"""Phase 5a: Gated Attention-Based MIL (ABMIL) training and evaluation for Baseline vs. SLIC.

Implements Ilse et al. (2018) Gated ABMIL on 1024-d slide bags, trains with AdamW and
class-balanced CrossEntropyLoss, selects the best checkpoint by validation macro AUC-ROC,
and evaluates on the held-out test split.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

import config


class GatedABMIL(nn.Module):
    """Gated Attention-Based Multiple Instance Learning (Ilse et al., 2018)."""

    def __init__(
        self,
        in_dim: int = config.FEATURE_DIM,
        hidden_dim: int = config.MIL_HIDDEN_DIM,
        attn_dim: int = config.MIL_ATTN_DIM,
        num_classes: int = len(config.CLASSES),
        dropout: float = config.MIL_DROPOUT,
    ) -> None:
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.attention_v = nn.Linear(hidden_dim, attn_dim)
        self.attention_u = nn.Linear(hidden_dim, attn_dim)
        self.attention_w = nn.Linear(attn_dim, 1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, bag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass on a single bag tensor [N, in_dim].

        Returns:
            logits: Tensor of shape [1, num_classes]
            attn_weights: Normalized attention scores of shape [N]
        """
        if bag.ndim == 3:
            bag = bag.squeeze(0)
        h = self.projector(bag)  # [N, 512]
        v = torch.tanh(self.attention_v(h))  # [N, 256]
        u = torch.sigmoid(self.attention_u(h))  # [N, 256]
        scores = self.attention_w(v * u).squeeze(-1)  # [N]
        attn_weights = F.softmax(scores, dim=0)  # [N]
        bag_repr = torch.sum(attn_weights.unsqueeze(-1) * h, dim=0, keepdim=True)  # [1, 512]
        logits = self.classifier(bag_repr)  # [1, num_classes]
        return logits, attn_weights


def load_bags_for_split(
    splits_df: pd.DataFrame,
    features_dir: Path,
    split_name: str,
) -> list[dict[str, Any]]:
    """Load all feature bags for a given split ('train', 'val', or 'test')."""
    subset = splits_df[splits_df["split"] == split_name].reset_index(drop=True)
    bags: list[dict[str, Any]] = []

    for row in subset.itertuples(index=False):
        slide_id = str(row.slide_id)
        feat_path = features_dir / f"{slide_id}.pt"
        if not feat_path.exists():
            raise FileNotFoundError(f"Feature file missing for {slide_id}: {feat_path}")

        data = torch.load(feat_path, map_location="cpu", weights_only=False)
        features: torch.Tensor = data["features"].float()
        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] != config.FEATURE_DIM:
            raise ValueError(
                f"Invalid feature tensor shape {tuple(features.shape)} in {feat_path}"
            )
        if not torch.isfinite(features).all():
            raise ValueError(f"Non-finite values in feature tensor {feat_path}")

        bags.append(
            {
                "slide_id": slide_id,
                "patient_id": str(row.patient_id),
                "label": str(row.label),
                "label_idx": int(row.label_idx),
                "features": features,
                "n_instances": int(features.shape[0]),
                "extraction_time_sec": float(data.get("extraction_time_sec", 0.0)),
                "mode": data.get("mode", "uniform_grid"),
            }
        )
    return bags


@torch.no_grad()
def evaluate_bags(
    model: GatedABMIL,
    bags: list[dict[str, Any]],
    criterion: nn.Module,
    device: torch.device,
    measure_timing: bool = False,
) -> dict[str, Any]:
    """Evaluate GatedABMIL on a list of slide bags and compute multiclass metrics."""
    model.eval()
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    y_probs: list[np.ndarray] = []
    per_slide_preds: list[dict[str, Any]] = []
    inference_times_ms: list[float] = []

    if measure_timing and bags:
        # Warmup pass for stable GPU/CPU timing
        warm_feat = bags[0]["features"].to(device)
        _ = model(warm_feat)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    for bag in bags:
        feats = bag["features"].to(device)
        target = torch.tensor([bag["label_idx"]], dtype=torch.long, device=device)

        if measure_timing:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            logits, _ = model(feats)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elif device.type == "mps":
                torch.mps.synchronize()
            inference_times_ms.append((time.perf_counter() - t0) * 1000.0)
        else:
            logits, _ = model(feats)

        loss = criterion(logits, target)
        total_loss += float(loss.item())

        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        pred_idx = int(np.argmax(probs))

        y_true.append(bag["label_idx"])
        y_pred.append(pred_idx)
        y_probs.append(probs)

        per_slide_preds.append(
            {
                "slide_id": bag["slide_id"],
                "patient_id": bag["patient_id"],
                "true_label": bag["label"],
                "true_idx": bag["label_idx"],
                "pred_label": config.IDX_TO_CLASS[pred_idx],
                "pred_idx": pred_idx,
                "probs": [float(p) for p in probs],
                "n_instances": bag["n_instances"],
            }
        )

    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    y_prob_arr = np.asarray(y_probs, dtype=np.float64)

    # Compute macro OvR AUC-ROC safely
    present_classes = np.unique(y_true_arr)
    if len(present_classes) == len(config.CLASSES):
        auc_macro = float(
            roc_auc_score(
                y_true_arr,
                y_prob_arr,
                multi_class="ovr",
                average="macro",
                labels=list(range(len(config.CLASSES))),
            )
        )
    else:
        auc_macro = float("nan")

    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0))

    return {
        "loss": total_loss / max(1, len(bags)),
        "auc_roc_macro": auc_macro,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "mean_inference_ms": float(np.mean(inference_times_ms)) if inference_times_ms else 0.0,
        "std_inference_ms": float(np.std(inference_times_ms)) if inference_times_ms else 0.0,
        "per_slide_predictions": per_slide_preds,
    }


def train_and_evaluate(
    experiment: Literal["baseline", "slic"],
    splits_csv: Path = config.SPLITS_CSV,
    features_dir: Path | None = None,
    checkpoints_dir: Path = config.CHECKPOINTS_DIR,
    epochs: int = config.MIL_EPOCHS,
    lr: float = config.MIL_LR,
    weight_decay: float = config.MIL_WEIGHT_DECAY,
    seed: int = config.SEED,
) -> dict[str, Any]:
    """Train GatedABMIL for the specified experiment and evaluate best checkpoint on test."""
    config.set_seed(seed)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    if features_dir is None:
        features_dir = (
            config.FEATURES_BASELINE_DIR
            if experiment == "baseline"
            else config.FEATURES_SLIC_DIR
        )

    if not splits_csv.exists():
        raise FileNotFoundError(f"splits.csv not found at {splits_csv}")

    splits_df = pd.read_csv(splits_csv)

    # Enforce strict zero patient leakage before training
    p_train = set(splits_df.loc[splits_df["split"] == "train", "patient_id"])
    p_val = set(splits_df.loc[splits_df["split"] == "val", "patient_id"])
    p_test = set(splits_df.loc[splits_df["split"] == "test", "patient_id"])
    if not (p_train.isdisjoint(p_val) and p_train.isdisjoint(p_test) and p_val.isdisjoint(p_test)):
        raise RuntimeError("Patient leakage detected across splits.csv! Aborting training.")

    train_bags = load_bags_for_split(splits_df, features_dir, "train")
    val_bags = load_bags_for_split(splits_df, features_dir, "val")
    test_bags = load_bags_for_split(splits_df, features_dir, "test")
    all_bags = train_bags + val_bags + test_bags

    device = torch.device(config.DEVICE)
    print(
        f"\n=== Training Gated ABMIL [{experiment.upper()}] ===\n"
        f"Device: {config.get_device_description()} | Seed: {seed} | Epochs: {epochs}\n"
        f"Bags -> train: {len(train_bags)}, val: {len(val_bags)}, test: {len(test_bags)}"
    )

    # Balanced class weights from training split
    train_labels = np.array([b["label_idx"] for b in train_bags], dtype=np.int64)
    class_indices = np.arange(len(config.CLASSES))
    weights_np = compute_class_weight(
        class_weight="balanced",
        classes=class_indices,
        y=train_labels,
    )
    class_weights = torch.tensor(weights_np, dtype=torch.float32, device=device)

    model = GatedABMIL(
        in_dim=config.FEATURE_DIM,
        hidden_dim=config.MIL_HIDDEN_DIM,
        attn_dim=config.MIL_ATTN_DIM,
        num_classes=len(config.CLASSES),
        dropout=config.MIL_DROPOUT,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_auc = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    best_ckpt_path = checkpoints_dir / f"abmil_{experiment}_best.pt"

    rng = np.random.default_rng(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_bags))
        train_loss_sum = 0.0

        for idx in order:
            bag = train_bags[int(idx)]
            feats = bag["features"].to(device)
            target = torch.tensor([bag["label_idx"]], dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(feats)
            loss = criterion(logits, target)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch} ({bag['slide_id']})")
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item())

        train_loss = train_loss_sum / max(1, len(train_bags))
        val_metrics = evaluate_bags(model, val_bags, criterion, device, measure_timing=False)
        val_auc = val_metrics["auc_roc_macro"]
        val_loss = val_metrics["loss"]

        improved = (val_auc > best_val_auc + 1e-6) or (
            abs(val_auc - best_val_auc) <= 1e-6 and val_loss < best_val_loss
        )
        if improved or best_epoch == -1:
            best_val_auc = val_auc
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "experiment": experiment,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_auc_roc_macro": val_auc,
                    "val_loss": val_loss,
                    "config": {
                        "in_dim": config.FEATURE_DIM,
                        "hidden_dim": config.MIL_HIDDEN_DIM,
                        "attn_dim": config.MIL_ATTN_DIM,
                        "num_classes": len(config.CLASSES),
                        "dropout": config.MIL_DROPOUT,
                        "seed": seed,
                    },
                },
                best_ckpt_path,
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"  Epoch {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_auc={val_auc:.4f} | val_bal_acc={val_metrics['balanced_accuracy']:.4f}"
            )

    # Load best checkpoint and evaluate on test set
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = evaluate_bags(model, test_bags, criterion, device, measure_timing=True)

    all_instance_counts = np.array([b["n_instances"] for b in all_bags], dtype=np.float64)
    test_instance_counts = np.array([b["n_instances"] for b in test_bags], dtype=np.float64)
    extraction_times = np.array([b["extraction_time_sec"] for b in all_bags], dtype=np.float64)
    extraction_mode = str(all_bags[0].get("mode", "uniform_grid")) if all_bags else "unknown"

    summary: dict[str, Any] = {
        "experiment": experiment,
        "extraction_mode": extraction_mode,
        "device": config.get_device_description(),
        "seed": seed,
        "epochs": epochs,
        "best_epoch": int(best_epoch),
        "best_val_auc_roc_macro": float(best_val_auc),
        "best_val_loss": float(best_val_loss),
        "test_auc_roc_macro": float(test_metrics["auc_roc_macro"]),
        "test_balanced_accuracy": float(test_metrics["balanced_accuracy"]),
        "test_macro_f1": float(test_metrics["macro_f1"]),
        "test_loss": float(test_metrics["loss"]),
        "mean_instances_per_wsi": float(all_instance_counts.mean()),
        "std_instances_per_wsi": float(all_instance_counts.std()),
        "test_mean_instances_per_wsi": float(test_instance_counts.mean()),
        "mean_extraction_time_sec": float(extraction_times.mean()),
        "mean_inference_time_ms": float(test_metrics["mean_inference_ms"]),
        "std_inference_time_ms": float(test_metrics["std_inference_ms"]),
        "checkpoint_path": str(best_ckpt_path),
        "test_predictions": test_metrics["per_slide_predictions"],
    }

    metrics_path = checkpoints_dir / f"metrics_{experiment}.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\n--- Test Results [{experiment.upper()}] (best epoch={best_epoch}) ---\n"
        f"  AUC-ROC (Macro OvR):     {summary['test_auc_roc_macro']:.4f}\n"
        f"  Balanced Accuracy:       {summary['test_balanced_accuracy']:.4f}\n"
        f"  Macro F1-Score:          {summary['test_macro_f1']:.4f}\n"
        f"  Mean Instances / WSI:    {summary['mean_instances_per_wsi']:.1f} "
        f"(± {summary['std_instances_per_wsi']:.1f})\n"
        f"  Mean Inference / Slide:  {summary['mean_inference_time_ms']:.2f} ms\n"
        f"  Saved checkpoint:        {best_ckpt_path}\n"
        f"  Saved metrics JSON:      {metrics_path}"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate Gated ABMIL on Baseline or SLIC features."
    )
    parser.add_argument(
        "--experiment",
        type=str,
        required=True,
        choices=["baseline", "slic"],
        help="Experiment branch to train and evaluate.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.MIL_EPOCHS,
        help="Number of training epochs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_and_evaluate(experiment=args.experiment, epochs=args.epochs)


if __name__ == "__main__":
    main()
