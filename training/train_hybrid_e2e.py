"""
Phase 2 - Step 2b: Joint End-to-End Hybrid Quantum-Classical Fine-Tuning.

Connects DenseNet-121 + ViT-B/16 + MLP FeatureCompressor + 8-Qubit EnhancedVQC
in a single unified module and fine-tunes jointly so quantum circuit gradients
backpropagate directly into the classical compressor and top vision blocks.
"""
import sys
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import RocCurveDisplay, balanced_accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from preprocessing.create_dataloaders import create_dataloaders
from models.hybrid_e2e import HybridQuantumClassicalModel
from evaluation.metrics import compute_metrics

CLASS_NAMES = ["NON_PNEUMONIA", "PNEUMONIA"]


def _evaluate_split(model: nn.Module, loader, device: torch.device, use_amp: bool):
    model.eval()
    preds, probs, labels = [], [], []
    with torch.no_grad():
        for images, targets in tqdm(loader, desc="Evaluating", leave=False):
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
            p = torch.softmax(logits.float(), dim=1)
            preds.append(logits.argmax(dim=1).cpu())
            probs.append(p.cpu())
            labels.append(targets.cpu())
    return torch.cat(preds).numpy(), torch.cat(probs).numpy(), torch.cat(labels).numpy()


def train_and_eval_hybrid_e2e(dataset_name: str, config: dict) -> dict:
    m_cfg, t_cfg = config["model"], config["training"]
    experiment_name = f"hybrid_e2e_{dataset_name}"

    print("=" * 70)
    print(f"PHASE 2 | END-TO-END HYBRID QUANTUM-CLASSICAL FINE-TUNING ({dataset_name.upper()})")
    print("=" * 70)

    torch.manual_seed(t_cfg["seed"])
    np.random.seed(t_cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Classical trunk device: {device} (AMP={use_amp}) | Quantum VQC device: cpu")

    train_loader, val_loader, test_loader = create_dataloaders(
        dataset_name, batch_size=t_cfg["batch_size"]
    )

    model = HybridQuantumClassicalModel(
        num_classes=m_cfg["num_classes"],
        n_qubits=m_cfg["n_qubits"],
        n_layers=m_cfg["n_layers"],
        hidden_dim=m_cfg["hidden_dim"],
        dropout_rate=m_cfg["dropout_rate"],
        pretrained_backbone=False,
    )

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    comp_ckpt = ckpt_dir / f"compression_{dataset_name}_best.pt"
    vqc_ckpt = ckpt_dir / f"vqc_enhanced_{dataset_name}_best.pt"
    model.warm_start(comp_ckpt, vqc_ckpt)
    print(f"Warm-started from: {comp_ckpt.name} + {vqc_ckpt.name}")

    model.configure_finetuning(unfreeze_top_vision_blocks=m_cfg["unfreeze_top_vision_blocks"])
    model.to(device)

    vision_params = [
        p for p in list(model.densenet.parameters()) + list(model.vit.parameters()) if p.requires_grad
    ]
    comp_params = [p for p in model.compressor.parameters() if p.requires_grad]
    vqc_params = [p for p in model.vqc.parameters() if p.requires_grad]

    n_trainable = sum(p.numel() for p in vision_params + comp_params + vqc_params)
    print(
        f"Trainable params: total={n_trainable:,} "
        f"(vision_top={sum(p.numel() for p in vision_params):,}, "
        f"compressor={sum(p.numel() for p in comp_params):,}, "
        f"vqc={sum(p.numel() for p in vqc_params):,})"
    )

    optimizer = AdamW(
        [
            {"params": vision_params, "lr": t_cfg["lr_backbone_top"], "weight_decay": t_cfg["weight_decay"]},
            {"params": comp_params, "lr": t_cfg["lr_compressor"], "weight_decay": t_cfg["weight_decay"]},
            {"params": vqc_params, "lr": t_cfg["lr_vqc"], "weight_decay": 0.0},
        ]
    )
    epochs = t_cfg["num_epochs"]
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(t_cfg["class_weights"], dtype=torch.float32, device=device)
    )

    best_ckpt = ckpt_dir / f"{experiment_name}_best.pt"

    # Baseline (Epoch 0) validation before joint updates
    v_pred0, _, v_true0 = _evaluate_split(model, val_loader, device, use_amp)
    best_score = float(balanced_accuracy_score(v_true0, v_pred0))
    val_acc0 = float((v_pred0 == v_true0).mean())
    torch.save(
        {
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "epoch": 0,
            "val_accuracy": val_acc0,
            "val_balanced_accuracy": best_score,
            "num_classes": m_cfg["num_classes"],
            "n_qubits": m_cfg["n_qubits"],
            "n_layers": m_cfg["n_layers"],
        },
        best_ckpt,
    )
    print(f"Epoch  0 (warm-start) | Val Acc {val_acc0:.4f} | Val BalAcc {best_score:.4f}  [*] baseline saved")

    for epoch in range(1, epochs + 1):
        model.train()
        # Keep frozen BatchNorm layers in eval mode so running stats stay stable
        model.densenet.features.eval()
        if m_cfg["unfreeze_top_vision_blocks"]:
            model.densenet.features.denseblock4.train()
            model.densenet.features.norm5.train()

        total_loss, total = 0.0, 0
        pbar = tqdm(train_loader, desc=f"E2E Epoch {epoch}/{epochs}", leave=False)
        for images, targets in pbar:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                z_8d = model.extract_latent(images)
            logits = model.vqc(z_8d.float().cpu()).to(device)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(targets)
            total += len(targets)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()

        v_pred, _, v_true = _evaluate_split(model, val_loader, device, use_amp)
        val_acc = float((v_pred == v_true).mean())
        val_bal = float(balanced_accuracy_score(v_true, v_pred))
        flag = ""
        if val_bal >= best_score:
            best_score = val_bal
            torch.save(
                {
                    "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "epoch": epoch,
                    "val_accuracy": val_acc,
                    "val_balanced_accuracy": val_bal,
                    "num_classes": m_cfg["num_classes"],
                    "n_qubits": m_cfg["n_qubits"],
                    "n_layers": m_cfg["n_layers"],
                },
                best_ckpt,
            )
            flag = "  [*] best -> saved"
        print(f"Epoch {epoch:2d}/{epochs} | Train Loss {total_loss / total:.4f} | Val Acc {val_acc:.4f} | Val BalAcc {val_bal:.4f}{flag}")

    # Final evaluation on test set
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    y_pred, y_prob_all, y_true = _evaluate_split(model, test_loader, device, use_amp)
    y_prob = y_prob_all[:, 1]
    metrics = compute_metrics(y_true, y_pred, y_prob)

    fig_dir = PROJECT_ROOT / "results" / "figures"
    tbl_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 5))
    sns.heatmap(metrics["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title(f"Confusion Matrix: {experiment_name}")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{experiment_name}_cm.png")
    plt.close()

    plt.figure(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, y_prob)
    plt.title(f"ROC Curve: {experiment_name}")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{experiment_name}_roc.png")
    plt.close()

    serializable = {k: v for k, v in metrics.items() if k != "confusion_matrix"}
    serializable["best_epoch"] = ckpt["epoch"]
    serializable["trainable_params"] = n_trainable
    with open(tbl_dir / f"{experiment_name}_metrics.json", "w") as f:
        json.dump(serializable, f, indent=4)

    sens = metrics["recall_per_class"][1]
    print("\n" + "=" * 70)
    print(f"HYBRID E2E ({dataset_name.upper()}) TEST RESULTS  [best epoch {ckpt['epoch']}]")
    print("=" * 70)
    print(f"Accuracy:    {metrics['accuracy'] * 100:.2f}%")
    print(f"F1 Score:    {metrics['f1_weighted'] * 100:.2f}%")
    print(f"ROC-AUC:     {metrics['roc_auc'] * 100:.2f}%")
    print(f"Specificity: {metrics['specificity'] * 100:.2f}%")
    print(f"Sensitivity: {sens * 100:.2f}%")
    return metrics


def load_config() -> dict:
    with open(PROJECT_ROOT / "configs" / "hybrid_e2e.yaml", "r") as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else "dataset_A"
    train_and_eval_hybrid_e2e(ds, load_config())
