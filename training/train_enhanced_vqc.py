"""
Phase 2 - Step 1: Train & evaluate the Enhanced 8-Qubit VQC on cached 8-dim features.

Unlike the Phase 1 lab script (test_enhanced_vqc.py), this pipeline:
  - selects the best epoch on the VALIDATION set (balanced accuracy), never the test set,
  - saves a reloadable checkpoint with model metadata,
  - saves test metrics, a confusion matrix and a ROC curve to results/.
"""
import sys
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import RocCurveDisplay, balanced_accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from models.vqc import build_vqc, count_trainable_parameters
from evaluation.metrics import compute_metrics

CLASS_NAMES = ["NON_PNEUMONIA", "PNEUMONIA"]


def _load_split(cache_dir: Path, dataset_name: str, split: str) -> dict:
    path = cache_dir / f"{dataset_name}_{split}_features.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run training/cache_features.py first.")
    return torch.load(path, map_location="cpu", weights_only=False)


def _predict(model: nn.Module, loader: DataLoader):
    model.eval()
    preds, probs, labels = [], [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x)
            preds.append(logits.argmax(dim=1))
            probs.append(torch.softmax(logits, dim=1))
            labels.append(y)
    return torch.cat(preds).numpy(), torch.cat(probs).numpy(), torch.cat(labels).numpy()


def train_and_eval_enhanced_vqc(dataset_name: str, config: dict) -> dict:
    q_cfg, t_cfg = config["quantum"], config["training"]
    experiment_name = f"vqc_enhanced_{dataset_name}"

    print("=" * 70)
    print(f"PHASE 2 | TRAINING ENHANCED 8-QUBIT VQC ON {dataset_name.upper()}")
    print("=" * 70)

    torch.manual_seed(t_cfg["seed"])
    np.random.seed(t_cfg["seed"])

    cache_dir = PROJECT_ROOT / "data" / "cached_features"
    train_d = _load_split(cache_dir, dataset_name, "train")
    val_d = _load_split(cache_dir, dataset_name, "val")
    test_d = _load_split(cache_dir, dataset_name, "test")

    gen = torch.Generator().manual_seed(t_cfg["seed"])
    bs = t_cfg["batch_size"]
    train_loader = DataLoader(TensorDataset(train_d["features"], train_d["labels"]), batch_size=bs, shuffle=True, generator=gen)
    val_loader = DataLoader(TensorDataset(val_d["features"], val_d["labels"]), batch_size=bs, shuffle=False)
    test_loader = DataLoader(TensorDataset(test_d["features"], test_d["labels"]), batch_size=bs, shuffle=False)

    n_pos = int((train_d["labels"] == 1).sum())
    n_neg = int((train_d["labels"] == 0).sum())
    print(f"Samples: Train {len(train_d['labels'])} | Val {len(val_d['labels'])} | Test {len(test_d['labels'])}")
    print(f"Train balance: {n_pos} PNEUMONIA vs {n_neg} NON_PNEUMONIA ({n_pos / n_neg:.2f}:1)")

    model = build_vqc(
        n_qubits=q_cfg["n_qubits"],
        n_layers=q_cfg["n_layers"],
        variant=q_cfg["variant"],
        num_classes=q_cfg["num_classes"],
    )
    n_params = count_trainable_parameters(model)
    print(f"Model: {q_cfg['variant']} VQC | {q_cfg['n_qubits']} qubits | {q_cfg['n_layers']} layers | {n_params} trainable params")

    epochs = t_cfg["num_epochs"]
    optimizer = Adam(model.parameters(), lr=t_cfg["learning_rate"])
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(t_cfg["class_weights"], dtype=torch.float32))

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"{experiment_name}_best.pt"
    best_score = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total = 0.0, 0
        for x_b, y_b in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            optimizer.zero_grad()
            loss = criterion(model(x_b), y_b)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y_b)
            total += len(y_b)
        scheduler.step()

        v_pred, _, v_true = _predict(model, val_loader)
        val_acc = float((v_pred == v_true).mean())
        val_bal = float(balanced_accuracy_score(v_true, v_pred))
        flag = ""
        if val_bal > best_score:
            best_score = val_bal
            torch.save({
                "model_state_dict": model.state_dict(),
                "variant": q_cfg["variant"],
                "n_qubits": q_cfg["n_qubits"],
                "n_layers": q_cfg["n_layers"],
                "num_classes": q_cfg["num_classes"],
                "class_weights": t_cfg["class_weights"],
                "epoch": epoch,
                "val_accuracy": val_acc,
                "val_balanced_accuracy": val_bal,
                "trainable_params": n_params,
            }, best_ckpt)
            flag = "  [*] best -> saved"
        print(f"Epoch {epoch:2d}/{epochs} | Train Loss {total_loss / total:.4f} | Val Acc {val_acc:.4f} | Val BalAcc {val_bal:.4f}{flag}")

    # ---- Test evaluation with the best (validation-selected) checkpoint ----
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    y_pred, y_prob_all, y_true = _predict(model, test_loader)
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
    serializable["trainable_params"] = n_params
    with open(tbl_dir / f"{experiment_name}_metrics.json", "w") as f:
        json.dump(serializable, f, indent=4)

    sens = metrics["recall_per_class"][1]
    print("\n" + "=" * 70)
    print(f"ENHANCED VQC ({dataset_name.upper()}) TEST RESULTS  [best epoch {ckpt['epoch']}]")
    print("=" * 70)
    print(f"Accuracy:    {metrics['accuracy'] * 100:.2f}%")
    print(f"F1 Score:    {metrics['f1_weighted'] * 100:.2f}%")
    print(f"ROC-AUC:     {metrics['roc_auc'] * 100:.2f}%")
    print(f"Specificity: {metrics['specificity'] * 100:.2f}%")
    print(f"Sensitivity: {sens * 100:.2f}%")
    print(f"Checkpoint:  {best_ckpt}")
    return metrics


def load_config() -> dict:
    with open(PROJECT_ROOT / "configs" / "quantum_enhanced.yaml", "r") as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else "dataset_B"
    train_and_eval_enhanced_vqc(ds, load_config())
