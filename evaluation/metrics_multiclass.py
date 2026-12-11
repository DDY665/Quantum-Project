"""
Multi-class (3-class) clinical evaluation metrics, confusion matrix, and
One-vs-Rest (OvR) ROC curve plotting for NORMAL vs. BACTERIAL vs. VIRAL pneumonia.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    auc,
    confusion_matrix,
)
from sklearn.preprocessing import label_binarize

CLASS_NAMES_3 = ["NORMAL", "BACTERIAL", "VIRAL"]


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int = 3,
) -> dict:
    """
    Computes multi-class accuracy, balanced accuracy, macro/weighted F1,
    precision, recall, per-class specificity, and OvR macro/weighted ROC-AUC.
    """
    labels = list(range(num_classes))
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    prec_w = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    prec_m = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    prec_pc = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist()

    rec_w = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    rec_m = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    rec_pc = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist()

    f1_w = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_m = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    f1_pc = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist()

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total = cm.sum()
    spec_pc = []
    for c in labels:
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = total - tp - fp - fn
        spec_pc.append(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0)
    spec_macro = float(np.mean(spec_pc))

    try:
        auc_macro = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
        auc_weighted = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted"))
    except ValueError:
        auc_macro, auc_weighted = 0.0, 0.0

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision_weighted": prec_w,
        "precision_macro": prec_m,
        "precision_per_class": [float(x) for x in prec_pc],
        "recall_weighted": rec_w,
        "recall_macro": rec_m,
        "recall_per_class": [float(x) for x in rec_pc],
        "f1_weighted": f1_w,
        "f1_macro": f1_m,
        "f1_per_class": [float(x) for x in f1_pc],
        "specificity_macro": spec_macro,
        "specificity_per_class": spec_pc,
        "roc_auc_macro": auc_macro,
        "roc_auc_weighted": auc_weighted,
        "confusion_matrix": cm,
    }


def save_multiclass_artifacts(
    metrics: dict,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    experiment_name: str,
    output_dir: Path,
    extra_meta: dict | None = None,
) -> None:
    fig_dir = output_dir / "figures"
    tbl_dir = output_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)

    # 1. 3x3 Confusion Matrix
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(
        metrics["confusion_matrix"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES_3,
        yticklabels=CLASS_NAMES_3,
    )
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title(f"3-Class Confusion Matrix: {experiment_name}")
    plt.tight_layout()
    plt.savefig(fig_dir / f"{experiment_name}_cm.png", dpi=200)
    plt.close()

    # 2. One-vs-Rest ROC Curves
    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    colors = ["#10B981", "#EF4444", "#3B82F6"]
    plt.figure(figsize=(6.5, 5.5))
    for i, (cls_name, color) in enumerate(zip(CLASS_NAMES_3, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        cls_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2, label=f"{cls_name} (AUC = {cls_auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"3-Class OvR ROC: {experiment_name} (Macro AUC = {metrics['roc_auc_macro']:.4f})")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / f"{experiment_name}_roc.png", dpi=200)
    plt.close()

    # 3. Metrics JSON
    serializable = {k: v for k, v in metrics.items() if k != "confusion_matrix"}
    serializable["confusion_matrix_list"] = metrics["confusion_matrix"].tolist()
    if extra_meta:
        serializable.update(extra_meta)
    with open(tbl_dir / f"{experiment_name}_metrics.json", "w") as f:
        json.dump(serializable, f, indent=4)
