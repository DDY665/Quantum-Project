"""
Generates 4 publication-grade 300-DPI figures for the research paper:
  1. fig_xai_qualitative_panel.png       — 3x3 Qualitative XAI (Normal / Bacterial / Viral x Original | Grad-CAM | ViT Rollout)
  2. fig_latent_space_tsne_pca.png       — 2-panel 8D Bottleneck t-SNE (3-Class clusters & Dataset B Kermany vs RSNA)
  3. fig_composite_confusion_matrices.png — 2x2 Hero Confusion Matrices (E2E A, Fourier Ring B, 3-Class DenseNet, 3-Class VQC)
  4. fig_fourier_vqc_circuit.png         — Clean 300-DPI 8-Qubit FourierVQC (Ring) Circuit Schematic
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from preprocessing.create_dataloaders import EVAL_TRANSFORM
from models.densenet121 import build_densenet121
from models.densenet_vit import build_densenet_vit
from models.compressed_model import build_compressed_model
from models.vqc import load_vqc_from_checkpoint
from models.hybrid_e2e import HybridQuantumClassicalModel
from evaluation.explainability import (
    load_medical_image,
    compute_densenet_gradcam,
    compute_vit_attention_map,
    render_vqc_circuit_figure,
)

FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
CKPT_DIR = PROJECT_ROOT / "checkpoints"


def generate_xai_panel():
    print("[1/4] Generating 3x3 Qualitative XAI Panel (300 DPI)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cls_names = ["Normal", "Bacterial", "Viral"]

    m_dense = build_densenet121(pretrained=False, num_classes=3)
    m_dense.load_state_dict(torch.load(CKPT_DIR / "densenet121_3class_dataset_A_best.pt", map_location="cpu", weights_only=False)["model_state_dict"])
    m_dense.to(device).eval()

    m_vit = build_densenet_vit(pretrained=False, num_classes=3)
    m_vit.load_state_dict(torch.load(CKPT_DIR / "densenet_vit_3class_dataset_A_best.pt", map_location="cpu", weights_only=False)["model_state_dict"])
    m_vit.to(device).eval()

    m_comp = build_compressed_model(output_dim=8, hidden_dim=128, num_classes=3, pretrained=False)
    m_comp.load_state_dict(torch.load(CKPT_DIR / "compression_3class_dataset_A_best.pt", map_location="cpu", weights_only=False)["model_state_dict"])
    m_comp.to(device).eval()

    m_vqc = load_vqc_from_checkpoint(CKPT_DIR / "vqc_enhanced_3class_dataset_A_best.pt", map_location="cpu")

    test_df = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "dataset_A_3class" / "splits" / "test.csv")
    samples = [
        ("Normal", Path(test_df[test_df["label"] == "NORMAL"].iloc[0]["path"])),
        ("Bacterial Pneumonia", Path(test_df[test_df["label"] == "BACTERIAL_PNEUMONIA"].iloc[0]["path"])),
        ("Viral Pneumonia", Path(test_df[test_df["label"] == "VIRAL_PNEUMONIA"].iloc[0]["path"])),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(12.5, 11.5))
    col_titles = ["(a) Original Chest Radiograph", "(b) DenseNet-121 Grad-CAM (Local)", "(c) ViT-B/16 Attention Rollout (Global)"]

    for r_idx, (gt_label, img_path) in enumerate(samples):
        img, _ = load_medical_image(img_path, img_path.name)
        x = EVAL_TRANSFORM(img.convert("L")).unsqueeze(0).to(device)
        with torch.no_grad():
            p_d = torch.softmax(m_dense(x), dim=1)[0].cpu().numpy()
            z = m_comp.extract_features(x).float().cpu()
            p_q = torch.softmax(m_vqc(z), dim=1)[0].numpy()

        _, cam_ov, _ = compute_densenet_gradcam(m_dense, x, img, alpha=0.45)
        _, vit_ov = compute_vit_attention_map(m_vit.vit, x, img, alpha=0.45)

        d_pred = f"{cls_names[int(np.argmax(p_d))]} ({p_d.max()*100:.1f}%)"
        q_pred = f"{cls_names[int(np.argmax(p_q))]} ({p_q.max()*100:.1f}%)"

        imgs_row = [img.convert("L"), cam_ov, vit_ov]
        sub_labels = [
            f"GT: {gt_label}",
            f"DenseNet: {d_pred}",
            f"8-Qubit VQC: {q_pred}",
        ]
        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            if c_idx == 0:
                ax.imshow(imgs_row[c_idx], cmap="gray")
            else:
                ax.imshow(imgs_row[c_idx])
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=11.5, fontweight="bold", pad=8)
            ax.set_xlabel(sub_labels[c_idx], fontsize=10, fontweight="bold", labelpad=5)

    plt.suptitle("Qualitative Dual Explainability: CNN Local Grad-CAM vs. ViT Global Self-Attention", fontsize=13.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    out = FIGURES_DIR / "fig_xai_qualitative_panel.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"    Saved {out.name}")


def generate_latent_space_tsne():
    print("[2/4] Generating 8-Dim Bottleneck t-SNE Latent Space Figure (300 DPI)...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8))

    # Left: 3-Class Dataset A test set (1,757 x 8)
    d3 = torch.load(PROJECT_ROOT / "data" / "cached_features" / "dataset_A_3class_test_features.pt", map_location="cpu", weights_only=False)
    f3 = d3["features"].numpy()
    y3 = d3["labels"].numpy()
    emb3 = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto").fit_transform(f3)
    for cls_id, (name, color) in enumerate([("Normal", "#10B981"), ("Bacterial Pneumonia", "#EF4444"), ("Viral Pneumonia", "#3B82F6")]):
        mask = y3 == cls_id
        ax1.scatter(emb3[mask, 0], emb3[mask, 1], s=14, alpha=0.72, c=color, label=f"{name} (n={mask.sum()})", edgecolors="none")
    ax1.set_title("(a) 3-Class 8-Dim Bottleneck Embedding (Dataset A Test)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("t-SNE Dimension 1", fontweight="bold")
    ax1.set_ylabel("t-SNE Dimension 2", fontweight="bold")
    ax1.legend(loc="best", frameon=True, fontsize=9)
    ax1.grid(True, linestyle="--", alpha=0.3)

    # Right: Dataset B test set colored by Cohort Source x Label (Kermany vs RSNA)
    db = torch.load(PROJECT_ROOT / "data" / "cached_features" / "dataset_B_test_features.pt", map_location="cpu", weights_only=False)
    fb = db["features"].numpy()
    yb = db["labels"].numpy()
    df_b = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "dataset_B" / "splits" / "test.csv")
    src_b = df_b["source"].values
    embb = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto").fit_transform(fb)

    groups = [
        ("Kermany Normal", (src_b == "KERMANY") & (yb == 0), "#10B981", "o"),
        ("Kermany Pneumonia", (src_b == "KERMANY") & (yb == 1), "#EF4444", "o"),
        ("RSNA Normal (Domain Shift)", (src_b == "RSNA") & (yb == 0), "#0EA5E9", "^"),
        ("RSNA Pneumonia (Domain Shift)", (src_b == "RSNA") & (yb == 1), "#F59E0B", "^"),
    ]
    for label, mask, color, marker in groups:
        if mask.any():
            ax2.scatter(embb[mask, 0], embb[mask, 1], s=18 if marker == "^" else 13, alpha=0.78, c=color, marker=marker, label=f"{label} (n={mask.sum()})", edgecolors="none")
    ax2.set_title("(b) Cross-Domain 8-Dim Embedding (Dataset B: Kermany vs. RSNA)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("t-SNE Dimension 1", fontweight="bold")
    ax2.set_ylabel("t-SNE Dimension 2", fontweight="bold")
    ax2.legend(loc="best", frameon=True, fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.3)

    plt.suptitle("8-Dimensional Quantum-Ready Bottleneck Feature Geometry (t-SNE)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    out = FIGURES_DIR / "fig_latent_space_tsne_pca.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"    Saved {out.name}")


def generate_composite_cms():
    print("[3/4] Generating 2x2 Composite Hero Confusion Matrix Grid (300 DPI)...")
    # 1. Dataset A E2E Hybrid VQC (compute exact test CM from checkpoint or load cached Fourier Ring A)
    # 2. Dataset B Fourier Ring VQC (122p)
    # 3. 3-Class DenseNet-121
    # 4. 3-Class 8-Qubit Enhanced VQC (pi/2)
    def _cm_from_cached(ckpt_name, cache_name):
        m = load_vqc_from_checkpoint(CKPT_DIR / ckpt_name)
        td = torch.load(PROJECT_ROOT / "data" / "cached_features" / cache_name, map_location="cpu", weights_only=False)
        with torch.no_grad():
            yp = m(td["features"].float()).argmax(dim=1).numpy()
        return confusion_matrix(td["labels"].numpy(), yp)

    cm_a_ring = _cm_from_cached("vqc_fourier_ring_dataset_A_best.pt", "dataset_A_test_features.pt")
    cm_b_ring = _cm_from_cached("vqc_fourier_ring_dataset_B_best.pt", "dataset_B_test_features.pt")
    cm_3c_dense = np.array(json.load(open(TABLES_DIR / "densenet121_3class_dataset_A_metrics.json"))["confusion_matrix_list"])
    cm_3c_vqc = np.array(json.load(open(TABLES_DIR / "vqc_enhanced_3class_dataset_A_metrics.json"))["confusion_matrix_list"])

    panels = [
        ("(a) Fourier Ring VQC — Dataset A (99.49%)", cm_a_ring, ["Normal", "Pneumonia"]),
        ("(b) Fourier Ring VQC — Dataset B (97.22%)", cm_b_ring, ["Normal", "Pneumonia"]),
        ("(c) DenseNet-121 — 3-Class Dataset A (92.60%)", cm_3c_dense, ["Normal", "Bacterial", "Viral"]),
        ("(d) 8-Qubit VQC (pi/2) — 3-Class Dataset A (91.24%)", cm_3c_vqc, ["Normal", "Bacterial", "Viral"]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.8))
    for ax, (title, cm, labels) in zip(axes.ravel(), panels):
        row_sums = cm.sum(axis=1, keepdims=True)
        ann = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                pct = (cm[i, j] / row_sums[i, 0]) * 100.0 if row_sums[i, 0] > 0 else 0.0
                ann[i, j] = f"{cm[i, j]}\n({pct:.1f}%)"
        sns.heatmap(cm, annot=ann, fmt="", cmap="Blues", cbar=False, xticklabels=labels, yticklabels=labels, ax=ax, annot_kws={"size": 10, "weight": "bold"})
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Predicted Label", fontweight="bold")
        ax.set_ylabel("Ground Truth Label", fontweight="bold")

    plt.suptitle("Hero Model Confusion Matrices Across Binary & 3-Class Clinical Benchmarks", fontsize=13.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    out = FIGURES_DIR / "fig_composite_confusion_matrices.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"    Saved {out.name}")


def generate_circuit_schematic():
    print("[4/4] Generating 300-DPI 8-Qubit FourierVQC Circuit Schematic...")
    vqc = load_vqc_from_checkpoint(CKPT_DIR / "vqc_fourier_ring_dataset_B_best.pt")
    fig = render_vqc_circuit_figure(vqc, torch.linspace(-0.8, 0.8, 8))
    out = FIGURES_DIR / "fig_fourier_vqc_circuit.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved {out.name}")


if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    generate_xai_panel()
    generate_latent_space_tsne()
    generate_composite_cms()
    generate_circuit_schematic()
    print("[+] All 4 publication figures generated successfully!")
