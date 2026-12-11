"""
Cross-Cohort Domain-Shift Evaluation (Pediatric Kermany vs. Adult RSNA).

Evaluates two clinically critical questions on the Dataset B test set (n = 1,907:
1,749 Pediatric Kermany + 158 Adult RSNA):
  1. In-Cohort Breakdown of Dataset B models: separate accuracy, F1, ROC-AUC,
     sensitivity, and specificity on Kermany-only vs. RSNA-only test subsets.
  2. Zero-Shot Cross-Hospital Transfer: evaluate Dataset A models (trained
     exclusively on pediatric Kermany) directly on the unseen adult RSNA
     test subset (n = 158) without any fine-tuning.

Outputs:
  - results/tables/cross_cohort_kermany_rsna.csv
  - results/tables/cross_cohort_kermany_rsna.md
  - results/figures/fig_cross_cohort_domain_shift.png (300 DPI)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageFile
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from models.densenet121 import build_densenet121
from models.densenet_vit import build_densenet_vit
from models.compressed_model import build_compressed_model
from models.classical_head import ParamMatchedClassicalHead
from models.vqc import load_vqc_from_checkpoint

CKPT_DIR = PROJECT_ROOT / "checkpoints"
CACHED_DIR = PROJECT_ROOT / "data" / "cached_features"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TEST_B_CSV = PROJECT_ROOT / "data" / "processed" / "dataset_B" / "splits" / "test.csv"

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class _SubsetDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.paths = df["path"].tolist()
        self.labels = [1 if lbl == "PNEUMONIA" else 0 for lbl in df["label"].tolist()]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("L")
        return TRANSFORM(img), self.labels[idx]


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = np.argmax(probs, axis=1)
    acc = accuracy_score(y_true, preds) * 100.0
    f1 = f1_score(y_true, preds, average="weighted") * 100.0
    auc = roc_auc_score(y_true, probs[:, 1]) * 100.0
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    sens = (tp / max(1, tp + fn)) * 100.0
    spec = (tn / max(1, tn + fp)) * 100.0
    return {
        "Accuracy (%)": round(acc, 2),
        "F1-Score (%)": round(f1, 2),
        "ROC-AUC (%)": round(auc, 2),
        "Sensitivity (%)": round(sens, 2),
        "Specificity (%)": round(spec, 2),
    }


@torch.no_grad()
def predict_loader(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_p, all_y = [], []
    for x, y in loader:
        p = torch.softmax(model(x.to(device)), dim=1).cpu().numpy()
        all_p.append(p)
        all_y.append(y.numpy())
    return np.vstack(all_p), np.concatenate(all_y)


@torch.no_grad()
def extract_8d_and_predict_vqc(comp_model, vqc_model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    comp_model.eval()
    vqc_model.eval()
    all_p, all_y = [], []
    for x, y in loader:
        x = x.to(device)
        f_loc = comp_model.densenet(x)
        f_glb = comp_model.vit(x)
        z_8d = comp_model.compressor(torch.cat([f_loc, f_glb], dim=1)).float().cpu()
        p = torch.softmax(vqc_model(z_8d), dim=1).numpy()
        all_p.append(p)
        all_y.append(y.numpy())
    return np.vstack(all_p), np.concatenate(all_y)


def main():
    print("=" * 78)
    print("CROSS-COHORT EVALUATION: PEDIATRIC KERMANY vs. ADULT RSNA")
    print("=" * 78)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_b = pd.read_csv(TEST_B_CSV)
    is_rsna = (df_b["source"] == "RSNA").to_numpy()
    is_kerm = (df_b["source"] == "KERMANY").to_numpy()
    print(f"[*] Dataset B Test Split: {is_kerm.sum()} Kermany (Pediatric) + {is_rsna.sum()} RSNA (Adult)")

    # --- PART 1: Dataset B Trained Models (Mixed-Domain) Broken Down by Cohort ---
    cached_b = torch.load(CACHED_DIR / "dataset_B_test_features.pt", map_location="cpu", weights_only=False)
    X_b, y_b = cached_b["features"].float(), cached_b["labels"].numpy()

    vqc_ring_b = load_vqc_from_checkpoint(CKPT_DIR / "vqc_fourier_ring_dataset_B_best.pt", map_location="cpu")
    pm_123_b = ParamMatchedClassicalHead(input_dim=8, hidden_dim=11, num_classes=2)
    pm_123_b.load_state_dict(torch.load(CKPT_DIR / "param_matched_123p_classical_dataset_B_best.pt", map_location="cpu", weights_only=False)["model_state_dict"])

    with torch.no_grad():
        p_vqc_b = torch.softmax(vqc_ring_b(X_b), dim=1).numpy()
        p_pm_b = torch.softmax(pm_123_b(X_b), dim=1).numpy()

    rows = []
    for m_label, probs in [
        ("Fourier Ring VQC (122p)", p_vqc_b),
        ("123p Classical MLP", p_pm_b),
    ]:
        for cohort_name, mask in [
            ("Kermany Subset (n=1,749)", is_kerm),
            ("RSNA Adult Subset (n=158)", is_rsna),
            ("Combined Dataset B (n=1,907)", np.ones(len(y_b), dtype=bool)),
        ]:
            m = compute_metrics(y_b[mask], probs[mask])
            rows.append({
                "Regime": "Mixed-Domain (Trained on B)",
                "Model": m_label,
                "Test Cohort": cohort_name,
                **m,
            })

    # --- PART 2: Zero-Shot Cross-Hospital Transfer (Trained ONLY on Dataset A Kermany -> Tested on RSNA Adult) ---
    rsna_df = df_b[df_b["source"] == "RSNA"].reset_index(drop=True)
    rsna_loader = DataLoader(_SubsetDataset(rsna_df), batch_size=32, shuffle=False, num_workers=0)

    print("[*] Running Zero-Shot Pediatric->Adult (Dataset A -> RSNA n=158) evaluation...")
    m_dense_a = build_densenet121(pretrained=False, num_classes=2).to(device)
    m_dense_a.load_state_dict(torch.load(CKPT_DIR / "densenet121_dataset_A_best.pt", map_location=device, weights_only=False)["model_state_dict"])
    p_dense_zs, y_zs = predict_loader(m_dense_a, rsna_loader, device)

    m_vit_a = build_densenet_vit(pretrained=False, num_classes=2).to(device)
    m_vit_a.load_state_dict(torch.load(CKPT_DIR / "densenet_vit_dataset_A_best.pt", map_location=device, weights_only=False)["model_state_dict"])
    p_vit_zs, _ = predict_loader(m_vit_a, rsna_loader, device)

    m_comp_a = build_compressed_model(output_dim=8, hidden_dim=128, num_classes=2, pretrained=False, use_tanh_scaling=True).to(device)
    m_comp_a.load_state_dict(torch.load(CKPT_DIR / "compression_dataset_A_best.pt", map_location=device, weights_only=False)["model_state_dict"])
    vqc_ring_a = load_vqc_from_checkpoint(CKPT_DIR / "vqc_fourier_ring_dataset_A_best.pt", map_location="cpu")
    p_vqc_zs, _ = extract_8d_and_predict_vqc(m_comp_a, vqc_ring_a, rsna_loader, device)

    for m_label, probs in [
        ("DenseNet-121 (CNN)", p_dense_zs),
        ("DenseNet + ViT-B/16", p_vit_zs),
        ("Fourier Ring VQC (122p)", p_vqc_zs),
    ]:
        m = compute_metrics(y_zs, probs)
        rows.append({
            "Regime": "Zero-Shot (Trained on A only)",
            "Model": m_label,
            "Test Cohort": "Unseen RSNA Adult (n=158)",
            **m,
        })

    res_df = pd.DataFrame(rows)
    print("\n" + res_df.to_string(index=False))

    csv_path = TABLES_DIR / "cross_cohort_kermany_rsna.csv"
    md_path = TABLES_DIR / "cross_cohort_kermany_rsna.md"
    res_df.to_csv(csv_path, index=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Cross-Cohort Domain-Shift Evaluation (Pediatric Kermany vs. Adult RSNA)\n\n")
        f.write(
            "Breaks down Dataset B performance by hospital cohort (1,749 Pediatric Kermany vs. 158 Adult RSNA) "
            "and evaluates zero-shot transfer of Dataset A (Kermany-only) models onto unseen adult RSNA radiographs.\n\n"
        )
        f.write(res_df.to_markdown(index=False))
        f.write("\n")

    # 300-DPI Grouped Bar Chart
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=300)

    # Panel A: Mixed-Domain Breakdown (Kermany vs RSNA)
    ax1 = axes[0]
    sub_b = res_df[res_df["Regime"] == "Mixed-Domain (Trained on B)"]
    cohorts = ["Kermany Subset (n=1,749)", "RSNA Adult Subset (n=158)"]
    x = np.arange(len(cohorts))
    w = 0.34
    for idx, (m_name, col) in enumerate([("Fourier Ring VQC (122p)", "#10B981"), ("123p Classical MLP", "#3B82F6")]):
        vals = [float(sub_b[(sub_b["Model"] == m_name) & (sub_b["Test Cohort"] == c)]["ROC-AUC (%)"].iloc[0]) for c in cohorts]
        bars = ax1.bar(x + (idx - 0.5) * w, vals, w, color=col, label=m_name)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Pediatric Kermany\n(n=1,749)", "Adult RSNA\n(n=158)"])
    ax1.set_ylabel("ROC-AUC (%)")
    ax1.set_ylim(50, 105)
    ax1.set_title("(a) Mixed-Domain Dataset B Models by Cohort")
    ax1.legend(fontsize=8.5, loc="lower right")

    # Panel B: Zero-Shot Pediatric -> Adult Transfer
    ax2 = axes[1]
    sub_zs = res_df[res_df["Regime"] == "Zero-Shot (Trained on A only)"]
    m_names = sub_zs["Model"].tolist()
    x2 = np.arange(len(m_names))
    accs = sub_zs["Accuracy (%)"].tolist()
    aucs = sub_zs["ROC-AUC (%)"].tolist()
    b1 = ax2.bar(x2 - w / 2, accs, w, color="#F59E0B", label="Zero-Shot Accuracy (%)")
    b2 = ax2.bar(x2 + w / 2, aucs, w, color="#8B5CF6", label="Zero-Shot ROC-AUC (%)")
    for b, v in zip(b1, accs):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for b, v in zip(b2, aucs):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([m.replace(" (", "\n(") for m in m_names], fontsize=8.5)
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(30, 105)
    ax2.set_title("(b) Zero-Shot Pediatric (A) → Unseen Adult RSNA (n=158)")
    ax2.legend(fontsize=8.5, loc="lower right")

    plt.tight_layout()
    fig_path = FIGURES_DIR / "fig_cross_cohort_domain_shift.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[+] Saved table : {csv_path}")
    print(f"[+] Saved table : {md_path}")
    print(f"[+] Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
