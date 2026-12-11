"""
Clinical Selective Prediction (Risk-Coverage Triage Curves).

Evaluates uncertainty-based deferral on Dataset B (Kermany + RSNA, n = 1,907)
and 3-Class Dataset A (n = 1,757): automatically diagnose the most confident
X% of scans and defer the remaining (100 - X)% most uncertain scans to a
radiologist. Computes Area Under Risk-Coverage Curve (AURC ↓) and accuracy at
100%, 95%, 90%, 85%, and 80% coverage.

Outputs:
  - results/tables/clinical_triage_risk_coverage.csv
  - results/tables/clinical_triage_risk_coverage.md
  - results/figures/fig_clinical_triage_risk_coverage.png (300 DPI)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from models.classical_head import ParamMatchedClassicalHead
from models.vqc import load_vqc_from_checkpoint

CKPT_DIR = PROJECT_ROOT / "checkpoints"
CACHED_DIR = PROJECT_ROOT / "data" / "cached_features"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"


def predictive_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1) / np.log(probs.shape[1])


def risk_coverage_curve(probs: np.ndarray, y_true: np.ndarray, coverages: np.ndarray):
    """Returns selective accuracy and selective risk (error rate) at each coverage level."""
    ent = predictive_entropy(probs)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)
    # Sort from MOST confident (lowest entropy) to LEAST confident
    order = np.argsort(ent)
    correct_sorted = correct[order]
    n = len(y_true)

    accs = []
    risks = []
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        acc_k = float(correct_sorted[:k].mean())
        accs.append(acc_k * 100.0)
        risks.append((1.0 - acc_k) * 100.0)
    aurc = float(np.trapezoid(np.array(risks) / 100.0, coverages))
    return np.array(accs), np.array(risks), aurc


def load_cached(name: str):
    d = torch.load(CACHED_DIR / name, map_location="cpu", weights_only=False)
    return d["features"].float(), d["labels"].numpy()


@torch.no_grad()
def infer_probs(model, X: torch.Tensor) -> np.ndarray:
    model.eval()
    return torch.softmax(model(X), dim=1).cpu().numpy()


def main():
    print("=" * 78)
    print("CLINICAL SELECTIVE PREDICTION (RISK-COVERAGE TRIAGE CURVES)")
    print("=" * 78)

    coverages = np.linspace(0.50, 1.00, 51)
    key_covs = [1.00, 0.95, 0.90, 0.85, 0.80]

    # --- 1. Dataset B (Kermany + RSNA, Binary) ---
    X_b, y_b = load_cached("dataset_B_test_features.pt")

    vqc_ring_b = load_vqc_from_checkpoint(CKPT_DIR / "vqc_fourier_ring_dataset_B_best.pt", map_location="cpu")
    vqc_enh_b = load_vqc_from_checkpoint(CKPT_DIR / "vqc_enhanced_dataset_B_best.pt", map_location="cpu")

    pm_123_b = ParamMatchedClassicalHead(input_dim=8, hidden_dim=11, num_classes=2)
    pm_123_b.load_state_dict(torch.load(CKPT_DIR / "param_matched_123p_classical_dataset_B_best.pt", map_location="cpu", weights_only=False)["model_state_dict"])

    models_b = {
        "Fourier Ring VQC (122p)": infer_probs(vqc_ring_b, X_b),
        "123p Classical MLP": infer_probs(pm_123_b, X_b),
        "Fixed-Freq Ring VQC (90p)": infer_probs(vqc_enh_b, X_b),
    }

    # --- 2. Dataset A 3-Class (Normal / Bacterial / Viral) ---
    X_3c, y_3c = load_cached("dataset_A_3class_test_features.pt")
    vqc_3c = load_vqc_from_checkpoint(CKPT_DIR / "vqc_enhanced_3class_dataset_A_best.pt", map_location="cpu")
    pm_3c = ParamMatchedClassicalHead(input_dim=8, hidden_dim=8, num_classes=3)
    pm_3c.load_state_dict(torch.load(CKPT_DIR / "param_matched_3class_dataset_A_best.pt", map_location="cpu", weights_only=False)["model_state_dict"])

    models_3c = {
        "8-Qubit Enhanced VQC (99p)": infer_probs(vqc_3c, X_3c),
        "99p Classical MLP": infer_probs(pm_3c, X_3c),
    }

    rows = []
    curves_b = {}
    for m_name, probs in models_b.items():
        accs, risks, aurc = risk_coverage_curve(probs, y_b, coverages)
        curves_b[m_name] = (accs, risks, aurc)
        row = {"Cohort / Task": "Dataset B (Binary, n=1,907)", "Model": m_name, "AURC (↓)": round(aurc, 5)}
        for c in key_covs:
            idx = int(np.argmin(np.abs(coverages - c)))
            row[f"Acc@{int(c*100)}% Cov"] = f"{accs[idx]:.2f}%"
        rows.append(row)

    curves_3c = {}
    for m_name, probs in models_3c.items():
        accs, risks, aurc = risk_coverage_curve(probs, y_3c, coverages)
        curves_3c[m_name] = (accs, risks, aurc)
        row = {"Cohort / Task": "Dataset A (3-Class, n=1,757)", "Model": m_name, "AURC (↓)": round(aurc, 5)}
        for c in key_covs:
            idx = int(np.argmin(np.abs(coverages - c)))
            row[f"Acc@{int(c*100)}% Cov"] = f"{accs[idx]:.2f}%"
        rows.append(row)

    res_df = pd.DataFrame(rows)
    print("\n" + res_df.to_string(index=False))

    csv_path = TABLES_DIR / "clinical_triage_risk_coverage.csv"
    md_path = TABLES_DIR / "clinical_triage_risk_coverage.md"
    res_df.to_csv(csv_path, index=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Clinical Selective Prediction: Uncertainty-Based Radiologist Triage\n\n")
        f.write("Scans are ranked by normalized predictive entropy; the most uncertain (100% − Coverage) cases are deferred to a radiologist.\n\n")
        f.write(res_df.to_markdown(index=False))
        f.write("\n")

    # 300-DPI 2-Panel Risk-Coverage Figure
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=300)

    ax1 = axes[0]
    pal_b = ["#10B981", "#3B82F6", "#F59E0B"]
    for (m_name, (accs, _, aurc)), col in zip(curves_b.items(), pal_b):
        ax1.plot(coverages * 100.0, accs, linewidth=2.2, color=col, label=f"{m_name} (AURC={aurc:.4f})")
    ax1.axvline(90, color="#6B7280", linestyle="--", linewidth=1.2, alpha=0.7, label="10% Radiologist Deferral")
    ax1.set_xlabel("Automated Coverage (% of Scans Auto-Diagnosed)")
    ax1.set_ylabel("Selective Accuracy (%)")
    ax1.set_title("(a) Dataset B (Kermany + RSNA) Binary Triage")
    ax1.set_xlim(50, 100)
    ax1.set_ylim(92, 100.3)
    ax1.invert_xaxis()
    ax1.legend(fontsize=8.2, loc="lower left", frameon=True)

    ax2 = axes[1]
    pal_3c = ["#10B981", "#3B82F6"]
    for (m_name, (accs, _, aurc)), col in zip(curves_3c.items(), pal_3c):
        ax2.plot(coverages * 100.0, accs, linewidth=2.2, color=col, label=f"{m_name} (AURC={aurc:.4f})")
    ax2.axvline(85, color="#6B7280", linestyle="--", linewidth=1.2, alpha=0.7, label="15% Radiologist Deferral")
    ax2.set_xlabel("Automated Coverage (% of Scans Auto-Diagnosed)")
    ax2.set_ylabel("Selective Accuracy (%)")
    ax2.set_title("(b) Dataset A 3-Class Subtyping Triage")
    ax2.set_xlim(50, 100)
    ax2.set_ylim(90, 100.3)
    ax2.invert_xaxis()
    ax2.legend(fontsize=8.2, loc="lower left", frameon=True)

    plt.tight_layout()
    fig_path = FIGURES_DIR / "fig_clinical_triage_risk_coverage.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[+] Saved table : {csv_path}")
    print(f"[+] Saved table : {md_path}")
    print(f"[+] Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
