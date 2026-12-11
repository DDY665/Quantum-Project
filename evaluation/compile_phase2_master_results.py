"""
Compiles the unified Phase 1 + Phase 2 Master Benchmark Table (Binary Cohorts A & B),
comparing DenseNet-121, DenseNet+ViT, Classical 8-Dim Bottleneck, 90-Param Classical
Baseline, Phase 1 Baseline VQC, Phase 2 Enhanced VQC, and Phase 2 End-to-End Hybrid VQC.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

PHASE2_BINARY_EXPERIMENTS = [
    ("Exp 01", "DenseNet121 Baseline (1024d)", "Dataset A", "densenet121_dataset_A_metrics.json"),
    ("Exp 02", "DenseNet121 Baseline (1024d)", "Dataset B", "densenet121_dataset_B_metrics.json"),
    ("Exp 03", "DenseNet121 + ViT-B/16 (1792d)", "Dataset A", "densenet_vit_dataset_A_metrics.json"),
    ("Exp 04", "DenseNet121 + ViT-B/16 (1792d)", "Dataset B", "densenet_vit_dataset_B_metrics.json"),
    ("Exp 05", "Classical 8-Dim Bottleneck", "Dataset A", "compression_dataset_A_metrics.json"),
    ("Exp 06", "Classical 8-Dim Bottleneck", "Dataset B", "compression_dataset_B_metrics.json"),
    ("Exp 07", "Baseline 8-Qubit VQC (Phase 1)", "Dataset A", "vqc_dataset_A_metrics.json"),
    ("Exp 08", "Baseline/Lab 8-Qubit VQC (Phase 1)", "Dataset B", "vqc_dataset_B_metrics.json"),
    ("Exp 09", "Enhanced 8-Qubit VQC (90p)", "Dataset A", "vqc_enhanced_dataset_A_metrics.json"),
    ("Exp 10", "Enhanced 8-Qubit VQC (90p)", "Dataset B", "vqc_enhanced_dataset_B_metrics.json"),
    ("Exp 11", "90-Param Classical MLP (90p)", "Dataset A", "param_matched_classical_dataset_A_metrics.json"),
    ("Exp 12", "90-Param Classical MLP (90p)", "Dataset B", "param_matched_classical_dataset_B_metrics.json"),
    ("Exp 13", "End-to-End Hybrid VQC (Joint)", "Dataset A", "hybrid_e2e_dataset_A_metrics.json"),
    ("Exp 14", "End-to-End Hybrid VQC (Joint)", "Dataset B", "hybrid_e2e_dataset_B_metrics.json"),
]


def compile_phase2_tables() -> pd.DataFrame:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for exp_id, model_label, ds_label, fname in PHASE2_BINARY_EXPERIMENTS:
        fpath = TABLES_DIR / fname
        if not fpath.exists():
            continue
        with open(fpath, "r") as f:
            d = json.load(f)
        sens = d["recall_per_class"][1] * 100.0 if len(d.get("recall_per_class", [])) > 1 else d.get("recall_weighted", 0.0) * 100.0
        rows.append({
            "Experiment": exp_id,
            "Model Architecture": model_label,
            "Dataset": ds_label,
            "Accuracy (%)": round(d.get("accuracy", 0.0) * 100.0, 2),
            "F1-Score (%)": round(d.get("f1_weighted", 0.0) * 100.0, 2),
            "ROC-AUC (%)": round(d.get("roc_auc", 0.0) * 100.0, 2),
            "Specificity (%)": round(d.get("specificity", 0.0) * 100.0, 2),
            "Sensitivity (%)": round(sens, 2),
            "Precision (%)": round(d.get("precision_weighted", 0.0) * 100.0, 2),
        })

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "phase2_master_benchmark_table.csv", index=False)
    with open(TABLES_DIR / "phase2_master_benchmark_table.md", "w") as f:
        f.write("# Phase 1 + Phase 2 Unified Master Benchmark Results\n\n")
        f.write(df.to_markdown(index=False) + "\n")

    # Plot comparative figure across key models
    plot_models = [
        ("DenseNet121 Baseline (1024d)", "DenseNet121"),
        ("DenseNet121 + ViT-B/16 (1792d)", "DenseNet+ViT"),
        ("Classical 8-Dim Bottleneck", "8D Bottleneck"),
        ("90-Param Classical MLP (90p)", "90p Classical"),
        ("Enhanced 8-Qubit VQC (90p)", "Enhanced VQC"),
        ("End-to-End Hybrid VQC (Joint)", "E2E Hybrid VQC"),
    ]
    present = [pm for pm in plot_models if (df["Model Architecture"] == pm[0]).any()]
    if present:
        labels = [pm[1] for pm in present]
        acc_a, acc_b = [], []
        for full_name, _ in present:
            va = df.loc[(df["Model Architecture"] == full_name) & (df["Dataset"] == "Dataset A"), "Accuracy (%)"]
            vb = df.loc[(df["Model Architecture"] == full_name) & (df["Dataset"] == "Dataset B"), "Accuracy (%)"]
            acc_a.append(float(va.values[0]) if len(va) else 0.0)
            acc_b.append(float(vb.values[0]) if len(vb) else 0.0)

        x = np.arange(len(labels))
        w = 0.36
        fig, ax = plt.subplots(figsize=(12, 5.5))
        r1 = ax.bar(x - w / 2, acc_a, w, label="Dataset A (Kermany)", color="#1f77b4", edgecolor="black")
        r2 = ax.bar(x + w / 2, acc_b, w, label="Dataset B (Kermany + RSNA)", color="#ff7f0e", edgecolor="black")
        for r in list(r1) + list(r2):
            h = r.get_height()
            if h > 0:
                ax.annotate(f"{h:.2f}%", (r.get_x() + r.get_width() / 2, h), xytext=(0, 3),
                            textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontweight="bold")
        ax.set_ylim(75, 104)
        ax.set_ylabel("Test Accuracy (%)", fontweight="bold")
        ax.set_title("Phase 2 Unified Benchmark: Classical vs. Parameter-Matched vs. Quantum VQC", fontsize=13, fontweight="bold")
        ax.legend(loc="lower left")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "phase2_master_benchmark_comparison.png", dpi=250)
        plt.close()

    print("=" * 85)
    print("PHASE 1 + PHASE 2 UNIFIED MASTER BENCHMARK SUMMARY")
    print("=" * 85)
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    compile_phase2_tables()
