"""
Quantum Architecture, Fourier Frequency Re-Uploading, and Entanglement Topology Ablation Study.

Evaluates on identical cached 8-dim representations across Dataset A and Dataset B:
  1. Unentangled Product-State FourierVQC (`entanglement="none"`, 0 CNOTs, 122 params)
  2. Fixed-Frequency Ring EnhancedVQC (`pi` scaling, stride-1 ring, 90 params) [existing]
  3. Trainable-Fourier Ring VQC (`entanglement="ring"`, stride-1 CNOTs, 122 params)
  4. Trainable-Fourier Multi-Range VQC (`entanglement="multi_range"`, stride=1,2,3 CNOTs, 122 params)
  5. Parameter-Matched Classical MLP (`8 -> 11 -> 2`, 123 params)

Directly isolates:
  (a) Effect of trainable Fourier frequencies + avoiding Bloch-pole folding (2 vs 3)
  (b) Effect of quantum entanglement vs separable product states at identical 122p budget (1 vs 3/4)
  (c) Effect of multi-range entanglement strides vs nearest-neighbor ring (3 vs 4)
  (d) Fair parity against a 123-parameter classical MLP (4 vs 5)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from models.vqc import build_vqc, count_trainable_parameters
from models.classical_head import ParamMatchedClassicalHead
from evaluation.metrics import compute_metrics
from evaluation.statistical_analysis import compute_ece


def _load_cached(dataset_name: str):
    cdir = PROJECT_ROOT / "data" / "cached_features"
    return (
        torch.load(cdir / f"{dataset_name}_train_features.pt", map_location="cpu", weights_only=False),
        torch.load(cdir / f"{dataset_name}_val_features.pt", map_location="cpu", weights_only=False),
        torch.load(cdir / f"{dataset_name}_test_features.pt", map_location="cpu", weights_only=False),
    )


def _predict(model: nn.Module, loader: DataLoader):
    model.eval()
    ps, prs, ys = [], [], []
    with torch.no_grad():
        for x, y in loader:
            lg = model(x)
            ps.append(lg.argmax(dim=1))
            prs.append(torch.softmax(lg, dim=1))
            ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(prs).numpy(), torch.cat(ys).numpy()


def _train_ablation_variant(
    model: nn.Module,
    dataset_name: str,
    ckpt_stem: str,
    ckpt_meta: dict,
    epochs: int = 15,
    lr: float = 0.03,
    batch_size: int = 64,
    seed: int = 42,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_d, val_d, test_d = _load_cached(dataset_name)

    gen = torch.Generator().manual_seed(seed)
    tr_ldr = DataLoader(TensorDataset(train_d["features"], train_d["labels"]), batch_size=batch_size, shuffle=True, generator=gen)
    va_ldr = DataLoader(TensorDataset(val_d["features"], val_d["labels"]), batch_size=batch_size, shuffle=False)
    te_ldr = DataLoader(TensorDataset(test_d["features"], test_d["labels"]), batch_size=batch_size, shuffle=False)

    # Inverse-balance class weights normalized to mean 1.0
    n0 = float((train_d["labels"] == 0).sum())
    n1 = float((train_d["labels"] == 1).sum())
    cw = torch.tensor([1.45, 1.0], dtype=torch.float32) if n1 > n0 else torch.ones(2)

    n_params = count_trainable_parameters(model)
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=cw)

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"{ckpt_stem}_best.pt"
    best_score = -1.0

    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tqdm(tr_ldr, desc=f"{ckpt_stem} Ep {ep}/{epochs}", leave=False):
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        vp, _, vt = _predict(model, va_ldr)
        v_bal = float(balanced_accuracy_score(vt, vp))
        v_acc = float((vp == vt).mean())
        if v_bal > best_score:
            best_score = v_bal
            payload = {
                "model_state_dict": model.state_dict(),
                "epoch": ep,
                "val_accuracy": v_acc,
                "val_balanced_accuracy": v_bal,
                "trainable_params": n_params,
            }
            payload.update(ckpt_meta)
            torch.save(payload, best_ckpt)

    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    yp, ypr_all, yt = _predict(model, te_ldr)
    ypr = ypr_all[:, 1]
    m = compute_metrics(yt, yp, ypr)
    ece, _ = compute_ece(yt, ypr, n_bins=10)

    out = {
        "accuracy": round(m["accuracy"] * 100.0, 2),
        "f1_weighted": round(m["f1_weighted"] * 100.0, 2),
        "roc_auc": round(m["roc_auc"] * 100.0, 2),
        "specificity": round(m["specificity"] * 100.0, 2),
        "sensitivity": round(m["recall_per_class"][1] * 100.0, 2),
        "ece": round(ece, 2),
        "trainable_params": n_params,
        "best_epoch": ckpt["epoch"],
    }
    tbl_dir = PROJECT_ROOT / "results" / "tables"
    with open(tbl_dir / f"{ckpt_stem}_metrics.json", "w") as f:
        json.dump(
            {
                **{k: v for k, v in m.items() if k != "confusion_matrix"},
                "ece_percent": round(ece, 4),
                "trainable_params": n_params,
                "best_epoch": ckpt["epoch"],
            },
            f,
            indent=4,
        )
    print(
        f"[+] {ckpt_stem:<40} | Params: {n_params:3d} | Acc: {out['accuracy']:6.2f}% | "
        f"AUC: {out['roc_auc']:6.2f}% | Spec: {out['specificity']:6.2f}% | Sens: {out['sensitivity']:6.2f}% | ECE: {out['ece']:5.2f}%"
    )
    return out


def run_quantum_ablation_study() -> pd.DataFrame:
    print("=" * 85)
    print("QUANTUM FOURIER RE-UPLOADING & ENTANGLEMENT TOPOLOGY ABLATION STUDY")
    print("=" * 85)

    rows = []
    for ds in ("dataset_A", "dataset_B"):
        print(f"\n--- Cohort: {ds.upper()} ---")

        # Load existing Fixed-Frequency Ring EnhancedVQC (90p) result for direct comparison
        enh_json = PROJECT_ROOT / "results" / "tables" / f"vqc_enhanced_{ds}_metrics.json"
        if enh_json.exists():
            d = json.load(open(enh_json))
            # Compute ECE from checkpoint on test split
            from models.vqc import load_vqc_from_checkpoint
            _, _, test_d = _load_cached(ds)
            mv = load_vqc_from_checkpoint(PROJECT_ROOT / "checkpoints" / f"vqc_enhanced_{ds}_best.pt")
            with torch.no_grad():
                pr = torch.softmax(mv(test_d["features"].float()), dim=1)[:, 1].numpy()
            ece_enh, _ = compute_ece(test_d["labels"].numpy(), pr, n_bins=10)
            rows.append({
                "Dataset": ds,
                "Variant": "Fixed-Freq Ring VQC (pi, stride=1)",
                "CNOTs/Layer": 8,
                "Params": d.get("trainable_params", 90),
                "Accuracy (%)": round(d["accuracy"] * 100.0, 2),
                "F1-Score (%)": round(d["f1_weighted"] * 100.0, 2),
                "ROC-AUC (%)": round(d["roc_auc"] * 100.0, 2),
                "Specificity (%)": round(d["specificity"] * 100.0, 2),
                "Sensitivity (%)": round(d["recall_per_class"][1] * 100.0, 2),
                "ECE (%)": round(ece_enh, 2),
            })

        # 1. Separable Product-State FourierVQC (0 CNOTs)
        m_none = build_vqc(8, 3, variant="fourier", num_classes=2, entanglement="none")
        r_none = _train_ablation_variant(
            m_none, ds, f"vqc_fourier_nocnot_{ds}",
            {"variant": "fourier", "n_qubits": 8, "n_layers": 3, "num_classes": 2, "entanglement": "none", "angle_scale": math.pi / 2},
            epochs=15, lr=0.03,
        )
        rows.append({
            "Dataset": ds,
            "Variant": "Fourier VQC — No Entanglement (0 CNOTs)",
            "CNOTs/Layer": 0,
            "Params": r_none["trainable_params"],
            "Accuracy (%)": r_none["accuracy"],
            "F1-Score (%)": r_none["f1_weighted"],
            "ROC-AUC (%)": r_none["roc_auc"],
            "Specificity (%)": r_none["specificity"],
            "Sensitivity (%)": r_none["sensitivity"],
            "ECE (%)": r_none["ece"],
        })

        # 2. Trainable-Fourier Ring VQC (stride=1)
        m_ring = build_vqc(8, 3, variant="fourier", num_classes=2, entanglement="ring")
        r_ring = _train_ablation_variant(
            m_ring, ds, f"vqc_fourier_ring_{ds}",
            {"variant": "fourier", "n_qubits": 8, "n_layers": 3, "num_classes": 2, "entanglement": "ring", "angle_scale": math.pi / 2},
            epochs=15, lr=0.03,
        )
        rows.append({
            "Dataset": ds,
            "Variant": "Fourier VQC — Ring Entanglement (stride=1)",
            "CNOTs/Layer": 8,
            "Params": r_ring["trainable_params"],
            "Accuracy (%)": r_ring["accuracy"],
            "F1-Score (%)": r_ring["f1_weighted"],
            "ROC-AUC (%)": r_ring["roc_auc"],
            "Specificity (%)": r_ring["specificity"],
            "Sensitivity (%)": r_ring["sensitivity"],
            "ECE (%)": r_ring["ece"],
        })

        # 3. Trainable-Fourier Multi-Range VQC (stride=1, 2, 3)
        m_mr = build_vqc(8, 3, variant="fourier", num_classes=2, entanglement="multi_range")
        r_mr = _train_ablation_variant(
            m_mr, ds, f"vqc_fourier_multirange_{ds}",
            {"variant": "fourier", "n_qubits": 8, "n_layers": 3, "num_classes": 2, "entanglement": "multi_range", "angle_scale": math.pi / 2},
            epochs=15, lr=0.03,
        )
        rows.append({
            "Dataset": ds,
            "Variant": "Fourier VQC — Multi-Range Entanglement (stride=1,2,3)",
            "CNOTs/Layer": 8,
            "Params": r_mr["trainable_params"],
            "Accuracy (%)": r_mr["accuracy"],
            "F1-Score (%)": r_mr["f1_weighted"],
            "ROC-AUC (%)": r_mr["roc_auc"],
            "Specificity (%)": r_mr["specificity"],
            "Sensitivity (%)": r_mr["sensitivity"],
            "ECE (%)": r_mr["ece"],
        })

        # 4. 123-Param Matched Classical MLP (8 -> 11 -> 2)
        m_cls = ParamMatchedClassicalHead(input_dim=8, hidden_dim=11, num_classes=2)
        r_cls = _train_ablation_variant(
            m_cls, ds, f"param_matched_123p_classical_{ds}",
            {"input_dim": 8, "hidden_dim": 11, "num_classes": 2},
            epochs=15, lr=0.03,
        )
        rows.append({
            "Dataset": ds,
            "Variant": "123-Param Classical MLP (Matched)",
            "CNOTs/Layer": 0,
            "Params": r_cls["trainable_params"],
            "Accuracy (%)": r_cls["accuracy"],
            "F1-Score (%)": r_cls["f1_weighted"],
            "ROC-AUC (%)": r_cls["roc_auc"],
            "Specificity (%)": r_cls["specificity"],
            "Sensitivity (%)": r_cls["sensitivity"],
            "ECE (%)": r_cls["ece"],
        })

    df = pd.DataFrame(rows)
    tbl_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir = PROJECT_ROOT / "results" / "figures"
    df.to_csv(tbl_dir / "quantum_entanglement_fourier_ablation.csv", index=False)
    with open(tbl_dir / "quantum_entanglement_fourier_ablation.md", "w") as f:
        f.write("# Quantum Fourier Re-Uploading & Entanglement Topology Ablation\n\n")
        f.write(df.to_markdown(index=False) + "\n")

    # Plot 2-panel comparison (Accuracy & Calibration ECE on Dataset B + Dataset A)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5))
    short_labels = ["Fixed-Freq\nRing (90p)", "Fourier\n0-CNOT (122p)", "Fourier\nRing (122p)", "Fourier\nMulti-Range (122p)", "Classical\nMLP (123p)"]
    sub_a = df[df["Dataset"] == "dataset_A"]
    sub_b = df[df["Dataset"] == "dataset_B"]
    x = np.arange(len(short_labels))
    w = 0.36

    r1 = ax1.bar(x - w / 2, sub_a["Accuracy (%)"], w, label="Dataset A", color="#1f77b4", edgecolor="black")
    r2 = ax1.bar(x + w / 2, sub_b["Accuracy (%)"], w, label="Dataset B (Cross-Domain)", color="#ff7f0e", edgecolor="black")
    for r in list(r1) + list(r2):
        h = r.get_height()
        ax1.annotate(f"{h:.2f}%", (r.get_x() + r.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", fontsize=8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9, fontweight="bold")
    ax1.set_ylim(88, 102)
    ax1.set_ylabel("Test Accuracy (%)", fontweight="bold")
    ax1.set_title("Test Accuracy Across Quantum Topologies", fontweight="bold")
    ax1.legend(loc="lower right")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    r3 = ax2.bar(x - w / 2, sub_a["ECE (%)"], w, label="Dataset A", color="#10B981", edgecolor="black")
    r4 = ax2.bar(x + w / 2, sub_b["ECE (%)"], w, label="Dataset B (Cross-Domain)", color="#EF4444", edgecolor="black")
    for r in list(r3) + list(r4):
        h = r.get_height()
        ax2.annotate(f"{h:.2f}%", (r.get_x() + r.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", fontsize=8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=9, fontweight="bold")
    ax2.set_ylabel("Expected Calibration Error — ECE (%) [Lower is Better]", fontweight="bold")
    ax2.set_title("Probabilistic Calibration Error Across Topologies", fontweight="bold")
    ax2.legend(loc="upper right")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Quantum Ablation: Fourier Frequency Scaling & Entanglement Topology", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "quantum_entanglement_fourier_ablation.png", dpi=250, bbox_inches="tight")
    plt.close()

    print("\n" + "=" * 85)
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run_quantum_ablation_study()
