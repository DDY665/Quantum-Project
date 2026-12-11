"""
Finite-Shot Projective Measurement Budget Benchmark.

Evaluates the trained 8-qubit FourierVQC under realistic finite-shot projective
sampling (`shots in {16, 32, 64, 128, 256, 512, 1024, 2048, 4096}` vs. analytic
infinite-shot expectation) across the full test splits of Dataset A (1,757 scans)
and Dataset B (1,907 scans).

Uses exact joint 8-qubit Born-rule bitstring distributions P(b in {0,1}^8) = |<b|psi>|^2
so multi-qubit entanglement correlations between Z_0 ... Z_7 are preserved identically
to hardware single-circuit multi-qubit Z-basis readout.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from models.vqc import load_vqc_from_checkpoint


def _build_z_eigenvalue_matrix(n_qubits: int = 8) -> np.ndarray:
    """
    Returns matrix M of shape (2^n_qubits, n_qubits) where M[b, i] in {+1, -1}
    is the Pauli-Z eigenvalue (+1 for |0>, -1 for |1>) of wire i for basis state b.
    PennyLane orders basis states big-endian: wire 0 is the most significant bit.
    """
    n_states = 1 << n_qubits
    states = np.arange(n_states, dtype=np.int64)[:, None]
    shifts = np.arange(n_qubits - 1, -1, -1, dtype=np.int64)[None, :]
    bits = (states >> shifts) & 1
    return (1.0 - 2.0 * bits).astype(np.float64)


def run_finite_shot_benchmark(
    shot_budgets: list[int] | None = None,
    n_trials: int = 10,
) -> pd.DataFrame:
    if shot_budgets is None:
        shot_budgets = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]

    print("=" * 80)
    print("FINITE-SHOT PROJECTIVE MEASUREMENT BUDGET BENCHMARK (8-QUBIT FOURIER VQC)")
    print("=" * 80)

    z_eig = _build_z_eigenvalue_matrix(8)  # (256, 8)
    rng = np.random.default_rng(42)
    rows = []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    colors = {"dataset_A": ("#1f77b4", "Dataset A (1,757 scans)"), "dataset_B": ("#ff7f0e", "Dataset B (1,907 scans)")}

    for ds in ("dataset_A", "dataset_B"):
        ckpt_path = PROJECT_ROOT / "checkpoints" / f"vqc_fourier_multirange_{ds}_best.pt"
        model = load_vqc_from_checkpoint(ckpt_path)

        test_d = torch.load(
            PROJECT_ROOT / "data" / "cached_features" / f"{ds}_test_features.pt",
            map_location="cpu",
            weights_only=False,
        )
        feats = test_d["features"].float()
        y_true = test_d["labels"].numpy()

        with torch.no_grad():
            analytic_exp = model.quantum_features(feats).double().numpy()  # (N, 8)
            born_probs = model.born_probabilities(feats).double().numpy()  # (N, 256)
            r_w = model.readout.weight.detach().double().numpy()           # (2, 8)
            r_b = model.readout.bias.detach().double().numpy()             # (2,)

        # Normalize tiny numerical drift so each row sums strictly to 1.0
        born_probs = np.clip(born_probs, 0.0, 1.0)
        born_probs /= born_probs.sum(axis=1, keepdims=True)

        # Verify Born-rule bit-ordering matches analytic <Z_i> within 1e-5
        max_err = float(np.max(np.abs(born_probs @ z_eig - analytic_exp)))
        if max_err > 1e-4:
            raise RuntimeError(f"Born probability eigenvalue mismatch: max_err={max_err}")
        print(f"\n[{ds.upper()}] Verified exact Born-rule joint distribution (max analytic deviation = {max_err:.2e})")

        # Analytic infinite-shot baseline
        logits_inf = analytic_exp @ r_w.T + r_b
        exp_l = np.exp(logits_inf - logits_inf.max(axis=1, keepdims=True))
        probs_inf = (exp_l / exp_l.sum(axis=1, keepdims=True))[:, 1]
        preds_inf = logits_inf.argmax(axis=1)
        acc_inf = float(accuracy_score(y_true, preds_inf) * 100.0)
        auc_inf = float(roc_auc_score(y_true, probs_inf) * 100.0)
        f1_inf = float(f1_score(y_true, preds_inf, average="weighted") * 100.0)
        print(f"  Analytic (inf shots) | Acc: {acc_inf:.2f}% | F1: {f1_inf:.2f}% | ROC-AUC: {auc_inf:.2f}%")

        shot_means_acc, shot_stds_acc = [], []
        shot_means_auc, shot_stds_auc = [], []

        for shots in shot_budgets:
            t_accs, t_aucs, t_f1s = [], [], []
            for _ in range(n_trials):
                # Multinomial projective bitstring counts per patient radiograph: (N, 256)
                counts = np.array([rng.multinomial(shots, p_row) for p_row in born_probs], dtype=np.float64)
                est_exp = (counts / float(shots)) @ z_eig  # (N, 8)
                lg = est_exp @ r_w.T + r_b
                el = np.exp(lg - lg.max(axis=1, keepdims=True))
                pr = (el / el.sum(axis=1, keepdims=True))[:, 1]
                pd_c = lg.argmax(axis=1)

                t_accs.append(accuracy_score(y_true, pd_c) * 100.0)
                t_aucs.append(roc_auc_score(y_true, pr) * 100.0)
                t_f1s.append(f1_score(y_true, pd_c, average="weighted") * 100.0)

            m_acc, s_acc = float(np.mean(t_accs)), float(np.std(t_accs))
            m_auc, s_auc = float(np.mean(t_aucs)), float(np.std(t_aucs))
            m_f1 = float(np.mean(t_f1s))
            shot_means_acc.append(m_acc)
            shot_stds_acc.append(s_acc)
            shot_means_auc.append(m_auc)
            shot_stds_auc.append(s_auc)

            rows.append({
                "dataset": ds,
                "shots": shots,
                "accuracy_mean": round(m_acc, 2),
                "accuracy_std": round(s_acc, 2),
                "f1_mean": round(m_f1, 2),
                "roc_auc_mean": round(m_auc, 2),
                "roc_auc_std": round(s_auc, 2),
                "analytic_accuracy": round(acc_inf, 2),
                "analytic_roc_auc": round(auc_inf, 2),
                "accuracy_gap_to_analytic": round(m_acc - acc_inf, 2),
            })
            print(f"  shots={shots:4d} | Acc: {m_acc:6.2f}% ± {s_acc:4.2f}% | ROC-AUC: {m_auc:6.2f}% ± {s_auc:4.2f}%")

        color, label = colors[ds]
        ax1.errorbar(shot_budgets, shot_means_acc, yerr=shot_stds_acc, fmt="-o", color=color, lw=2, capsize=3, label=f"{label} (Finite Shots)")
        ax1.axhline(acc_inf, color=color, linestyle="--", alpha=0.55, label=f"{ds} Analytic (∞)")

        ax2.errorbar(shot_budgets, shot_means_auc, yerr=shot_stds_auc, fmt="-s", color=color, lw=2, capsize=3, label=f"{label} (Finite Shots)")
        ax2.axhline(auc_inf, color=color, linestyle="--", alpha=0.55, label=f"{ds} Analytic (∞)")

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(shot_budgets)
    ax1.set_xticklabels([str(s) for s in shot_budgets])
    ax1.set_xlabel("Projective Measurement Shots per Radiograph (log2 scale)", fontweight="bold")
    ax1.set_ylabel("Test Accuracy (%)", fontweight="bold")
    ax1.set_title("Accuracy vs. QPU Measurement Shot Budget", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5, loc="lower right")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(shot_budgets)
    ax2.set_xticklabels([str(s) for s in shot_budgets])
    ax2.set_xlabel("Projective Measurement Shots per Radiograph (log2 scale)", fontweight="bold")
    ax2.set_ylabel("ROC-AUC (%)", fontweight="bold")
    ax2.set_title("ROC-AUC vs. QPU Measurement Shot Budget", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="lower right")

    plt.suptitle("8-Qubit Fourier VQC: Finite-Shot Projective Sampling Convergence (10 Trials)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()

    tbl_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir = PROJECT_ROOT / "results" / "figures"
    df = pd.DataFrame(rows)
    df.to_csv(tbl_dir / "quantum_finite_shot_benchmark.csv", index=False)
    with open(tbl_dir / "quantum_finite_shot_benchmark.md", "w") as f:
        f.write("# Finite-Shot Projective Measurement Budget Benchmark (10 Monte Carlo Trials)\n\n")
        f.write(df.to_markdown(index=False) + "\n")
    plt.savefig(fig_dir / "quantum_finite_shot_benchmark.png", dpi=250, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Saved finite-shot tables & figure to results/")
    return df


if __name__ == "__main__":
    run_finite_shot_benchmark()
