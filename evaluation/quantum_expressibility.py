"""
Quantum Circuit Expressibility (Sim et al., 2019), Meyer-Wallach Entanglement (Q),
and Barren-Plateau Gradient Variance Analysis for 8-Qubit VQC Topologies.

Compares:
  1. Fourier 0-CNOT (Separable Product State)
  2. Fixed-Freq Ring (EnhancedVQC, stride-1 CNOT)
  3. Fourier Ring (Trainable Freq + stride-1 CNOT + final Ry)
  4. Fourier Multi-Range (Trainable Freq + strides 1-2-3 CNOT + final Ry)

Outputs:
  - results/tables/quantum_expressibility_entanglement.csv
  - results/tables/quantum_expressibility_entanglement.md
  - results/figures/fig_quantum_expressibility_entanglement.png (300 DPI)
"""

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

N_QUBITS = 8
N_LAYERS = 3
N_PAIRS = 500       # 500 fidelity pairs = 1,000 sampled states per ansatz
N_BINS = 75         # Standard Sim et al. (2019) histogram resolution
N_GRAD_SAMPLES = 80 # Random initializations for barren-plateau gradient variance
SEED = 42


def meyer_wallach_q(state_vec: np.ndarray, n_qubits: int = N_QUBITS) -> float:
    """
    Exact Meyer-Wallach global entanglement measure Q(|psi>) in [0, 1]:
        Q = 2 * (1 - (1/n) * sum_{k=0}^{n-1} Tr(rho_k^2))
    where rho_k is the 1-qubit reduced density matrix of qubit k.
    """
    psi = state_vec.reshape([2] * n_qubits)
    purity_sum = 0.0
    for k in range(n_qubits):
        # Move qubit k to axis 0, flatten remaining (2^(n-1)) dimensions
        psi_k = np.moveaxis(psi, k, 0).reshape(2, -1)
        rho_k = psi_k @ psi_k.conj().T  # (2, 2) reduced density matrix
        purity_sum += float(np.real(np.trace(rho_k @ rho_k)))
    q_val = 2.0 * (1.0 - purity_sum / n_qubits)
    return max(0.0, min(1.0, q_val))


def haar_bin_probabilities(n_qubits: int = N_QUBITS, n_bins: int = N_BINS) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact integral of Haar-random fidelity PDF P_Haar(F) = (N-1)(1-F)^(N-2)
    over uniform bins on [0, 1], where N = 2^n_qubits.
    """
    dim = 2 ** n_qubits
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # CDF(F) = 1 - (1 - F)^(N - 1)
    cdf = 1.0 - np.power(1.0 - edges, dim - 1)
    probs = np.diff(cdf)
    probs = np.clip(probs, 1e-15, None)
    probs /= probs.sum()
    return edges, probs


def kl_divergence_expressibility(fidelities: np.ndarray, n_qubits: int = N_QUBITS, n_bins: int = N_BINS) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Computes D_KL(P_PQC(F) || P_Haar(F)) in nats. Lower = more expressive."""
    edges, p_haar = haar_bin_probabilities(n_qubits, n_bins)
    counts, _ = np.histogram(fidelities, bins=edges)
    p_pqc = counts.astype(np.float64) / max(1, counts.sum())
    # Only sum where P_PQC > 0 (standard definition of KL divergence)
    mask = p_pqc > 0
    kl = float(np.sum(p_pqc[mask] * np.log(p_pqc[mask] / p_haar[mask])))
    return kl, edges, p_pqc, p_haar


def build_state_qnode(entanglement: str, trainable_freq: bool, final_ry: bool):
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev)
    def circuit(x, weights, freq_scales, f_ry):
        for l in range(N_LAYERS):
            scaled = x * freq_scales[l] if trainable_freq else x * math.pi
            qml.AngleEmbedding(scaled, wires=range(N_QUBITS), rotation="Y")
            for i in range(N_QUBITS):
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
            if entanglement == "ring":
                for i in range(N_QUBITS):
                    qml.CNOT(wires=[i, (i + 1) % N_QUBITS])
            elif entanglement == "multi_range":
                stride = (l % (N_QUBITS - 1)) + 1
                for i in range(N_QUBITS):
                    qml.CNOT(wires=[i, (i + stride) % N_QUBITS])
        if final_ry:
            for i in range(N_QUBITS):
                qml.RY(f_ry[i], wires=i)
        return qml.state()

    return circuit


def build_grad_qnode(entanglement: str, trainable_freq: bool, final_ry: bool):
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, weights, freq_scales, f_ry):
        for l in range(N_LAYERS):
            scaled = x * freq_scales[l] if trainable_freq else x * math.pi
            qml.AngleEmbedding(scaled, wires=range(N_QUBITS), rotation="Y")
            for i in range(N_QUBITS):
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
            if entanglement == "ring":
                for i in range(N_QUBITS):
                    qml.CNOT(wires=[i, (i + 1) % N_QUBITS])
            elif entanglement == "multi_range":
                stride = (l % (N_QUBITS - 1)) + 1
                for i in range(N_QUBITS):
                    qml.CNOT(wires=[i, (i + stride) % N_QUBITS])
        if final_ry:
            for i in range(N_QUBITS):
                qml.RY(f_ry[i], wires=i)
        return qml.expval(qml.PauliZ(0))

    return circuit


def evaluate_ansatz(name: str, entanglement: str, trainable_freq: bool, final_ry: bool, rng: np.random.Generator):
    state_fn = build_state_qnode(entanglement, trainable_freq, final_ry)
    grad_fn = build_grad_qnode(entanglement, trainable_freq, final_ry)

    fidelities = np.zeros(N_PAIRS, dtype=np.float64)
    q_vals = np.zeros(N_PAIRS * 2, dtype=np.float64)

    for p in range(N_PAIRS):
        x1 = rng.uniform(-1.0, 1.0, size=(N_QUBITS,))
        x2 = rng.uniform(-1.0, 1.0, size=(N_QUBITS,))
        w1 = rng.uniform(0.0, 2.0 * math.pi, size=(N_LAYERS, N_QUBITS, 3))
        w2 = rng.uniform(0.0, 2.0 * math.pi, size=(N_LAYERS, N_QUBITS, 3))
        f1 = rng.uniform(0.5, math.pi, size=(N_LAYERS, N_QUBITS))
        f2 = rng.uniform(0.5, math.pi, size=(N_LAYERS, N_QUBITS))
        r1 = rng.uniform(0.0, 2.0 * math.pi, size=(N_QUBITS,))
        r2 = rng.uniform(0.0, 2.0 * math.pi, size=(N_QUBITS,))

        s1 = np.asarray(state_fn(x1, w1, f1, r1))
        s2 = np.asarray(state_fn(x2, w2, f2, r2))

        overlap = np.vdot(s1, s2)
        fidelities[p] = float(np.real(overlap * np.conj(overlap)))
        q_vals[2 * p] = meyer_wallach_q(s1, N_QUBITS)
        q_vals[2 * p + 1] = meyer_wallach_q(s2, N_QUBITS)

    kl_expr, edges, p_pqc, p_haar = kl_divergence_expressibility(fidelities, N_QUBITS, N_BINS)

    # Barren-plateau gradient variance diagnostic on d<Z_0>/d(theta_{0,0,1})
    grads = []
    for _ in range(N_GRAD_SAMPLES):
        xt = torch.tensor(rng.uniform(-1.0, 1.0, size=(N_QUBITS,)), dtype=torch.float64)
        wt = torch.tensor(rng.uniform(0.0, 2.0 * math.pi, size=(N_LAYERS, N_QUBITS, 3)), dtype=torch.float64, requires_grad=True)
        ft = torch.tensor(rng.uniform(0.5, math.pi, size=(N_LAYERS, N_QUBITS)), dtype=torch.float64)
        rt = torch.tensor(rng.uniform(0.0, 2.0 * math.pi, size=(N_QUBITS,)), dtype=torch.float64)
        out = grad_fn(xt, wt, ft, rt)
        out.backward()
        grads.append(float(wt.grad[0, 0, 1].item()))
    grad_var = float(np.var(grads))

    cnot_count = 0 if entanglement == "none" else N_QUBITS * N_LAYERS
    return {
        "Circuit Topology": name,
        "CNOT Gates": cnot_count,
        "Expressibility (KL vs Haar ↓)": round(kl_expr, 4),
        "Meyer-Wallach Q (Mean ↑)": round(float(np.mean(q_vals)), 4),
        "Meyer-Wallach Q (Std)": round(float(np.std(q_vals)), 4),
        "Mean Fidelity": round(float(np.mean(fidelities)), 5),
        "Grad Variance (Var dZ0/dθ)": round(grad_var, 5),
        "_p_pqc": p_pqc,
        "_p_haar": p_haar,
        "_edges": edges,
        "_fidelities": fidelities,
    }


def main():
    print("=" * 78)
    print("QUANTUM EXPRESSIBILITY (SIM ET AL. 2019) & MEYER-WALLACH ENTANGLEMENT")
    print("=" * 78)
    rng = np.random.default_rng(SEED)

    configs = [
        ("Fourier 0-CNOT (Separable)", "none", True, True),
        ("Fixed-Freq Ring (EnhancedVQC)", "ring", False, False),
        ("Fourier Ring (Stride-1)", "ring", True, True),
        ("Fourier Multi-Range (Strides 1-2-3)", "multi_range", True, True),
    ]

    results = []
    for name, ent, tfreq, fry in configs:
        print(f"[*] Analyzing: {name} ({N_PAIRS} state pairs, {N_GRAD_SAMPLES} grad samples)...")
        r = evaluate_ansatz(name, ent, tfreq, fry, rng)
        print(
            f"    -> KL Expr: {r['Expressibility (KL vs Haar ↓)']:.4f} | "
            f"Meyer-Wallach Q: {r['Meyer-Wallach Q (Mean ↑)']:.4f} ± {r['Meyer-Wallach Q (Std)']:.4f} | "
            f"Grad Var: {r['Grad Variance (Var dZ0/dθ)']:.5f}"
        )
        results.append(r)

    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    csv_path = TABLES_DIR / "quantum_expressibility_entanglement.csv"
    md_path = TABLES_DIR / "quantum_expressibility_entanglement.md"
    df.to_csv(csv_path, index=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Quantum Circuit Expressibility, Meyer-Wallach Entanglement & Gradient Variance\n\n")
        f.write(
            f"Evaluated on 8-qubit `default.qubit` ($N = 2^8 = 256$ Hilbert space, "
            f"{N_PAIRS} random state pairs / 1,000 states per ansatz, {N_BINS} fidelity bins).\n\n"
        )
        f.write(df.to_markdown(index=False))
        f.write("\n")

    # 300-DPI 2-Panel Publication Figure
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)

    # Panel A: Fidelity Distribution vs. Haar-Random (Zoomed on [0, 0.08] where 256-dim Haar mass lives)
    ax1 = axes[0]
    edges = results[0]["_edges"]
    centers = 0.5 * (edges[:-1] + edges[1:])
    p_haar = results[0]["_p_haar"]
    colors = ["#6B7280", "#F59E0B", "#10B981", "#3B82F6"]

    ax1.plot(centers, p_haar, "k--", linewidth=2.0, label="Haar-Random Ideal ($N=256$)", zorder=5)
    for r, col in zip(results, colors):
        ax1.plot(
            centers,
            r["_p_pqc"],
            linewidth=1.8,
            color=col,
            alpha=0.9,
            label=f"{r['Circuit Topology']} ($D_{{KL}}={r['Expressibility (KL vs Haar ↓)']:.3f}$)",
        )
    ax1.set_xlim(0.0, 0.08)
    ax1.set_xlabel("State Fidelity $F = |\\langle\\psi(\\theta)|\\psi(\\phi)\\rangle|^2$")
    ax1.set_ylabel("Probability Density (Binned)")
    ax1.set_title("(a) Fidelity Distribution vs. Haar-Random Measure")
    ax1.legend(fontsize=8.2, loc="upper right", frameon=True)

    # Panel B: Expressibility (KL ↓) vs. Meyer-Wallach Entanglement (Q ↑)
    ax2 = axes[1]
    labels = [r["Circuit Topology"].replace(" (", "\n(") for r in results]
    x_pos = np.arange(len(results))
    width = 0.36
    kl_vals = [r["Expressibility (KL vs Haar ↓)"] for r in results]
    q_means = [r["Meyer-Wallach Q (Mean ↑)"] for r in results]
    q_stds = [r["Meyer-Wallach Q (Std)"] for r in results]

    b1 = ax2.bar(x_pos - width / 2, q_means, width, yerr=q_stds, capsize=4, color="#10B981", label="Meyer-Wallach Entanglement $Q$ (↑)")
    ax2_r = ax2.twinx()
    b2 = ax2_r.bar(x_pos + width / 2, kl_vals, width, color="#3B82F6", alpha=0.85, label="Expressibility $D_{KL}$ vs. Haar (↓ better)")

    for bar, val in zip(b1, q_means):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065F46")
    for bar, val in zip(b2, kl_vals):
        ax2_r.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E40AF")

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Meyer-Wallach Entanglement $Q \\in [0, 1]$", color="#065F46")
    ax2.set_ylim(0, 1.15)
    ax2_r.set_ylabel("KL Divergence $D_{KL}(P_{PQC} \\| P_{Haar})$ (Lower = Better)", color="#1E40AF")
    ax2_r.set_ylim(0, max(kl_vals) * 1.22)
    ax2_r.grid(False)
    ax2.set_title("(b) Entangling Capability ($Q$) vs. Expressibility ($D_{KL}$)")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=8.2, loc="upper right", frameon=True)

    plt.tight_layout()
    fig_path = FIGURES_DIR / "fig_quantum_expressibility_entanglement.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[+] Saved table : {csv_path}")
    print(f"[+] Saved table : {md_path}")
    print(f"[+] Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
