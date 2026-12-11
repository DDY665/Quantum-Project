"""
Phase 2 - Step 4: NISQ Hardware Noise Simulation & Zero-Noise Extrapolation (ZNE).

Evaluates trained 8-qubit EnhancedVQC checkpoints on PennyLane's `default.mixed`
density-matrix simulator across realistic NISQ noise channels:
  1. Depolarizing noise
  2. Bit-flip noise
  3. Amplitude-damping noise

Applies Richardson Zero-Noise Extrapolation (scale factors c in {1.0, 2.0})
on the 8-qubit Pauli-Z expectation vector before the calibrated Linear(8, 2)
readout head to quantify error-mitigated accuracy and ROC-AUC recovery.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import pennylane as qml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))


NOISE_CHANNELS = {
    "depolarizing": qml.DepolarizingChannel,
    "bit_flip": qml.BitFlip,
    "amplitude_damping": qml.AmplitudeDamping,
}

MAX_CHANNEL_PROB = {
    "depolarizing": 0.74,
    "bit_flip": 0.49,
    "amplitude_damping": 0.99,
}


def build_noisy_qnode(n_qubits: int, n_layers: int, channel_name: str, noise_p: float):
    dev = qml.device("default.mixed", wires=n_qubits)
    channel_cls = NOISE_CHANNELS[channel_name]
    p_eff = float(min(max(noise_p, 0.0), MAX_CHANNEL_PROB[channel_name]))

    @qml.qnode(dev, interface="torch", diff_method=None)
    def noisy_circuit(inputs, weights):
        scaled = inputs * math.pi
        for l in range(n_layers):
            qml.AngleEmbedding(scaled, wires=range(n_qubits), rotation="Y")
            for i in range(n_qubits):
                qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
            for i in range(n_qubits):
                qml.CNOT(wires=[i, (i + 1) % n_qubits])
            if p_eff > 0.0:
                for i in range(n_qubits):
                    channel_cls(p_eff, wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return noisy_circuit


def evaluate_expectations(qnode, features: torch.Tensor, weights: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    """Evaluates 8-qubit Pauli-Z expectations (N, 8) using batched density-matrix simulation."""
    outs = []
    with torch.no_grad():
        # Test whether this channel supports broadcasted batch execution
        try:
            probe = qnode(features[:2], weights)
            probe_t = torch.stack(probe, dim=-1).float()
            batched_ok = probe_t.shape == (2, weights.shape[1])
        except Exception:
            batched_ok = False

        if batched_ok:
            for start in range(0, len(features), batch_size):
                chunk = features[start:start + batch_size]
                res = qnode(chunk, weights)
                outs.append(torch.stack(res, dim=-1).float())
        else:
            for i in range(len(features)):
                res = qnode(features[i], weights)
                outs.append(torch.stack(res, dim=-1).float().unsqueeze(0))
    return torch.cat(outs, dim=0)


def logits_to_metrics(expvals: torch.Tensor, readout_weight: torch.Tensor, readout_bias: torch.Tensor, y_true: np.ndarray) -> dict:
    with torch.no_grad():
        logits = expvals @ readout_weight.T + readout_bias
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        preds = logits.argmax(dim=1).numpy()
    return {
        "accuracy": float(accuracy_score(y_true, preds) * 100.0),
        "f1_weighted": float(f1_score(y_true, preds, average="weighted", zero_division=0) * 100.0),
        "roc_auc": float(roc_auc_score(y_true, probs) * 100.0),
    }


def run_nisq_noise_benchmark(
    dataset_name: str = "dataset_A",
    noise_levels: list[float] | None = None,
    max_samples: int | None = 256,
) -> pd.DataFrame:
    if noise_levels is None:
        noise_levels = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]

    print("=" * 75)
    print(f"PHASE 2 | NISQ NOISE SIMULATION & ZNE MITIGATION ({dataset_name.upper()})")
    print("=" * 75)

    ckpt_path = PROJECT_ROOT / "checkpoints" / f"vqc_enhanced_{dataset_name}_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Enhanced VQC checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    n_qubits = ckpt.get("n_qubits", 8)
    n_layers = ckpt.get("n_layers", 3)
    sd = ckpt["model_state_dict"]
    weights = sd["vqc_layer.weights"].float()
    r_weight = sd["readout.weight"].float()
    r_bias = sd["readout.bias"].float()

    test_data = torch.load(
        PROJECT_ROOT / "data" / "cached_features" / f"{dataset_name}_test_features.pt",
        map_location="cpu",
        weights_only=False,
    )
    features = test_data["features"].float()
    labels = test_data["labels"].numpy()

    if max_samples is not None and max_samples < len(features):
        rng = np.random.default_rng(42)
        idx0 = rng.choice(np.where(labels == 0)[0], size=max_samples // 3, replace=False)
        idx1 = rng.choice(np.where(labels == 1)[0], size=max_samples - len(idx0), replace=False)
        idx = np.sort(np.concatenate([idx0, idx1]))
        features = features[idx]
        labels = labels[idx]

    print(f"Evaluating {len(features)} test radiographs across 3 noise channels x {len(noise_levels)} noise levels...")

    # Pre-compute ideal noiseless expectation values once (p = 0)
    qnode_ideal = build_noisy_qnode(n_qubits, n_layers, "depolarizing", 0.0)
    exp_ideal = evaluate_expectations(qnode_ideal, features, weights)
    ideal_metrics = logits_to_metrics(exp_ideal, r_weight, r_bias, labels)
    print(f"Ideal Noiseless (p=0.000) -> Acc: {ideal_metrics['accuracy']:.2f}% | ROC-AUC: {ideal_metrics['roc_auc']:.2f}%")

    rows = []
    for ch_name in ("depolarizing", "bit_flip", "amplitude_damping"):
        print(f"\n--- Channel: {ch_name} ---")
        for p in noise_levels:
            if p == 0.0:
                unmit = ideal_metrics
                zne_m = ideal_metrics
            else:
                q_1 = build_noisy_qnode(n_qubits, n_layers, ch_name, p)
                q_2 = build_noisy_qnode(n_qubits, n_layers, ch_name, 2.0 * p)

                e1 = evaluate_expectations(q_1, features, weights, batch_size=64)
                e2 = evaluate_expectations(q_2, features, weights, batch_size=64)

                # First-order Richardson Zero-Noise Extrapolation (scale factors c = 1, 2)
                e_zne = (2.0 * e1 - e2).clamp(-1.0, 1.0)

                unmit = logits_to_metrics(e1, r_weight, r_bias, labels)
                zne_m = logits_to_metrics(e_zne, r_weight, r_bias, labels)

            row = {
                "dataset": dataset_name,
                "noise_channel": ch_name,
                "noise_probability": p,
                "unmitigated_accuracy": round(unmit["accuracy"], 2),
                "zne_accuracy": round(zne_m["accuracy"], 2),
                "accuracy_gain_zne": round(zne_m["accuracy"] - unmit["accuracy"], 2),
                "unmitigated_f1": round(unmit["f1_weighted"], 2),
                "zne_f1": round(zne_m["f1_weighted"], 2),
                "unmitigated_roc_auc": round(unmit["roc_auc"], 2),
                "zne_roc_auc": round(zne_m["roc_auc"], 2),
                "roc_auc_gain_zne": round(zne_m["roc_auc"] - unmit["roc_auc"], 2),
            }
            rows.append(row)
            print(
                f"  p={p:5.3f} | Unmit Acc: {row['unmitigated_accuracy']:6.2f}% -> ZNE Acc: {row['zne_accuracy']:6.2f}% "
                f"({row['accuracy_gain_zne']:+5.2f}%) | Unmit AUC: {row['unmitigated_roc_auc']:6.2f}% -> ZNE AUC: {row['zne_roc_auc']:6.2f}%"
            )

    df = pd.DataFrame(rows)
    tbl_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir = PROJECT_ROOT / "results" / "figures"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    csv_path = tbl_dir / f"nisq_noise_zne_{dataset_name}.csv"
    json_path = tbl_dir / f"nisq_noise_zne_{dataset_name}.json"
    df.to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=4)

    # Plot publication-ready 2-panel NISQ figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5))
    palette = {
        "depolarizing": ("#EF4444", "Depolarizing"),
        "bit_flip": ("#3B82F6", "Bit-Flip"),
        "amplitude_damping": ("#10B981", "Amplitude Damping"),
    }
    for ch_name, (color, label) in palette.items():
        sub = df[df["noise_channel"] == ch_name]
        ax1.plot(sub["noise_probability"], sub["unmitigated_accuracy"], "--o", color=color, alpha=0.65, label=f"{label} (Noisy)")
        ax1.plot(sub["noise_probability"], sub["zne_accuracy"], "-s", color=color, lw=2.2, label=f"{label} (+ZNE)")

        ax2.plot(sub["noise_probability"], sub["unmitigated_roc_auc"], "--o", color=color, alpha=0.65, label=f"{label} (Noisy)")
        ax2.plot(sub["noise_probability"], sub["zne_roc_auc"], "-s", color=color, lw=2.2, label=f"{label} (+ZNE)")

    ax1.set_title(f"Test Accuracy vs. NISQ Gate Noise ({dataset_name})", fontweight="bold")
    ax1.set_xlabel("Per-Layer Gate Noise Probability (p)", fontweight="bold")
    ax1.set_ylabel("Test Accuracy (%)", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5, loc="lower left")

    ax2.set_title(f"ROC-AUC vs. NISQ Gate Noise ({dataset_name})", fontweight="bold")
    ax2.set_xlabel("Per-Layer Gate Noise Probability (p)", fontweight="bold")
    ax2.set_ylabel("ROC-AUC (%)", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="lower left")

    plt.suptitle("8-Qubit Enhanced VQC: NISQ Noise Resilience & Zero-Noise Extrapolation (ZNE)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    fig_path = fig_dir / f"nisq_noise_zne_{dataset_name}.png"
    plt.savefig(fig_path, dpi=250, bbox_inches="tight")
    plt.close()
    print(f"\n[+] Saved NISQ tables & figure: {fig_path}")
    return df


if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else "dataset_A"
    run_nisq_noise_benchmark(ds)
