import math
from pathlib import Path

import torch
import torch.nn as nn
import pennylane as qml


class VariationalQuantumClassifier(nn.Module):
    """
    Phase 1 baseline: 8-Qubit Variational Quantum Classifier (VQC) with a single
    Angle Embedding, parameterized rotation layers, circular CNOT entanglement,
    and a 2-qubit readout [<Z0>, <Z1>] scaled into binary logits.
    """
    def __init__(self, n_qubits: int = 8, n_layers: int = 3):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.num_classes = 2

        # 1. Define PennyLane Quantum Device (State-vector simulator)
        self.dev = qml.device("default.qubit", wires=n_qubits)

        # 2. Build the QNode
        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def quantum_circuit(inputs, weights):
            scaled_inputs = inputs * math.pi
            qml.AngleEmbedding(scaled_inputs, wires=range(n_qubits), rotation="Y")

            for l in range(n_layers):
                for i in range(n_qubits):
                    qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)

                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])

            return [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(1))]

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.vqc_layer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        self.scaling = nn.Parameter(torch.tensor([2.5]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q_out = self.vqc_layer(x)
        return q_out * self.scaling


class EnhancedVQC(nn.Module):
    """
    Phase 2: Enhanced 8-Qubit Variational Quantum Classifier.

    - Data re-uploading: the 8-dim input is re-embedded (Ry) before every variational layer.
    - Trainable Euler rotations (Rot) on every qubit, every layer.
    - Circular CNOT entanglement ring.
    - Full 8-qubit Pauli-Z readout [<Z0> ... <Z7>].
    - Calibrated classical readout: Linear(n_qubits, num_classes) with bias.

    Supports binary (num_classes=2) and 3-class (num_classes=3) classification.
    """
    def __init__(
        self,
        n_qubits: int = 8,
        n_layers: int = 3,
        num_classes: int = 2,
        angle_scale: float = math.pi,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.num_classes = num_classes
        self.angle_scale = float(angle_scale)
        self.dev = qml.device("default.qubit", wires=n_qubits)
        scale_factor = self.angle_scale

        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def enhanced_circuit(inputs, weights):
            scaled = inputs * scale_factor
            for l in range(n_layers):
                # 1. Data re-uploading
                qml.AngleEmbedding(scaled, wires=range(n_qubits), rotation="Y")
                # 2. Trainable Euler rotations
                for i in range(n_qubits):
                    qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
                # 3. Entanglement ring
                for i in range(n_qubits):
                    qml.CNOT(wires=[i, (i + 1) % n_qubits])
            # 4. Measure all qubits
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.vqc_layer = qml.qnn.TorchLayer(enhanced_circuit, weight_shapes)
        self.readout = nn.Linear(n_qubits, num_classes)

    def quantum_features(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the raw 8-qubit expectation values in [-1, 1], shape (B, n_qubits)."""
        return self.vqc_layer(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.readout(self.vqc_layer(x))


class FourierVQC(nn.Module):
    """
    Trainable-Frequency Data Re-Uploading VQC with Configurable Entanglement Topology.

    Addresses three physical limitations of fixed-angle nearest-neighbor VQCs:
      1. Trainable Fourier frequencies `freq_scales[l, i]` (init pi/2) allow continuous
         frequency spectrum learning Ry(freq_scales[l, i] * z_i) while avoiding
         cos(+pi) == cos(-pi) = -1 Bloch-pole folding.
      2. Configurable entanglement topology (`"none"`, `"ring"`, `"multi_range"`):
         - `"none"`: 0 CNOTs (separable product-state ablation baseline)
         - `"ring"`: stride-1 circular CNOT ring at every layer
         - `"multi_range"`: layer-dependent stride s = (l % (n_qubits - 1)) + 1
           for full-register entanglement in 3 layers with zero extra CNOT gates.
      3. Post-entanglement final Ry(final_ry[i]) rotation before Pauli-Z readout
         rotates final-layer phase/X correlations into the Z measurement basis.
    """

    VALID_ENTANGLEMENT = ("none", "ring", "multi_range")

    def __init__(
        self,
        n_qubits: int = 8,
        n_layers: int = 3,
        num_classes: int = 2,
        entanglement: str = "multi_range",
        init_freq_scale: float = math.pi / 2,
    ):
        super().__init__()
        if entanglement not in self.VALID_ENTANGLEMENT:
            raise ValueError(f"entanglement must be one of {self.VALID_ENTANGLEMENT}, got {entanglement}")

        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.num_classes = num_classes
        self.entanglement = entanglement
        self.init_freq_scale = float(init_freq_scale)
        self.dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(self.dev, interface="torch", diff_method="backprop")
        def fourier_circuit(inputs, weights, freq_scales, final_ry):
            for l in range(n_layers):
                scaled_l = inputs * freq_scales[l]
                qml.AngleEmbedding(scaled_l, wires=range(n_qubits), rotation="Y")

                for i in range(n_qubits):
                    qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)

                if entanglement == "ring":
                    for i in range(n_qubits):
                        qml.CNOT(wires=[i, (i + 1) % n_qubits])
                elif entanglement == "multi_range":
                    stride = (l % (n_qubits - 1)) + 1
                    for i in range(n_qubits):
                        qml.CNOT(wires=[i, (i + stride) % n_qubits])

            for i in range(n_qubits):
                qml.RY(final_ry[i], wires=i)

            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        weight_shapes = {
            "weights": (n_layers, n_qubits, 3),
            "freq_scales": (n_layers, n_qubits),
            "final_ry": (n_qubits,),
        }
        init_method = {
            "weights": lambda t: torch.nn.init.uniform_(t, 0.0, 2.0 * math.pi),
            "freq_scales": lambda t: torch.nn.init.constant_(t, self.init_freq_scale),
            "final_ry": lambda t: torch.nn.init.zeros_(t),
        }
        self.vqc_layer = qml.qnn.TorchLayer(fourier_circuit, weight_shapes, init_method=init_method)
        self.readout = nn.Linear(n_qubits, num_classes)

        # Build joint Born-probability QNode for exact entangled finite-shot sampling
        @qml.qnode(self.dev, interface="torch", diff_method=None)
        def probs_circuit(inputs, weights, freq_scales, final_ry):
            for l in range(n_layers):
                scaled_l = inputs * freq_scales[l]
                qml.AngleEmbedding(scaled_l, wires=range(n_qubits), rotation="Y")
                for i in range(n_qubits):
                    qml.Rot(weights[l, i, 0], weights[l, i, 1], weights[l, i, 2], wires=i)
                if entanglement == "ring":
                    for i in range(n_qubits):
                        qml.CNOT(wires=[i, (i + 1) % n_qubits])
                elif entanglement == "multi_range":
                    stride = (l % (n_qubits - 1)) + 1
                    for i in range(n_qubits):
                        qml.CNOT(wires=[i, (i + stride) % n_qubits])
            for i in range(n_qubits):
                qml.RY(final_ry[i], wires=i)
            return qml.probs(wires=range(n_qubits))

        self.probs_qnode = probs_circuit

    def quantum_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.vqc_layer(x)

    def born_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """Returns exact 2^n_qubits computational-basis Born probabilities, shape (B, 256)."""
        return self.probs_qnode(
            x,
            self.vqc_layer.weights,
            self.vqc_layer.freq_scales,
            self.vqc_layer.final_ry,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.readout(self.vqc_layer(x))


def build_vqc(
    n_qubits: int = 8,
    n_layers: int = 3,
    variant: str = "baseline",
    num_classes: int = 2,
    angle_scale: float = math.pi,
    entanglement: str = "multi_range",
) -> nn.Module:
    """
    Returns a PyTorch-compatible Variational Quantum Classifier.

    variant="baseline" -> Phase 1 VQC (binary only, compatible with Phase 1 checkpoints).
    variant="enhanced" -> Phase 2 EnhancedVQC (fixed-frequency re-uploading).
    variant="fourier"  -> Phase 2+ FourierVQC (trainable Fourier re-uploading + configurable entanglement).
    """
    if variant == "baseline":
        if num_classes != 2:
            raise ValueError("The baseline VQC only supports num_classes=2. Use variant='enhanced' or 'fourier'.")
        return VariationalQuantumClassifier(n_qubits=n_qubits, n_layers=n_layers)
    if variant == "enhanced":
        return EnhancedVQC(
            n_qubits=n_qubits,
            n_layers=n_layers,
            num_classes=num_classes,
            angle_scale=angle_scale,
        )
    if variant == "fourier":
        return FourierVQC(
            n_qubits=n_qubits,
            n_layers=n_layers,
            num_classes=num_classes,
            entanglement=entanglement,
            init_freq_scale=angle_scale if angle_scale != math.pi else math.pi / 2,
        )
    raise ValueError(f"Unknown VQC variant: {variant}")


def load_vqc_from_checkpoint(path: Path, map_location: str = "cpu") -> nn.Module:
    """
    Builds the correct VQC variant from checkpoint metadata and loads its weights.
    Phase 1 checkpoints carry no metadata and are loaded as the baseline variant.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = build_vqc(
        n_qubits=ckpt.get("n_qubits", 8),
        n_layers=ckpt.get("n_layers", 3),
        variant=ckpt.get("variant", "baseline"),
        num_classes=ckpt.get("num_classes", 2),
        angle_scale=ckpt.get("angle_scale", math.pi),
        entanglement=ckpt.get("entanglement", "multi_range"),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    dummy_input = torch.randn(4, 8).clamp(-1.0, 1.0)
    for variant, n_cls in [("baseline", 2), ("enhanced", 2), ("enhanced", 3)]:
        vqc = build_vqc(n_qubits=8, n_layers=3, variant=variant, num_classes=n_cls)
        out = vqc(dummy_input)
        print(f"{variant:<9} | classes={n_cls} | output={tuple(out.shape)} | params={count_trainable_parameters(vqc)}")
    print("VQC build test PASSED!")
