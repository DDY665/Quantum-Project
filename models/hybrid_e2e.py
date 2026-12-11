from pathlib import Path
import torch
import torch.nn as nn

from .compressed_model import build_compressed_model
from .vqc import build_vqc


class HybridQuantumClassicalModel(nn.Module):
    """
    Phase 2 End-to-End Hybrid Quantum-Classical Architecture:
      DenseNet-121 (1024d) + ViT-B/16 (768d)
        -> FeatureCompressor (1792 -> 128 -> 8, Tanh in [-1, 1])
        -> EnhancedVQC (8-qubit data re-uploading circuit + Linear(8, C) readout)

    Supports selective backbone unfreezing so quantum gradients backpropagate
    end-to-end into the classical feature compressor and top vision blocks
    while fitting comfortably within 8 GB GPU VRAM.
    """

    def __init__(
        self,
        num_classes: int = 2,
        n_qubits: int = 8,
        n_layers: int = 3,
        hidden_dim: int = 128,
        dropout_rate: float = 0.2,
        pretrained_backbone: bool = False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        classical_trunk = build_compressed_model(
            output_dim=n_qubits,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            pretrained=pretrained_backbone,
            dropout_rate=dropout_rate,
            use_tanh_scaling=True,
        )
        self.densenet = classical_trunk.densenet
        self.vit = classical_trunk.vit
        self.compressor = classical_trunk.compressor
        self.vqc = build_vqc(
            n_qubits=n_qubits,
            n_layers=n_layers,
            variant="enhanced",
            num_classes=num_classes,
        )

    def configure_finetuning(self, unfreeze_top_vision_blocks: bool = True) -> None:
        """
        Freezes early vision layers and unfreezes:
          - Top DenseNet-121 block (features.denseblock4 + features.norm5)
          - Top ViT-B/16 encoder block (encoder.layers.encoder_layer_11 + encoder.ln)
          - Entire MLP FeatureCompressor (1792 -> 128 -> 8)
          - Entire 8-Qubit EnhancedVQC
        """
        for p in self.densenet.parameters():
            p.requires_grad = False
        for p in self.vit.parameters():
            p.requires_grad = False

        if unfreeze_top_vision_blocks:
            for name, p in self.densenet.features.named_parameters():
                if name.startswith("denseblock4") or name.startswith("norm5"):
                    p.requires_grad = True
            for name, p in self.vit.encoder.named_parameters():
                if name.startswith("layers.encoder_layer_11") or name.startswith("ln"):
                    p.requires_grad = True

        for p in self.compressor.parameters():
            p.requires_grad = True
        for p in self.vqc.parameters():
            p.requires_grad = True

    def warm_start(
        self,
        compression_ckpt_path: Path | None = None,
        vqc_ckpt_path: Path | None = None,
    ) -> None:
        """Loads pre-trained classical trunk and EnhancedVQC weights if provided."""
        if compression_ckpt_path is not None and compression_ckpt_path.exists():
            ckpt = torch.load(compression_ckpt_path, map_location="cpu", weights_only=False)
            state = ckpt["model_state_dict"]
            densenet_sd = {k[len("densenet."):]: v for k, v in state.items() if k.startswith("densenet.")}
            vit_sd = {k[len("vit."):]: v for k, v in state.items() if k.startswith("vit.")}
            comp_sd = {k[len("compressor."):]: v for k, v in state.items() if k.startswith("compressor.")}
            self.densenet.load_state_dict(densenet_sd, strict=True)
            self.vit.load_state_dict(vit_sd, strict=True)
            self.compressor.load_state_dict(comp_sd, strict=True)

        if vqc_ckpt_path is not None and vqc_ckpt_path.exists():
            v_ckpt = torch.load(vqc_ckpt_path, map_location="cpu", weights_only=False)
            v_state = v_ckpt["model_state_dict"]
            if self.vqc.readout.out_features == v_ckpt.get("num_classes", 2):
                self.vqc.load_state_dict(v_state, strict=True)
            else:
                filtered = {k: v for k, v in v_state.items() if not k.startswith("readout.")}
                self.vqc.load_state_dict(filtered, strict=False)

    def to(self, *args, **kwargs):
        """Moves classical vision & compression modules to target device while keeping PennyLane VQC on CPU."""
        self.densenet.to(*args, **kwargs)
        self.vit.to(*args, **kwargs)
        self.compressor.to(*args, **kwargs)
        self.vqc.to("cpu")
        return self

    def cuda(self, device=None):
        self.densenet.cuda(device)
        self.vit.cuda(device)
        self.compressor.cuda(device)
        self.vqc.to("cpu")
        return self

    def extract_latent(self, x: torch.Tensor) -> torch.Tensor:
        f_local = self.densenet(x)
        f_global = self.vit(x)
        fused = torch.cat([f_local, f_global], dim=1)
        return self.compressor(fused)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_8d = self.extract_latent(x).float()
        # PennyLane default.qubit executes on CPU while preserving PyTorch autograd back to GPU
        z_cpu = z_8d.cpu()
        logits_cpu = self.vqc(z_cpu)
        return logits_cpu.to(device=x.device, dtype=torch.float32)
