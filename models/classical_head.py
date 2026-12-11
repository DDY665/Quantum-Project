import torch
import torch.nn as nn


class ParamMatchedClassicalHead(nn.Module):
    """
    Parameter-matched classical MLP head operating on the 8-dimensional
    compressed bottleneck vector.

    For input_dim=8, hidden_dim=8, num_classes=2:
      Linear(8, 8): 8 * 8 + 8 = 72 params
      Linear(8, 2): 8 * 2 + 2 = 18 params
      Total = 90 trainable parameters — an exact 1:1 parameter match with
      EnhancedVQC(n_qubits=8, n_layers=3, num_classes=2) (72 quantum + 18 readout = 90).

    For num_classes=3 with hidden_dim=8:
      Linear(8, 8): 72 params + Linear(8, 3): 27 params = 99 params —
      also an exact 1:1 match with 3-class EnhancedVQC (72 + 27 = 99).
    """

    def __init__(self, input_dim: int = 8, hidden_dim: int = 8, num_classes: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for c in (2, 3):
        m = ParamMatchedClassicalHead(input_dim=8, hidden_dim=8, num_classes=c)
        out = m(torch.randn(4, 8))
        print(f"classes={c} | output={tuple(out.shape)} | params={count_trainable_parameters(m)}")
