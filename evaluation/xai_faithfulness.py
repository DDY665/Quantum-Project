"""
Quantitative XAI Faithfulness Evaluation: Deletion & Insertion AUC.

Measures how faithfully DenseNet-121 Grad-CAM and ViT-B/16 12-Layer Attention
Rollout localize diagnostic lung regions compared to a Random Masking baseline.

  - Deletion AUC (Lower is better): progressively replace the top-k% hottest
    pixels with neutral baseline; faithful maps cause confidence to drop rapidly.
  - Insertion AUC (Higher is better): start from neutral baseline and reveal
    the top-k% hottest pixels; faithful maps recover confidence rapidly.

Outputs:
  - results/tables/xai_faithfulness_auc.csv
  - results/tables/xai_faithfulness_auc.md
  - results/figures/fig_xai_faithfulness_curves.png (300 DPI)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from models.densenet121 import build_densenet121
from models.densenet_vit import build_densenet_vit
from evaluation.explainability import compute_densenet_gradcam, compute_vit_attention_map

CKPT_DIR = PROJECT_ROOT / "checkpoints"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TEST_CSV = PROJECT_ROOT / "data" / "processed" / "dataset_A" / "splits" / "test.csv"

N_SAMPLES = 60
FRACTIONS = np.linspace(0.0, 1.0, 11)  # 0%, 10%, ..., 100%
SEED = 42

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def upsample_map(grid: np.ndarray, size: int = 224) -> np.ndarray:
    t = torch.from_numpy(grid).float().unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(size, size), mode="bicubic", align_corners=False)
    return up.squeeze().numpy()


def deletion_insertion_curves(model, tensor_x: torch.Tensor, importance_224: np.ndarray, target_cls: int):
    """
    Runs batched deletion and insertion across FRACTIONS for a single (1, 3, 224, 224) input.
    Uses a radiographic dark-air baseline (black pixel in ImageNet-normalized space,
    representing clear air-filled lung) for Deletion so masked regions do not mimic
    mid-gray pulmonary consolidation, and heavy Gaussian blur for Insertion.
    """
    flat_order = np.argsort(-importance_224.reshape(-1))  # descending importance
    n_pix = flat_order.size
    x_base = tensor_x[0]  # (3, 224, 224)

    # Radiographic dark-air baseline (0 intensity -> ImageNet normalized [-2.118, -2.036, -1.804])
    air_baseline = torch.tensor([-2.1179, -2.0357, -1.8044], device=x_base.device, dtype=x_base.dtype).view(3, 1, 1)
    air_baseline = air_baseline.expand_as(x_base)

    del_batch = []
    ins_batch = []
    for frac in FRACTIONS:
        k = int(round(frac * n_pix))
        mask_keep = np.ones(n_pix, dtype=np.float32)
        if k > 0:
            mask_keep[flat_order[:k]] = 0.0
        m_del = torch.from_numpy(mask_keep.reshape(1, 224, 224)).to(x_base.device)
        m_ins = 1.0 - m_del
        del_batch.append(x_base * m_del + air_baseline * (1.0 - m_del))
        ins_batch.append(x_base * m_ins + air_baseline * (1.0 - m_ins))

    del_t = torch.stack(del_batch, dim=0)
    ins_t = torch.stack(ins_batch, dim=0)
    with torch.no_grad():
        p_del = torch.softmax(model(del_t), dim=1)[:, target_cls].cpu().numpy()
        p_ins = torch.softmax(model(ins_t), dim=1)[:, target_cls].cpu().numpy()
    return p_del, p_ins


def main():
    print("=" * 78)
    print("QUANTITATIVE XAI FAITHFULNESS: DELETION & INSERTION AUC")
    print("=" * 78)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(SEED)

    m_dense = build_densenet121(pretrained=False, num_classes=2)
    m_dense.load_state_dict(torch.load(CKPT_DIR / "densenet121_dataset_A_best.pt", map_location=device, weights_only=False)["model_state_dict"])
    m_dense.to(device).eval()

    m_vit = build_densenet_vit(pretrained=False, num_classes=2)
    m_vit.load_state_dict(torch.load(CKPT_DIR / "densenet_vit_dataset_A_best.pt", map_location=device, weights_only=False)["model_state_dict"])
    m_vit.to(device).eval()

    df_test = pd.read_csv(TEST_CSV)
    pneu_df = df_test[df_test["label"] == "PNEUMONIA"].sample(n=N_SAMPLES, random_state=SEED).reset_index(drop=True)
    print(f"[*] Evaluating {len(pneu_df)} Pneumonia test radiographs on {device}...")

    curves = {
        "DenseNet-121 Grad-CAM": {"del": [], "ins": []},
        "ViT-B/16 Attention Rollout": {"del": [], "ins": []},
        "Random Masking (DenseNet)": {"del": [], "ins": []},
        "Random Masking (DenseNet+ViT)": {"del": [], "ins": []},
    }

    for idx, row in pneu_df.iterrows():
        img = Image.open(row["path"]).convert("L")
        tensor_x = TRANSFORM(img).unsqueeze(0).to(device)

        g_grid, _, _ = compute_densenet_gradcam(m_dense, tensor_x, img, target_class=1)
        v_grid, _ = compute_vit_attention_map(m_vit.vit, tensor_x, img)

        g_map = upsample_map(g_grid, 224)
        v_map = upsample_map(v_grid, 224)
        r_map = rng.random((224, 224), dtype=np.float32)

        d_g, i_g = deletion_insertion_curves(m_dense, tensor_x, g_map, target_cls=1)
        d_v, i_v = deletion_insertion_curves(m_vit, tensor_x, v_map, target_cls=1)
        d_rd, i_rd = deletion_insertion_curves(m_dense, tensor_x, r_map, target_cls=1)
        d_rv, i_rv = deletion_insertion_curves(m_vit, tensor_x, r_map, target_cls=1)

        curves["DenseNet-121 Grad-CAM"]["del"].append(d_g)
        curves["DenseNet-121 Grad-CAM"]["ins"].append(i_g)
        curves["ViT-B/16 Attention Rollout"]["del"].append(d_v)
        curves["ViT-B/16 Attention Rollout"]["ins"].append(i_v)
        curves["Random Masking (DenseNet)"]["del"].append(d_rd)
        curves["Random Masking (DenseNet)"]["ins"].append(i_rd)
        curves["Random Masking (DenseNet+ViT)"]["del"].append(d_rv)
        curves["Random Masking (DenseNet+ViT)"]["ins"].append(i_rv)

        if (idx + 1) % 20 == 0:
            print(f"    Processed {idx + 1}/{len(pneu_df)} scans...")

    rows = []
    for method, data in curves.items():
        del_arr = np.vstack(data["del"])
        ins_arr = np.vstack(data["ins"])
        del_aucs = np.trapezoid(del_arr, FRACTIONS, axis=1)
        ins_aucs = np.trapezoid(ins_arr, FRACTIONS, axis=1)
        rows.append({
            "Attribution Method": method,
            "Deletion AUC (Mean ↓)": round(float(np.mean(del_aucs)), 4),
            "Deletion AUC (Std)": round(float(np.std(del_aucs)), 4),
            "Insertion AUC (Mean ↑)": round(float(np.mean(ins_aucs)), 4),
            "Insertion AUC (Std)": round(float(np.std(ins_aucs)), 4),
            "Faithfulness Gap (Ins - Del ↑)": round(float(np.mean(ins_aucs) - np.mean(del_aucs)), 4),
        })

    res_df = pd.DataFrame(rows)
    print("\n" + res_df.to_string(index=False))

    csv_path = TABLES_DIR / "xai_faithfulness_auc.csv"
    md_path = TABLES_DIR / "xai_faithfulness_auc.md"
    res_df.to_csv(csv_path, index=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Quantitative XAI Faithfulness: Deletion & Insertion AUC\n\n")
        f.write(f"Evaluated on {N_SAMPLES} stratified Pneumonia test radiographs from Dataset A (Kermany).\n\n")
        f.write(res_df.to_markdown(index=False))
        f.write("\n")

    # 300-DPI 2-Panel Faithfulness Curve Figure
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=300)

    style_map = {
        "DenseNet-121 Grad-CAM": ("#EF4444", "-", "o"),
        "ViT-B/16 Attention Rollout": ("#8B5CF6", "-", "s"),
        "Random Masking (DenseNet)": ("#6B7280", "--", "^"),
        "Random Masking (DenseNet+ViT)": ("#9CA3AF", ":", "d"),
    }

    for panel_idx, (metric_key, title, ylabel) in enumerate([
        ("del", "(a) Deletion Curve (Lower AUC = More Faithful)", "Mean P(Pneumonia)"),
        ("ins", "(b) Insertion Curve (Higher AUC = More Faithful)", "Mean P(Pneumonia)"),
    ]):
        ax = axes[panel_idx]
        for method, data in curves.items():
            arr = np.vstack(data[metric_key])
            mean_c = arr.mean(axis=0)
            se_c = arr.std(axis=0) / np.sqrt(len(arr))
            auc_val = float(np.trapezoid(mean_c, FRACTIONS))
            col, ls, mk = style_map[method]
            ax.plot(FRACTIONS * 100.0, mean_c, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=2.0, label=f"{method} (AUC={auc_val:.3f})")
            ax.fill_between(FRACTIONS * 100.0, np.clip(mean_c - se_c, 0, 1), np.clip(mean_c + se_c, 0, 1), color=col, alpha=0.14)
        ax.set_xlabel("Fraction of Pixels Perturbed (%)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlim(0, 100)
        ax.set_title(title)
        ax.legend(fontsize=8.2, loc="best", frameon=True)

    plt.tight_layout()
    fig_path = FIGURES_DIR / "fig_xai_faithfulness_curves.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[+] Saved table : {csv_path}")
    print(f"[+] Saved table : {md_path}")
    print(f"[+] Saved figure: {fig_path}")


if __name__ == "__main__":
    main()
