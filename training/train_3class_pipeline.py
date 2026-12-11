"""
Phase 2 - Step 3: Complete 4-Stage 3-Class Clinical Classification Pipeline
(NORMAL vs. BACTERIAL_PNEUMONIA vs. VIRAL_PNEUMONIA on Dataset A).

Stages trained & evaluated on identical splits (8,198 / 1,757 / 1,757):
  1. DenseNet-121 (1,024-dim -> 3)
  2. DenseNet-121 + ViT-B/16 (1,792-dim -> 3)
  3. Classical 8-Dim Compression Bottleneck (1,792 -> 128 -> 8 -> 3) + 8D feature caching
  4. 99-Param Classical Head (8 -> 8 -> 3) [parameter-matched baseline]
  5. 8-Qubit EnhancedVQC (8 qubits, 3 layers, data re-uploading -> 3) [99 params]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from preprocessing.dataloaders_3class import create_3class_dataloaders
from models.densenet121 import build_densenet121
from models.densenet_vit import build_densenet_vit
from models.compressed_model import build_compressed_model
from models.classical_head import ParamMatchedClassicalHead
from models.vqc import build_vqc, count_trainable_parameters
from evaluation.metrics_multiclass import compute_multiclass_metrics, save_multiclass_artifacts


def _eval_vision(model: nn.Module, loader, device: torch.device, use_amp: bool):
    model.eval()
    preds, probs, labels = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
            p = torch.softmax(logits.float(), dim=1)
            preds.append(logits.argmax(dim=1).cpu())
            probs.append(p.cpu())
            labels.append(y.cpu())
    return torch.cat(preds).numpy(), torch.cat(probs).numpy(), torch.cat(labels).numpy()


def _train_vision_stage(
    model: nn.Module,
    param_groups: list,
    train_loader,
    val_loader,
    test_loader,
    class_weights: torch.Tensor,
    experiment_name: str,
    epochs: int,
    device: torch.device,
) -> dict:
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.to(device)

    optimizer = AdamW(param_groups)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / f"{experiment_name}_best.pt"
    best_score = -1.0

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_trainable:,}")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total = 0.0, 0
        pbar = tqdm(train_loader, desc=f"{experiment_name} Ep {epoch}/{epochs}", leave=False)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(y)
            total += len(y)
        scheduler.step()

        v_pred, _, v_true = _eval_vision(model, val_loader, device, use_amp)
        val_acc = float((v_pred == v_true).mean())
        val_bal = float(balanced_accuracy_score(v_true, v_pred))
        flag = ""
        if val_bal > best_score:
            best_score = val_bal
            torch.save(
                {
                    "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "epoch": epoch,
                    "val_accuracy": val_acc,
                    "val_balanced_accuracy": val_bal,
                    "num_classes": 3,
                },
                best_ckpt,
            )
            flag = "  [*] best -> saved"
        print(f"Epoch {epoch:2d}/{epochs} | Loss {total_loss / total:.4f} | Val Acc {val_acc:.4f} | Val BalAcc {val_bal:.4f}{flag}")

    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    y_pred, y_prob, y_true = _eval_vision(model, test_loader, device, use_amp)
    metrics = compute_multiclass_metrics(y_true, y_pred, y_prob, num_classes=3)
    save_multiclass_artifacts(
        metrics,
        y_true,
        y_prob,
        experiment_name,
        PROJECT_ROOT / "results",
        extra_meta={"best_epoch": ckpt["epoch"], "trainable_params": n_trainable},
    )
    print(
        f"[+] {experiment_name} TEST -> Acc: {metrics['accuracy']*100:.2f}% | "
        f"BalAcc: {metrics['balanced_accuracy']*100:.2f}% | "
        f"Macro F1: {metrics['f1_macro']*100:.2f}% | Macro AUC: {metrics['roc_auc_macro']*100:.2f}%\n"
    )
    return metrics


def _cache_3class_8d_features(comp_model: nn.Module, device: torch.device) -> Path:
    use_amp = device.type == "cuda"
    comp_model.to(device).eval()

    # Load deterministic unaugmented splits (shuffle=False for train too when caching)
    from preprocessing.dataloaders_3class import SPLITS_DIR_3CLASS, Pneumonia3ClassDataset
    from preprocessing.create_dataloaders import EVAL_TRANSFORM

    cache_dir = PROJECT_ROOT / "data" / "cached_features"
    cache_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for split in ("train", "val", "test"):
            df = pd.read_csv(SPLITS_DIR_3CLASS / f"{split}.csv")
            loader = DataLoader(
                Pneumonia3ClassDataset(df, transform=EVAL_TRANSFORM),
                batch_size=32,
                shuffle=False,
                num_workers=0,
                pin_memory=torch.cuda.is_available(),
            )
            feats, labs = [], []
            for x, y in tqdm(loader, desc=f"Caching 3-class {split}", leave=False):
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    z = comp_model.extract_features(x)
                feats.append(z.float().cpu())
                labs.append(y.long().cpu())
            out_path = cache_dir / f"dataset_A_3class_{split}_features.pt"
            all_f = torch.cat(feats, dim=0)
            all_y = torch.cat(labs, dim=0)
            torch.save({"features": all_f, "labels": all_y}, out_path)
            print(f"[*] Cached {out_path.name} | shape={tuple(all_f.shape)}")
    return cache_dir


def _train_cached_3class_head(
    model: nn.Module,
    cache_dir: Path,
    class_weights: torch.Tensor,
    experiment_name: str,
    epochs: int = 20,
    lr: float = 0.03,
    batch_size: int = 64,
    ckpt_extra: dict | None = None,
) -> dict:
    train_d = torch.load(cache_dir / "dataset_A_3class_train_features.pt", map_location="cpu", weights_only=False)
    val_d = torch.load(cache_dir / "dataset_A_3class_val_features.pt", map_location="cpu", weights_only=False)
    test_d = torch.load(cache_dir / "dataset_A_3class_test_features.pt", map_location="cpu", weights_only=False)

    gen = torch.Generator().manual_seed(42)
    train_loader = DataLoader(TensorDataset(train_d["features"], train_d["labels"]), batch_size=batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(TensorDataset(val_d["features"], val_d["labels"]), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(test_d["features"], test_d["labels"]), batch_size=batch_size, shuffle=False)

    n_params = count_trainable_parameters(model)
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_ckpt = PROJECT_ROOT / "checkpoints" / f"{experiment_name}_best.pt"
    best_score = -1.0

    def _pred(ldr):
        model.eval()
        ps, pr, ls = [], [], []
        with torch.no_grad():
            for xb, yb in ldr:
                lg = model(xb)
                ps.append(lg.argmax(dim=1))
                pr.append(torch.softmax(lg, dim=1))
                ls.append(yb)
        return torch.cat(ps).numpy(), torch.cat(pr).numpy(), torch.cat(ls).numpy()

    for epoch in range(1, epochs + 1):
        model.train()
        tot_loss, tot = 0.0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            tot_loss += loss.item() * len(yb)
            tot += len(yb)
        scheduler.step()

        vp, _, vt = _pred(val_loader)
        v_acc = float((vp == vt).mean())
        v_bal = float(balanced_accuracy_score(vt, vp))
        flag = ""
        if v_bal > best_score:
            best_score = v_bal
            payload = {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_accuracy": v_acc,
                "val_balanced_accuracy": v_bal,
                "num_classes": 3,
                "trainable_params": n_params,
            }
            if ckpt_extra:
                payload.update(ckpt_extra)
            torch.save(payload, best_ckpt)
            flag = "  [*] best -> saved"
        print(f"Epoch {epoch:2d}/{epochs} | Loss {tot_loss / tot:.4f} | Val Acc {v_acc:.4f} | Val BalAcc {v_bal:.4f}{flag}")

    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    yp, ypr, yt = _pred(test_loader)
    metrics = compute_multiclass_metrics(yt, yp, ypr, num_classes=3)
    save_multiclass_artifacts(
        metrics,
        yt,
        ypr,
        experiment_name,
        PROJECT_ROOT / "results",
        extra_meta={"best_epoch": ckpt["epoch"], "trainable_params": n_params},
    )
    print(
        f"[+] {experiment_name} TEST -> Acc: {metrics['accuracy']*100:.2f}% | "
        f"BalAcc: {metrics['balanced_accuracy']*100:.2f}% | "
        f"Macro F1: {metrics['f1_macro']*100:.2f}% | Macro AUC: {metrics['roc_auc_macro']*100:.2f}%\n"
    )
    return metrics


def run_3class_pipeline():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 75)
    print(f"PHASE 2 | 3-CLASS CLINICAL SUBTYPING PIPELINE (Device: {device})")
    print("=" * 75)

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    results_summary = []

    # ------------------------------------------------------------------
    # Stage 1: DenseNet-121 (3-Class)
    # ------------------------------------------------------------------
    print("\n[Stage 1/5] DenseNet-121 3-Class (warm-started from Phase 1 thoracic features)...")
    tr_32, va_32, te_32, class_w = create_3class_dataloaders(batch_size=32)
    m_dense = build_densenet121(pretrained=False, num_classes=3, dropout_rate=0.4)
    p1_dense = ckpt_dir / "densenet121_dataset_A_best.pt"
    if p1_dense.exists():
        sd = torch.load(p1_dense, map_location="cpu", weights_only=False)["model_state_dict"]
        feat_sd = {k: v for k, v in sd.items() if k.startswith("features.")}
        m_dense.load_state_dict(feat_sd, strict=False)

    res_s1 = _train_vision_stage(
        m_dense,
        [
            {"params": m_dense.features.parameters(), "lr": 5e-5, "weight_decay": 1e-4},
            {"params": m_dense.classifier.parameters(), "lr": 5e-4, "weight_decay": 1e-4},
        ],
        tr_32, va_32, te_32, class_w,
        experiment_name="densenet121_3class_dataset_A",
        epochs=5,
        device=device,
    )
    del m_dense
    if device.type == "cuda":
        torch.cuda.empty_cache()
    results_summary.append(("DenseNet-121 (1024d)", "densenet121_3class_dataset_A", res_s1))

    # ------------------------------------------------------------------
    # Stage 2: DenseNet-121 + ViT-B/16 (3-Class)
    # ------------------------------------------------------------------
    print("[Stage 2/5] DenseNet-121 + ViT-B/16 3-Class...")
    tr_16, va_16, te_16, _ = create_3class_dataloaders(batch_size=16)
    m_dv = build_densenet_vit(pretrained=False, num_classes=3, dropout_rate=0.4)
    p1_dv = ckpt_dir / "densenet_vit_dataset_A_best.pt"
    if p1_dv.exists():
        sd = torch.load(p1_dv, map_location="cpu", weights_only=False)["model_state_dict"]
        trunk_sd = {k: v for k, v in sd.items() if k.startswith("densenet.") or k.startswith("vit.")}
        m_dv.load_state_dict(trunk_sd, strict=False)

    # Freeze early ViT/DenseNet blocks, fine-tune upper blocks + fusion classifier for speed & generalization
    for p in m_dv.densenet.parameters():
        p.requires_grad = False
    for name, p in m_dv.densenet.features.named_parameters():
        if any(name.startswith(k) for k in ("denseblock3", "transition3", "denseblock4", "norm5")):
            p.requires_grad = True
    for p in m_dv.vit.parameters():
        p.requires_grad = False
    for name, p in m_dv.vit.encoder.named_parameters():
        if any(name.startswith(k) for k in ("layers.encoder_layer_9", "layers.encoder_layer_10", "layers.encoder_layer_11", "ln")):
            p.requires_grad = True

    trunk_trainable = [
        p for p in list(m_dv.densenet.parameters()) + list(m_dv.vit.parameters()) if p.requires_grad
    ]
    res_s2 = _train_vision_stage(
        m_dv,
        [
            {"params": trunk_trainable, "lr": 3e-5, "weight_decay": 1e-4},
            {"params": m_dv.classifier.parameters(), "lr": 5e-4, "weight_decay": 1e-4},
        ],
        tr_16, va_16, te_16, class_w,
        experiment_name="densenet_vit_3class_dataset_A",
        epochs=5,
        device=device,
    )
    del m_dv
    if device.type == "cuda":
        torch.cuda.empty_cache()
    results_summary.append(("DenseNet121 + ViT-B/16 (1792d)", "densenet_vit_3class_dataset_A", res_s2))

    # ------------------------------------------------------------------
    # Stage 3: Classical 8-Dim Compression Bottleneck (3-Class) + Caching
    # ------------------------------------------------------------------
    print("[Stage 3/5] Classical 8-Dim Bottleneck 3-Class (warm-started from Stage 2)...")
    m_comp = build_compressed_model(output_dim=8, hidden_dim=128, num_classes=3, pretrained=False, dropout_rate=0.2, use_tanh_scaling=True)
    s2_ckpt = ckpt_dir / "densenet_vit_3class_dataset_A_best.pt"
    sd2 = torch.load(s2_ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
    trunk_sd2 = {k: v for k, v in sd2.items() if k.startswith("densenet.") or k.startswith("vit.")}
    m_comp.load_state_dict(trunk_sd2, strict=False)

    for p in m_comp.densenet.parameters():
        p.requires_grad = False
    for name, p in m_comp.densenet.features.named_parameters():
        if any(name.startswith(k) for k in ("denseblock4", "norm5")):
            p.requires_grad = True
    for p in m_comp.vit.parameters():
        p.requires_grad = False
    for name, p in m_comp.vit.encoder.named_parameters():
        if any(name.startswith(k) for k in ("layers.encoder_layer_11", "ln")):
            p.requires_grad = True

    comp_trunk_params = [
        p for p in list(m_comp.densenet.parameters()) + list(m_comp.vit.parameters()) if p.requires_grad
    ]
    res_s3 = _train_vision_stage(
        m_comp,
        [
            {"params": comp_trunk_params, "lr": 2e-5, "weight_decay": 1e-4},
            {"params": m_comp.compressor.parameters(), "lr": 5e-4, "weight_decay": 1e-4},
            {"params": m_comp.classifier.parameters(), "lr": 5e-4, "weight_decay": 1e-4},
        ],
        tr_16, va_16, te_16, class_w,
        experiment_name="compression_3class_dataset_A",
        epochs=5,
        device=device,
    )
    results_summary.append(("Classical 8-Dim Bottleneck", "compression_3class_dataset_A", res_s3))

    # Cache 8-dim features for rapid 3-class quantum & param-matched evaluation
    cache_dir = _cache_3class_8d_features(m_comp, device)
    del m_comp
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 4: 99-Param Classical Head (3-Class Parameter-Matched Baseline)
    # ------------------------------------------------------------------
    print("\n[Stage 4/5] 99-Parameter Classical Head on 3-Class 8-Dim Features...")
    m_pm = ParamMatchedClassicalHead(input_dim=8, hidden_dim=8, num_classes=3)
    res_s4 = _train_cached_3class_head(
        m_pm, cache_dir, class_w,
        experiment_name="param_matched_3class_dataset_A",
        epochs=20, lr=0.03,
        ckpt_extra={"input_dim": 8, "hidden_dim": 8},
    )
    results_summary.append(("99-Param Classical Head (8d)", "param_matched_3class_dataset_A", res_s4))

    # ------------------------------------------------------------------
    # Stage 5: 8-Qubit EnhancedVQC (3-Class, 99 Trainable Parameters)
    # Uses bijective pi/2 angle encoding on [-1, 1] so +1 and -1 Tanh poles
    # do not wrap onto identical Bloch-sphere states in 3-class geometry.
    # ------------------------------------------------------------------
    print("[Stage 5/5] 8-Qubit EnhancedVQC on 3-Class 8-Dim Features...")
    import math
    m_vqc3 = build_vqc(n_qubits=8, n_layers=3, variant="enhanced", num_classes=3, angle_scale=math.pi / 2)
    res_s5 = _train_cached_3class_head(
        m_vqc3, cache_dir, class_w,
        experiment_name="vqc_enhanced_3class_dataset_A",
        epochs=20, lr=0.03,
        ckpt_extra={"variant": "enhanced", "n_qubits": 8, "n_layers": 3, "angle_scale": math.pi / 2},
    )
    results_summary.append(("8-Qubit EnhancedVQC (PennyLane)", "vqc_enhanced_3class_dataset_A", res_s5))

    # ------------------------------------------------------------------
    # Compile 3-Class Master Benchmark Table & Figure
    # ------------------------------------------------------------------
    rows = []
    for label, stem, m in results_summary:
        rows.append({
            "Model Architecture": label,
            "Accuracy (%)": round(m["accuracy"] * 100, 2),
            "Balanced Acc (%)": round(m["balanced_accuracy"] * 100, 2),
            "Weighted F1 (%)": round(m["f1_weighted"] * 100, 2),
            "Macro F1 (%)": round(m["f1_macro"] * 100, 2),
            "Macro ROC-AUC (%)": round(m["roc_auc_macro"] * 100, 2),
            "Macro Specificity (%)": round(m["specificity_macro"] * 100, 2),
        })
    df_out = pd.DataFrame(rows)
    tbl_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir = PROJECT_ROOT / "results" / "figures"
    df_out.to_csv(tbl_dir / "phase2_3class_benchmark_table.csv", index=False)
    with open(tbl_dir / "phase2_3class_benchmark_table.md", "w") as f:
        f.write("# Phase 2: 3-Class Clinical Classification Benchmark (Normal vs. Bacterial vs. Viral)\n\n")
        f.write(df_out.to_markdown(index=False) + "\n")

    # Bar plot comparison
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(df_out))
    w = 0.26
    ax.bar(x - w, df_out["Accuracy (%)"], w, label="Accuracy (%)", color="#1f77b4", edgecolor="black")
    ax.bar(x, df_out["Macro F1 (%)"], w, label="Macro F1 (%)", color="#ff7f0e", edgecolor="black")
    ax.bar(x + w, df_out["Macro ROC-AUC (%)"], w, label="Macro ROC-AUC (%)", color="#2ca02c", edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(["DenseNet121", "DenseNet+ViT", "8-Dim Bottleneck", "99-Param MLP", "8-Qubit VQC"], fontweight="bold")
    ax.set_ylim(60, 103)
    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_title("Phase 2: 3-Class Pneumonia Subtyping (Normal vs. Bacterial vs. Viral)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(fig_dir / "phase2_3class_benchmark_comparison.png", dpi=250)
    plt.close()

    print("=" * 75)
    print("PHASE 2 | 3-CLASS MASTER BENCHMARK SUMMARY")
    print("=" * 75)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    run_3class_pipeline()
