"""
Phase 2 - Step 5: Publication-Grade Statistical Rigor & Calibration Analysis.

Computes across test-set predictions for Classical vs. Quantum models:
  1. 95% Stratified Bootstrap Confidence Intervals (B=2,000) for Accuracy, F1,
     ROC-AUC, Sensitivity, and Specificity.
  2. McNemar's Paired Exact Binomial / Continuity-Corrected Chi-Square Test.
  3. Fast Paired DeLong's Test for Correlated ROC-AUC curves (two-sided p-value).
  4. Expected Calibration Error (ECE, 10-bin), Brier Score, and Reliability Diagrams.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, brier_score_loss

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from models.compressed_model import build_compressed_model
from models.classical_head import ParamMatchedClassicalHead
from models.vqc import load_vqc_from_checkpoint
from models.hybrid_e2e import HybridQuantumClassicalModel
from preprocessing.create_dataloaders import create_dataloaders


# ============================================================================
# 1. BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================================
def bootstrap_clinical_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_bootstraps: int = 2000,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    idx0 = np.where(y_true == 0)[0]
    idx1 = np.where(y_true == 1)[0]

    accs, f1s, aucs, specs, senss = [], [], [], [], []
    for _ in range(n_bootstraps):
        s0 = rng.choice(idx0, size=len(idx0), replace=True)
        s1 = rng.choice(idx1, size=len(idx1), replace=True)
        b_idx = np.concatenate([s0, s1])
        yt, yp, ypr = y_true[b_idx], y_pred[b_idx], y_prob[b_idx]

        accs.append(accuracy_score(yt, yp) * 100.0)
        f1s.append(f1_score(yt, yp, average="weighted", zero_division=0) * 100.0)
        aucs.append(roc_auc_score(yt, ypr) * 100.0)
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        specs.append((tn / (tn + fp)) * 100.0 if (tn + fp) > 0 else 0.0)
        senss.append((tp / (tp + fn)) * 100.0 if (tp + fn) > 0 else 0.0)

    def _ci(arr):
        a = np.asarray(arr)
        return {
            "mean": round(float(np.mean(a)), 2),
            "ci_low": round(float(np.percentile(a, 2.5)), 2),
            "ci_high": round(float(np.percentile(a, 97.5)), 2),
        }

    return {
        "accuracy": _ci(accs),
        "f1_weighted": _ci(f1s),
        "roc_auc": _ci(aucs),
        "specificity": _ci(specs),
        "sensitivity": _ci(senss),
    }


# ============================================================================
# 2. MCNEMAR'S PAIRED TEST
# ============================================================================
def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    corr_a = pred_a == y_true
    corr_b = pred_b == y_true
    b = int(np.sum(corr_a & ~corr_b))  # A right, B wrong
    c = int(np.sum(~corr_a & corr_b))  # A wrong, B right
    n_disc = b + c
    if n_disc == 0:
        return {"b_only_a_correct": 0, "c_only_b_correct": 0, "chi2_stat": 0.0, "p_value": 1.0}
    # Exact binomial test is valid for all sample sizes including small discordant counts
    p_exact = float(stats.binomtest(b, n=n_disc, p=0.5, alternative="two-sided").pvalue)
    chi2 = float(((abs(b - c) - 1.0) ** 2) / n_disc) if n_disc > 0 else 0.0
    return {
        "b_only_a_correct": b,
        "c_only_b_correct": c,
        "chi2_stat": round(chi2, 4),
        "p_value": round(p_exact, 6),
    }


# ============================================================================
# 3. PAIRED DELONG'S TEST FOR CORRELATED ROC-AUC
# ============================================================================
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        a = i
        while a < n and z[a] == z[i]:
            a += 1
        t[i:a] = 0.5 * (i + a - 1) + 1.0
        i = a
    out = np.empty(n, dtype=np.float64)
    out[j] = t
    return out


def _fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    pos = predictions_sorted_transposed[:, :m]
    neg = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - float(m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_roc_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray) -> dict:
    order = np.argsort(-y_true)  # positives (1) first, negatives (0) second
    y_sorted = y_true[order]
    m = int(np.sum(y_sorted == 1))
    preds = np.vstack([prob_a[order], prob_b[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        return {"auc_a": round(float(aucs[0]) * 100, 2), "auc_b": round(float(aucs[1]) * 100, 2), "z_stat": 0.0, "p_value": 1.0}
    z = diff / math.sqrt(var)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "auc_a": round(float(aucs[0]) * 100, 2),
        "auc_b": round(float(aucs[1]) * 100, 2),
        "z_stat": round(z, 4),
        "p_value": round(p, 6),
    }


# ============================================================================
# 4. EXPECTED CALIBRATION ERROR (ECE)
# ============================================================================
def compute_ece(y_true: np.ndarray, y_prob_pos: np.ndarray, n_bins: int = 10) -> tuple[float, list]:
    pred_cls = (y_prob_pos >= 0.5).astype(int)
    conf = np.where(pred_cls == 1, y_prob_pos, 1.0 - y_prob_pos)
    acc_vec = (pred_cls == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_stats = []
    # Also compute positive-class calibration curve for reliability diagram
    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        mask_conf = (conf > lo) & (conf <= hi) if b_idx > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask_conf):
            ece += (np.sum(mask_conf) / len(y_true)) * abs(float(np.mean(acc_vec[mask_conf]) - np.mean(conf[mask_conf])))

        mask_pos = (y_prob_pos > lo) & (y_prob_pos <= hi) if b_idx > 0 else (y_prob_pos >= lo) & (y_prob_pos <= hi)
        if np.any(mask_pos):
            bin_stats.append((float(np.mean(y_prob_pos[mask_pos])), float(np.mean(y_true[mask_pos])), int(np.sum(mask_pos))))
    return float(ece * 100.0), bin_stats


# ============================================================================
# 5. COLLECT MODEL PREDICTIONS & RUN FULL STATISTICAL SUITE
# ============================================================================
def _collect_cached_predictions(dataset_name: str) -> tuple[np.ndarray, dict]:
    cache_path = PROJECT_ROOT / "data" / "cached_features" / f"{dataset_name}_test_features.pt"
    test_d = torch.load(cache_path, map_location="cpu", weights_only=False)
    feats = test_d["features"].float()
    y_true = test_d["labels"].numpy()

    ckpt_dir = PROJECT_ROOT / "checkpoints"
    preds_dict = {}

    # 1. Classical 8-Dim Bottleneck (using its Linear(8, 2) classifier head on cached 8D features)
    comp_ckpt = ckpt_dir / f"compression_{dataset_name}_best.pt"
    if comp_ckpt.exists():
        m_comp = build_compressed_model(output_dim=8, hidden_dim=128, num_classes=2, pretrained=False)
        sd = torch.load(comp_ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
        m_comp.load_state_dict(sd, strict=True)
        m_comp.eval()
        with torch.no_grad():
            lg = m_comp.classifier(feats)
            pr = torch.softmax(lg, dim=1)[:, 1].numpy()
            pd_c = lg.argmax(dim=1).numpy()
        preds_dict["Classical 8-Dim Bottleneck"] = (pd_c, pr)

    # 2. 90-Param Classical Head
    pm_ckpt = ckpt_dir / f"param_matched_classical_{dataset_name}_best.pt"
    if pm_ckpt.exists():
        m_pm = ParamMatchedClassicalHead(8, 8, 2)
        m_pm.load_state_dict(torch.load(pm_ckpt, map_location="cpu", weights_only=False)["model_state_dict"])
        m_pm.eval()
        with torch.no_grad():
            lg = m_pm(feats)
            pr = torch.softmax(lg, dim=1)[:, 1].numpy()
            pd_c = lg.argmax(dim=1).numpy()
        preds_dict["90-Param Classical MLP"] = (pd_c, pr)

    # 3. Phase 1 Baseline VQC
    v1_ckpt = ckpt_dir / f"vqc_{dataset_name}_best.pt"
    if v1_ckpt.exists():
        m_v1 = load_vqc_from_checkpoint(v1_ckpt)
        with torch.no_grad():
            lg = m_v1(feats)
            pr = torch.softmax(lg, dim=1)[:, 1].numpy()
            pd_c = lg.argmax(dim=1).numpy()
        preds_dict["Baseline 8-Qubit VQC"] = (pd_c, pr)

    # 4. Phase 2 Enhanced VQC
    v2_ckpt = ckpt_dir / f"vqc_enhanced_{dataset_name}_best.pt"
    if v2_ckpt.exists():
        m_v2 = load_vqc_from_checkpoint(v2_ckpt)
        with torch.no_grad():
            lg = m_v2(feats)
            pr = torch.softmax(lg, dim=1)[:, 1].numpy()
            pd_c = lg.argmax(dim=1).numpy()
        preds_dict["Enhanced 8-Qubit VQC (90p)"] = (pd_c, pr)

    # 4b. Phase 2 Fourier Ring VQC (122p) & 123-Param Classical MLP
    fr_ckpt = ckpt_dir / f"vqc_fourier_ring_{dataset_name}_best.pt"
    if fr_ckpt.exists():
        m_fr = load_vqc_from_checkpoint(fr_ckpt)
        with torch.no_grad():
            lg = m_fr(feats)
            pr = torch.softmax(lg, dim=1)[:, 1].numpy()
            pd_c = lg.argmax(dim=1).numpy()
        preds_dict["Fourier Ring VQC (122p)"] = (pd_c, pr)

    pm123_ckpt = ckpt_dir / f"param_matched_123p_classical_{dataset_name}_best.pt"
    if pm123_ckpt.exists():
        m_pm123 = ParamMatchedClassicalHead(8, 11, 2)
        m_pm123.load_state_dict(torch.load(pm123_ckpt, map_location="cpu", weights_only=False)["model_state_dict"])
        m_pm123.eval()
        with torch.no_grad():
            lg = m_pm123(feats)
            pr = torch.softmax(lg, dim=1)[:, 1].numpy()
            pd_c = lg.argmax(dim=1).numpy()
        preds_dict["123-Param Classical MLP"] = (pd_c, pr)

    # 5. Phase 2 End-to-End Hybrid VQC (if checkpoint exists, evaluate directly on test images)
    e2e_ckpt = ckpt_dir / f"hybrid_e2e_{dataset_name}_best.pt"
    if e2e_ckpt.exists():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _, _, test_loader = create_dataloaders(dataset_name, batch_size=32)
        m_e2e = HybridQuantumClassicalModel(num_classes=2, pretrained_backbone=False)
        m_e2e.load_state_dict(torch.load(e2e_ckpt, map_location="cpu", weights_only=False)["model_state_dict"])
        m_e2e.to(device).eval()
        all_pd, all_pr = [], []
        with torch.no_grad():
            for imgs, _ in test_loader:
                imgs = imgs.to(device)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    lg = m_e2e(imgs)
                all_pr.append(torch.softmax(lg.float(), dim=1)[:, 1].cpu())
                all_pd.append(lg.argmax(dim=1).cpu())
        preds_dict["End-to-End Hybrid VQC"] = (torch.cat(all_pd).numpy(), torch.cat(all_pr).numpy())
        del m_e2e
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return y_true, preds_dict


def run_statistical_suite():
    print("=" * 75)
    print("PHASE 2 | STATISTICAL SIGNIFICANCE, BOOTSTRAP CIs & CALIBRATION SUITE")
    print("=" * 75)

    ci_rows = []
    hypothesis_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for ax_idx, ds in enumerate(["dataset_A", "dataset_B"]):
        print(f"\n--- Analyzing {ds.upper()} ---")
        y_true, preds_dict = _collect_cached_predictions(ds)

        ax = axes[ax_idx]
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")

        for model_name, (y_pred, y_prob) in preds_dict.items():
            cis = bootstrap_clinical_metrics(y_true, y_pred, y_prob, n_bootstraps=2000)
            ece, rel_bins = compute_ece(y_true, y_prob, n_bins=10)
            brier = float(brier_score_loss(y_true, y_prob))

            row = {
                "Dataset": ds,
                "Model": model_name,
                "Accuracy (95% CI)": f"{cis['accuracy']['mean']:.2f}% [{cis['accuracy']['ci_low']:.2f}, {cis['accuracy']['ci_high']:.2f}]",
                "F1 (95% CI)": f"{cis['f1_weighted']['mean']:.2f}% [{cis['f1_weighted']['ci_low']:.2f}, {cis['f1_weighted']['ci_high']:.2f}]",
                "ROC-AUC (95% CI)": f"{cis['roc_auc']['mean']:.2f}% [{cis['roc_auc']['ci_low']:.2f}, {cis['roc_auc']['ci_high']:.2f}]",
                "Specificity (95% CI)": f"{cis['specificity']['mean']:.2f}% [{cis['specificity']['ci_low']:.2f}, {cis['specificity']['ci_high']:.2f}]",
                "Sensitivity (95% CI)": f"{cis['sensitivity']['mean']:.2f}% [{cis['sensitivity']['ci_low']:.2f}, {cis['sensitivity']['ci_high']:.2f}]",
                "ECE (%)": round(ece, 2),
                "Brier Score": round(brier, 4),
            }
            ci_rows.append(row)
            print(f"  {model_name:<28} | Acc: {row['Accuracy (95% CI)']} | AUC: {row['ROC-AUC (95% CI)']} | ECE: {ece:.2f}%")

            if rel_bins:
                xs = [b[0] for b in rel_bins]
                ys = [b[1] for b in rel_bins]
                ax.plot(xs, ys, "-o", lw=1.8, label=f"{model_name} (ECE={ece:.2f}%)")

        ax.set_title(f"Reliability Diagram ({ds})", fontweight="bold")
        ax.set_xlabel("Mean Predicted Probability (Pneumonia)", fontweight="bold")
        ax.set_ylabel("Empirical Fraction of Positives", fontweight="bold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8, loc="upper left")

        # Pairwise hypothesis tests (McNemar + DeLong)
        pairs = [
            ("Baseline 8-Qubit VQC", "Enhanced 8-Qubit VQC (90p)"),
            ("Enhanced 8-Qubit VQC (90p)", "Fourier Ring VQC (122p)"),
            ("123-Param Classical MLP", "Fourier Ring VQC (122p)"),
            ("90-Param Classical MLP", "Enhanced 8-Qubit VQC (90p)"),
        ]
        if "End-to-End Hybrid VQC" in preds_dict:
            pairs.append(("Enhanced 8-Qubit VQC (90p)", "End-to-End Hybrid VQC"))
            pairs.append(("90-Param Classical MLP", "End-to-End Hybrid VQC"))

        for m_a, m_b in pairs:
            if m_a in preds_dict and m_b in preds_dict:
                pa, pra = preds_dict[m_a]
                pb, prb = preds_dict[m_b]
                mcn = mcnemar_test(y_true, pa, pb)
                dlg = delong_roc_test(y_true, pra, prb)
                hypothesis_rows.append({
                    "Dataset": ds,
                    "Model A": m_a,
                    "Model B": m_b,
                    "McNemar Chi2": mcn["chi2_stat"],
                    "McNemar p-value": mcn["p_value"],
                    "DeLong AUC A (%)": dlg["auc_a"],
                    "DeLong AUC B (%)": dlg["auc_b"],
                    "DeLong Z": dlg["z_stat"],
                    "DeLong p-value": dlg["p_value"],
                })

    tbl_dir = PROJECT_ROOT / "results" / "tables"
    fig_dir = PROJECT_ROOT / "results" / "figures"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.suptitle("Phase 2: Probabilistic Calibration & Reliability Analysis", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "phase2_calibration_reliability.png", dpi=250, bbox_inches="tight")
    plt.close()

    df_ci = pd.DataFrame(ci_rows)
    df_hyp = pd.DataFrame(hypothesis_rows)
    df_ci.to_csv(tbl_dir / "phase2_bootstrap_confidence_intervals.csv", index=False)
    df_hyp.to_csv(tbl_dir / "phase2_statistical_significance_tests.csv", index=False)

    with open(tbl_dir / "phase2_statistical_analysis.md", "w") as f:
        f.write("# Phase 2: Statistical Confidence Intervals, Hypothesis Tests & Calibration\n\n")
        f.write("## 1. 95% Stratified Bootstrap Confidence Intervals (B = 2,000) & Calibration\n\n")
        f.write(df_ci.to_markdown(index=False) + "\n\n")
        f.write("## 2. Paired McNemar's & DeLong's Significance Tests\n\n")
        f.write(df_hyp.to_markdown(index=False) + "\n")

    with open(tbl_dir / "phase2_statistical_analysis.json", "w") as f:
        json.dump({"bootstrap_ci": ci_rows, "hypothesis_tests": hypothesis_rows}, f, indent=4)

    print("\n[+] Saved statistical tables & calibration plots to results/")


if __name__ == "__main__":
    run_statistical_suite()
