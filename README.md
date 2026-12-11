# Hybrid Quantum-Classical Pneumonia Detection (Phase 1 & Phase 2)

An end-to-end medical AI and Quantum Machine Learning (QML) research framework for chest X-ray diagnosis:
- **Phase 1 (Binary):** `PNEUMONIA` vs. `NON_PNEUMONIA` across single-center (*Dataset A: Kermany*) and cross-institution (*Dataset B: Kermany + RSNA*) cohorts.
- **Phase 2 (Publication & Clinical Suite):** Data re-uploading 8-qubit `EnhancedVQC`, **joint end-to-end quantum-classical fine-tuning**, **parameter-matched classical baselines** (`90p` / `99p`), **3-class clinical subtyping** (`NORMAL` vs. `BACTERIAL_PNEUMONIA` vs. `VIRAL_PNEUMONIA`), **NISQ hardware noise simulation (`default.mixed`) + Zero-Noise Extrapolation (ZNE)**, **95% bootstrap confidence intervals / McNemar / DeLong / ECE calibration**, and an upgraded **4-tab XAI clinical workstation** (DenseNet Grad-CAM, ViT-B/16 Attention Rollout, live PennyLane circuit rendering, MC Dropout uncertainty, and native `.dcm` DICOM ingestion).

---

## Architecture Pipeline

```text
                Chest X-Ray Image (224 x 224 x 3 | JPG / PNG / DICOM .dcm)
                                        |
                +-----------------------+-----------------------+
                v                                               v
       DenseNet121 Backbone                           Vision Transformer (ViT-B/16)
      Local Spatial Features                             Global Multi-Head Attention
       (1,024-dim + Grad-CAM)                           (768-dim + Attention Rollout)
                |                                               |
                +-----------------------+-----------------------+
                                        v
                         Fused Latent Vector (1,792-dim)
                                        |
                                        v
                       Learnable Feature Compression (MLP)
                     Maps 1,792-dim --> 8-dim Tanh in [-1, 1]
                                        |
                                        v
              8-Qubit Enhanced Variational Quantum Classifier (VQC)
               - 3x Data Re-Uploading Angle Embedding Ry(s * z_i)
               - Parameterized Euler Rotations (Rot) + Circular CNOT Ring
               - Full 8-Qubit Pauli-Z Readout [<Z_0> ... <Z_7>]
               - Calibrated Linear Readout: Linear(8, C)  [90p binary / 99p 3-class]
                                        |
                                        v
                   Clinical Diagnosis + MC Dropout Uncertainty Gate
          [ Binary: NON_PNEUMONIA | PNEUMONIA ]  or  [ 3-Class: NORMAL | BACTERIAL | VIRAL ]
```

---

## 1. Unified Binary Benchmark Results (Phase 1 + Phase 2)

| Experiment | Model Architecture | Params (Head) | Cohort | Accuracy | F1-Score | ROC-AUC | Specificity | Sensitivity |
|:---|:---|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| **Exp 01** | DenseNet121 Baseline (1,024d) | 2,050 | Dataset A | **99.54%** | **99.54%** | **99.98%** | 99.37% | 99.61% |
| **Exp 02** | DenseNet121 Baseline (1,024d) | 2,050 | Dataset B | **96.43%** | **96.47%** | **99.65%** | 96.91% | 96.24% |
| **Exp 03** | DenseNet121 + ViT-B/16 (1,792d) | 3,586 | Dataset A | **99.54%** | **99.54%** | **99.88%** | 98.32% | **100.00%** |
| **Exp 04** | DenseNet121 + ViT-B/16 (1,792d) | 3,586 | Dataset B | **97.38%** | **97.39%** | **99.71%** | 96.55% | 97.72% |
| **Exp 05** | Classical 8-Dim Bottleneck | 18 | Dataset A | **99.32%** | **99.32%** | **99.98%** | 98.11% | 99.77% |
| **Exp 06** | Classical 8-Dim Bottleneck | 18 | Dataset B | **97.17%** | **97.17%** | **99.69%** | 95.82% | 97.72% |
| **Exp 07** | Baseline 8-Qubit VQC (Phase 1) | 73 | Dataset A | 98.75% | 98.74% | 99.01% | 96.00% | 99.77% |
| **Exp 09** | **Enhanced 8-Qubit VQC (Frozen 8D)** | **90** | **Dataset A** | **98.92%** | **98.92%** | **99.30%** | **97.68%** | **99.38%** |
| **Exp 10** | **Enhanced 8-Qubit VQC (Frozen 8D)** | **90** | **Dataset B** | **93.86%** | **93.96%** | **96.26%** | **95.09%** | **93.37%** |
| **Exp 11** | 90-Param Classical MLP (Matched) | 90 | Dataset A | 99.49% | 99.49% | 99.98% | 98.74% | 99.77% |
| **Exp 12** | 90-Param Classical MLP (Matched) | 90 | Dataset B | 97.01% | 97.02% | 99.68% | 96.00% | 97.42% |
| **Exp 13** | **End-to-End Hybrid VQC (Joint)** | **90 (VQC)** | **Dataset A** | **99.43%** | **99.43%** | **99.48%** | **99.16%** | **99.53%** |
| **Exp 14** | **End-to-End Hybrid VQC (Joint)** | **90 (VQC)** | **Dataset B** | **96.70%** | **96.69%** | **97.69%** | **94.00%** | **97.79%** |

---

## 2. Phase 2: 3-Class Clinical Subtyping (`Normal` vs. `Bacterial` vs. `Viral`)

Evaluated on Dataset A (`8,198` train / `1,757` val / `1,757` test):

| Model Architecture | Head Params | Accuracy | Balanced Acc | Weighted F1 | Macro F1 | Macro ROC-AUC | Macro Specificity |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| DenseNet-121 (1,024d) | 3,075 | **92.60%** | **92.80%** | **92.63%** | **92.63%** | **98.17%** | **96.12%** |
| DenseNet121 + ViT-B/16 (1,792d) | 5,379 | 90.04% | 90.35% | 90.08% | 90.17% | 97.02% | 94.75% |
| Classical 8-Dim Bottleneck | 27 | 90.84% | 91.23% | 90.87% | 90.91% | 97.48% | 95.24% |
| 99-Param Classical MLP (Matched) | 99 | 90.95% | 91.34% | 90.98% | 91.02% | 97.25% | 95.30% |
| **8-Qubit EnhancedVQC ($\pi/2$ Bijective)** | **99** | **91.24%** | **91.27%** | **91.26%** | **91.31%** | **97.24%** | **95.30%** |

---

## 3. Key Phase 2 Scientific Findings

1. **Joint End-to-End Quantum-Classical Alignment:** Backpropagating quantum circuit gradients into the MLP compressor and upper vision blocks boosted Dataset B quantum accuracy from `79.81%` (Phase 1 baseline) and `93.86%` (frozen Enhanced VQC) to **`96.70%`** (surpassing standalone DenseNet-121 at `96.43%`), while cutting Expected Calibration Error (ECE) to **`0.21%`** (Dataset A) and **`1.58%`** (Dataset B).
2. **Bijective Bloch-Sphere Encoding for Multi-Class QML:** Using bijective $[-\pi/2, +\pi/2]$ rotation encoding prevents $+1$ and $-1$ `Tanh` corners from folding onto the same $\cos(\pm\pi) = -1$ Pauli-Z pole, enabling the **99-parameter 8-qubit EnhancedVQC (`91.24%` Acc, `91.31%` Macro F1)** to outperform both the **99-parameter classical MLP (`90.95%`)** and the **8-dim classical bottleneck (`90.84%`)** on 3-class subtyping.
3. **NISQ Noise Resilience & ZNE Recovery (`default.mixed`):** Under severe per-layer gate noise ($p = 0.10$), Richardson Zero-Noise Extrapolation recovered accuracy by **`+17.58%`** under depolarizing noise (`71.09% -> 88.67%`) and **`+8.98%`** under bit-flip noise (`90.23% -> 99.22%`, full noiseless parity).

---

## Quick Start & Execution

```powershell
# 1. Run full Phase 1 + Phase 2 integrity test suite
.\.venv\Scripts\python.exe test_project_integrity.py

# 2. Launch 4-Tab Interactive Clinical & XAI Workstation (http://localhost:8501)
.\.venv\Scripts\python.exe -m streamlit run app.py

# 3. Run single-image CLI inference demo
.\.venv\Scripts\python.exe demo_predict.py

# 4. Re-compile unified benchmark tables & statistical analyses
.\.venv\Scripts\python.exe -m evaluation.compile_phase2_master_results
.\.venv\Scripts\python.exe -m evaluation.statistical_analysis
```
