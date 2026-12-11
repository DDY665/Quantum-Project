# Hybrid Quantum-Classical Pneumonia Detection & XAI Framework

An end-to-end medical AI and Quantum Machine Learning (QML) research framework for chest X-ray diagnosis across single-center (*Dataset A: Kermany*) and cross-institution (*Dataset B: Kermany + RSNA*) cohorts, supporting both **Binary** (`NON_PNEUMONIA` vs. `PNEUMONIA`) and **3-Class Clinical Subtyping** (`NORMAL` vs. `BACTERIAL_PNEUMONIA` vs. `VIRAL_PNEUMONIA`).

**Core Capabilities:**
- **Trainable-Frequency `FourierVQC` (`122p`) & Entanglement Ablation** (`0-CNOT`, `Ring`, `Multi-Range`) solving Bloch-sphere pole folding ($\cos(\pm\pi) = -1$).
- **Quantum Information Theory:** Sim et al. Expressibility ($D_{\text{KL}}$ vs. Haar), Meyer-Wallach Entanglement ($Q$), and barren-plateau gradient variance diagnostics.
- **Parameter-Matched Classical Controls** (`90p`, `99p`, `123p`) and **Joint End-to-End Hybrid Backpropagation** (`DenseNet denseblock4` + `ViT encoder_layer_11` + `8-Qubit VQC`).
- **NISQ Hardware Readiness:** `default.mixed` noise simulation + Richardson Zero-Noise Extrapolation (ZNE) and exact Born-rule finite-shot QPU sampling sweeps (`16–4,096` shots).
- **Clinical Rigor & Dual XAI:** 2,000-sample Bootstrap CIs, McNemar/DeLong tests, ECE calibration, uncertainty-based radiologist triage (Risk–Coverage AURC), cross-cohort Pediatric→Adult evaluation, pathology-weighted DenseNet Grad-CAM, ViT-B/16 Attention Rollout, and quantitative Deletion/Insertion faithfulness AUC.
- **Interactive Clinical Workstation (`app.py`):** Native `.dcm` DICOM windowing, radiographic input validator, MC Dropout uncertainty gate, signed qubit contribution charts, 1-click HTML clinical summary export, and 4 clean research tabs.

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
              8-Qubit Trainable-Frequency Fourier VQC (PennyLane)
               - 3x Data Re-Uploading Angle Embedding Ry(w_{l,i} * z_i)
               - Parameterized Euler Rotations (Rot) + Circular CNOT Ring
               - Post-Entanglement Ry(final_ry) + Full 8-Qubit Pauli-Z Readout
               - Calibrated Linear Readout: Linear(8, C) [122p binary / 99p 3-class]
                                        |
                                        v
                   Clinical Diagnosis + MC Dropout Uncertainty Gate
          [ Binary: NON_PNEUMONIA | PNEUMONIA ]  or  [ 3-Class: NORMAL | BACTERIAL | VIRAL ]
```

---

## 1. Binary Classification Benchmark Results

| Model Architecture | Head Params | Cohort | Accuracy | F1-Score | ROC-AUC | Specificity | Sensitivity | ECE (↓) |
|:---|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| DenseNet121 Baseline (1,024d) | 2,050 | Dataset A | **99.54%** | **99.54%** | **99.98%** | 99.37% | 99.61% | 0.45% |
| DenseNet121 Baseline (1,024d) | 2,050 | Dataset B | 96.43% | 96.47% | 99.65% | 96.91% | 96.24% | 3.04% |
| DenseNet121 + ViT-B/16 (1,792d) | 3,586 | Dataset A | **99.54%** | **99.54%** | 99.88% | 98.32% | **100.00%** | 0.44% |
| DenseNet121 + ViT-B/16 (1,792d) | 3,586 | Dataset B | **97.38%** | **97.39%** | **99.71%** | 96.55% | 97.72% | 2.38% |
| Classical 8-Dim Bottleneck | 18 | Dataset A | 99.32% | 99.32% | 99.98% | 98.11% | 99.77% | 0.59% |
| Classical 8-Dim Bottleneck | 18 | Dataset B | 97.17% | 97.17% | 99.69% | 95.82% | 97.72% | 2.52% |
| 123-Param Classical MLP (Matched) | 123 | Dataset A | 99.49% | 99.49% | 99.98% | 98.74% | 99.77% | 0.52% |
| 123-Param Classical MLP (Matched) | 123 | Dataset B | 97.17% | 97.17% | 99.69% | 95.82% | 97.72% | 2.64% |
| **Fourier Ring VQC (8-Qubit)** | **122** | **Dataset A** | **99.49%** | **99.49%** | **99.98%** | **98.95%** | **99.69%** | **0.41%** |
| **Fourier Ring VQC (8-Qubit)** | **122** | **Dataset B** | **97.22%** | **97.23%** | **99.68%** | **96.00%** | **97.72%** | **2.30%** |
| **End-to-End Hybrid VQC (Joint)** | **90 (VQC)** | **Dataset A** | **99.43%** | **99.43%** | 99.48% | **99.16%** | 99.53% | **0.21%** |
| **End-to-End Hybrid VQC (Joint)** | **90 (VQC)** | **Dataset B** | 96.70% | 96.69% | 97.69% | 94.00% | **97.79%** | **1.58%** |

---

## 2. 3-Class Clinical Subtyping (`Normal` vs. `Bacterial` vs. `Viral`)

Evaluated on Dataset A (`8,198` train / `1,757` val / `1,757` test):

| Model Architecture | Head Params | Accuracy | Balanced Acc | Weighted F1 | Macro F1 | Macro ROC-AUC | Macro Specificity |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| DenseNet-121 (1,024d) | 3,075 | **92.60%** | **92.80%** | **92.63%** | **92.63%** | **98.17%** | **96.12%** |
| DenseNet121 + ViT-B/16 (1,792d) | 5,379 | 90.04% | 90.35% | 90.08% | 90.17% | 97.02% | 94.75% |
| Classical 8-Dim Bottleneck | 27 | 90.84% | 91.23% | 90.87% | 90.91% | 97.48% | 95.24% |
| 99-Param Classical MLP (Matched) | 99 | 90.95% | 91.34% | 90.98% | 91.02% | 97.25% | 95.30% |
| **8-Qubit EnhancedVQC ($\pi/2$ Bijective)** | **99** | **91.24%** | **91.27%** | **91.26%** | **91.31%** | **97.24%** | **95.30%** |

---

## 3. Key Scientific Findings

1. **Trainable Fourier Frequencies & Expressibility–Trainability Sweet Spot:** Replacing fixed $\pi$ angle scaling with per-layer trainable frequencies (`FourierVQC`, init $\pi/2$) prevents $\cos(\pm\pi)=-1$ Bloch-pole folding, lifting Dataset B quantum accuracy from `79.81%` (baseline) → `93.86%` (fixed-freq) → **`97.22%`** (`Fourier Ring`, beating the `123p` Classical MLP at `97.17%`). Sim et al. expressibility & Meyer-Wallach analysis proves why `Fourier Ring` ($D_{\text{KL}}=0.0016, Q=0.9693$, grad var `0.00260`) outperforms both `0-CNOT` ($Q=0.0000, D_{\text{KL}}=0.1987$) and over-entangled `Multi-Range` ($Q=0.9889$, grad var drops 31% to `0.00180`).
2. **Superior Uncertainty Ranking & Clinical Triage:** Under selective prediction, `Fourier Ring VQC` reduces Area Under Risk–Coverage Curve (AURC) by **40.5%** vs. `123p Classical MLP` on Dataset B (`0.00144` vs. `0.00242`, reaching **`99.65%`** accuracy at 90% automated coverage) and by **22.1%** on 3-Class subtyping (`0.01957` vs. `0.02511`).
3. **NISQ Noise Mitigation & Finite-Shot Parity:** Under `default.mixed` noise at $p=0.10$, Richardson ZNE recovers **`+17.58%`** under depolarizing noise (`71.09% → 88.67%`) and **`+8.98%`** under bit-flip noise (`90.23% → 99.22%`). Exact Born-rule sampling reaches analytic parity at **`128` shots** (Dataset A) and **`512` shots** (Dataset B).
4. **Quantitative XAI Faithfulness & Cross-Cohort Shift:** Deletion/Insertion AUC confirms both explainers beat random masking (`0.0000`), with ViT Attention Rollout achieving **6× sharper causal localization** (`+0.1403` vs. `+0.0229` Grad-CAM). On the unseen adult RSNA subset (`n=158`), `Fourier Ring VQC` achieves the highest accuracy in both mixed-domain (`70.89%` vs. `70.25%` classical) and zero-shot pediatric→adult transfer (`68.99%`).

---

## Quick Start & Execution

```powershell
# 1. Run full 160-point integrity & smoke test suite
.\.venv\Scripts\python.exe test_project_integrity.py

# 2. Launch 4-Tab Interactive Clinical & XAI Workstation (http://localhost:8501)
.\.venv\Scripts\python.exe -m streamlit run app.py

# 3. Run single-image CLI inference demo
.\.venv\Scripts\python.exe demo_predict.py

# 4. Run any training / ablation stage via unified runner
.\.venv\Scripts\python.exe -m experiments.run_experiment --help

# 5. Re-run publication analysis scripts (tables & 300-DPI figures in results/)
.\.venv\Scripts\python.exe evaluation\quantum_expressibility.py
.\.venv\Scripts\python.exe evaluation\clinical_triage_curves.py
.\.venv\Scripts\python.exe evaluation\xai_faithfulness.py
.\.venv\Scripts\python.exe evaluation\cross_cohort_evaluation.py
```
