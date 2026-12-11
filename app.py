import html
import sys
import time
from datetime import datetime
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torchvision.transforms as transforms
import plotly.graph_objects as go
import matplotlib.pyplot as plt

# 1. PAGE SETUP
st.set_page_config(
    page_title="Hybrid Quantum-Classical Pneumonia Detection System",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from models.densenet121 import build_densenet121
from models.densenet_vit import build_densenet_vit
from models.compressed_model import build_compressed_model
from models.classical_head import ParamMatchedClassicalHead
from models.vqc import load_vqc_from_checkpoint
from evaluation.explainability import (
    load_medical_image,
    blend_heatmap_on_xray,
    compute_densenet_gradcam,
    compute_vit_attention_map,
    render_vqc_circuit_figure,
    compute_mc_dropout_uncertainty,
)

FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
CKPT_DIR = PROJECT_ROOT / "checkpoints"

BINARY_CLASSES = ["Normal / No Pneumonia", "Pneumonia"]
THREE_CLASSES = ["Normal", "Bacterial Pneumonia", "Viral Pneumonia"]

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _find_sample(rel_folder: Path, pattern: str) -> Path | None:
    folder = PROJECT_ROOT / rel_folder
    if folder.exists():
        matches = sorted(folder.glob(pattern))
        if matches:
            return matches[0]
    return None


SAMPLE_BACT = (
    PROJECT_ROOT / "data" / "raw" / "kermany" / "chest_xray" / "chest_xray" / "test" / "PNEUMONIA" / "person100_bacteria_475.jpeg"
)
SAMPLE_VIRUS = _find_sample(
    Path("data/raw/kermany/chest_xray/chest_xray/test/PNEUMONIA"), "*virus*.jpeg"
)
SAMPLE_NORM = (
    PROJECT_ROOT / "data" / "raw" / "kermany" / "chest_xray" / "chest_xray" / "test" / "NORMAL" / "IM-0001-0001.jpeg"
)


def is_3class_ready() -> bool:
    required = [
        "densenet121_3class_dataset_A_best.pt",
        "densenet_vit_3class_dataset_A_best.pt",
        "compression_3class_dataset_A_best.pt",
        "vqc_enhanced_3class_dataset_A_best.pt",
    ]
    return all((CKPT_DIR / name).exists() for name in required)


@st.cache_resource(show_spinner=False)
def load_models(mode: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_3c = mode == "3-Class"
    num_cls = 3 if is_3c else 2

    dense_name = "densenet121_3class_dataset_A_best.pt" if is_3c else "densenet121_dataset_A_best.pt"
    vit_name = "densenet_vit_3class_dataset_A_best.pt" if is_3c else "densenet_vit_dataset_A_best.pt"
    comp_name = "compression_3class_dataset_A_best.pt" if is_3c else "compression_dataset_A_best.pt"
    pm_name = "param_matched_3class_dataset_A_best.pt" if is_3c else "param_matched_classical_dataset_A_best.pt"
    vqc_name = "vqc_enhanced_3class_dataset_A_best.pt" if is_3c else "vqc_enhanced_dataset_A_best.pt"

    m_dense = build_densenet121(pretrained=False, num_classes=num_cls)
    if (CKPT_DIR / dense_name).exists():
        c = torch.load(CKPT_DIR / dense_name, map_location=device, weights_only=False)
        m_dense.load_state_dict(c["model_state_dict"])
    m_dense.to(device).eval()

    m_vit = build_densenet_vit(pretrained=False, num_classes=num_cls)
    if (CKPT_DIR / vit_name).exists():
        c = torch.load(CKPT_DIR / vit_name, map_location=device, weights_only=False)
        m_vit.load_state_dict(c["model_state_dict"])
    m_vit.to(device).eval()

    m_comp = build_compressed_model(
        output_dim=8, hidden_dim=128, num_classes=num_cls, pretrained=False, use_tanh_scaling=True
    )
    if (CKPT_DIR / comp_name).exists():
        c = torch.load(CKPT_DIR / comp_name, map_location=device, weights_only=False)
        m_comp.load_state_dict(c["model_state_dict"])
    m_comp.to(device).eval()

    m_pm = None
    if (CKPT_DIR / pm_name).exists():
        m_pm = ParamMatchedClassicalHead(input_dim=8, hidden_dim=8, num_classes=num_cls)
        c = torch.load(CKPT_DIR / pm_name, map_location="cpu", weights_only=False)
        m_pm.load_state_dict(c["model_state_dict"])
        m_pm.eval()

    vqc_path = CKPT_DIR / vqc_name
    if not is_3c and (CKPT_DIR / "vqc_fourier_ring_dataset_A_best.pt").exists():
        vqc_path = CKPT_DIR / "vqc_fourier_ring_dataset_A_best.pt"
    elif not is_3c and (CKPT_DIR / "vqc_fourier_multirange_dataset_A_best.pt").exists():
        vqc_path = CKPT_DIR / "vqc_fourier_multirange_dataset_A_best.pt"
    elif not vqc_path.exists() and not is_3c:
        vqc_path = CKPT_DIR / "vqc_dataset_A_best.pt"
    m_vqc = load_vqc_from_checkpoint(vqc_path, map_location="cpu")

    return {
        "densenet": m_dense,
        "vit": m_vit,
        "compressor": m_comp,
        "param_matched": m_pm,
        "vqc": m_vqc,
        "device": device,
        "num_classes": num_cls,
        "class_names": THREE_CLASSES if is_3c else BINARY_CLASSES,
    }


# ============================================================================
# CHEST X-RAY VALIDATOR / OUT-OF-DISTRIBUTION (OOD) SCREENING
# ============================================================================
def validate_chest_xray(img: Image.Image) -> tuple[bool, str]:
    w, h = img.size
    aspect = w / h
    if aspect > 2.3 or aspect < 0.45:
        return False, f"Abnormal aspect ratio ({aspect:.2f}). Chest radiographs typically fall between 0.5 and 2.0."

    small_img = img.resize((224, 224))
    arr = np.array(small_img.convert("RGB")).astype(np.float32)

    ch_diff = float(np.mean(np.std(arr, axis=2)))
    if ch_diff > 3.0:
        return False, f"Color saturation detected (chroma score: {ch_diff:.1f}). Medical radiographs are monochromatic grayscale."

    gray = np.mean(arr, axis=2)
    mean_val = float(np.mean(gray))
    std_val = float(np.std(gray))

    if std_val < 20.0:
        return False, f"Flat / low-contrast image (contrast std: {std_val:.1f}). Missing anatomical contrast."
    if mean_val < 25.0 or mean_val > 225.0:
        return False, f"Extreme exposure (mean intensity: {mean_val:.1f}). Severely under- or over-exposed."

    white_fraction = float(np.mean(gray > 210))
    if white_fraction > 0.40:
        return False, f"Predominantly white background ({white_fraction * 100:.1f}%). Matches document/paper rather than a radiograph."

    black_fraction = float(np.mean(gray < 15))
    if black_fraction > 0.75:
        return False, f"Predominantly empty black frame ({black_fraction * 100:.1f}%). Missing anatomical lung structures."

    return True, "Valid Chest X-Ray"


# ============================================================================
# LIVE INFERENCE + EXPLAINABILITY + UNCERTAINTY EXECUTION
# ============================================================================
def execute_full_analysis(image: Image.Image, mode: str, mc_passes: int = 12) -> dict:
    bundle = load_models(mode)
    dev = bundle["device"]
    cls_names = bundle["class_names"]

    tensor_x = TRANSFORM(image.convert("L")).unsqueeze(0).to(dev)

    # 1. DenseNet-121
    t0 = time.time()
    with torch.no_grad():
        probs_dense = torch.softmax(bundle["densenet"](tensor_x), dim=1)[0].cpu().numpy()
    lat_dense = (time.time() - t0) * 1000.0

    # 2. DenseNet + ViT-B/16
    t0 = time.time()
    with torch.no_grad():
        probs_vit = torch.softmax(bundle["vit"](tensor_x), dim=1)[0].cpu().numpy()
    lat_vit = (time.time() - t0) * 1000.0

    # 3. 8-Dim Compression + Parameter-Matched Classical + 8-Qubit Quantum VQC
    t0 = time.time()
    with torch.no_grad():
        comp_m = bundle["compressor"]
        f_local = comp_m.densenet(tensor_x)
        f_global = comp_m.vit(tensor_x)
        fused_1792 = torch.cat([f_local, f_global], dim=1)
        z_8d = comp_m.compressor(fused_1792)
        z_cpu = z_8d.float().cpu()
        vqc_model = bundle["vqc"]
        out_vqc = vqc_model(z_cpu)
        probs_vqc = torch.softmax(out_vqc, dim=1)[0].numpy()
        if hasattr(vqc_model, "quantum_features"):
            q_expvals = vqc_model.quantum_features(z_cpu)[0].numpy()
        else:
            q_expvals = vqc_model.vqc_layer(z_cpu)[0].numpy()
        pred_q_idx = int(np.argmax(probs_vqc))
        q_contrib = None
        if hasattr(vqc_model, "readout") and hasattr(vqc_model.readout, "weight"):
            w_pred = vqc_model.readout.weight[pred_q_idx].detach().cpu().numpy()
            q_contrib = (w_pred * q_expvals).tolist()
    lat_vqc = (time.time() - t0) * 1000.0

    probs_pm, lat_pm = None, 0.0
    if bundle["param_matched"] is not None:
        t0 = time.time()
        with torch.no_grad():
            probs_pm = torch.softmax(bundle["param_matched"](z_cpu), dim=1)[0].numpy()
        lat_pm = (time.time() - t0) * 1000.0

    # 4. Fast Monte Carlo Dropout Uncertainty on the 1,792 -> 8 -> C MLP head (<2 ms instead of 12 full ViT passes)
    class _HeadWrapper(torch.nn.Module):
        def __init__(self, comp, clf):
            super().__init__()
            self.comp = comp
            self.clf = clf
        def forward(self, f):
            return self.clf(self.comp(f))

    uncertainty = compute_mc_dropout_uncertainty(
        _HeadWrapper(comp_m.compressor, comp_m.classifier), fused_1792, n_passes=mc_passes
    )

    def _pack(p_vec, latency):
        idx = int(np.argmax(p_vec))
        return {
            "probs": [float(v * 100.0) for v in p_vec],
            "pred": cls_names[idx],
            "pred_idx": idx,
            "conf": float(p_vec[idx] * 100.0),
            "latency": latency,
        }

    return {
        "mode": mode,
        "class_names": cls_names,
        "dense": _pack(probs_dense, lat_dense),
        "vit": _pack(probs_vit, lat_vit),
        "param_matched": _pack(probs_pm, lat_pm) if probs_pm is not None else None,
        "quantum": _pack(probs_vqc, lat_vqc),
        "z_8d": z_cpu[0].numpy(),
        "q_expvals": q_expvals,
        "q_contrib": q_contrib,
        "uncertainty": uncertainty,
    }


def _build_clinical_report_html(
    image_name: str,
    res: dict,
    final_class: str,
    final_conf: float,
    agree_count: int,
    total_models: int,
    summary_text: str,
) -> str:
    cls_names = res["class_names"]
    unc = res["uncertainty"]
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    model_rows = [
        ("DenseNet-121 (CNN)", res["dense"]),
        ("DenseNet + ViT-B/16", res["vit"]),
    ]
    if res["param_matched"] is not None:
        model_rows.append(("Parameter-Matched Classical MLP", res["param_matched"]))
    model_rows.append(("8-Qubit PennyLane VQC", res["quantum"]))

    rows_html = ""
    for m_name, item in model_rows:
        prob_str = ", ".join(f"{c}: {p:.2f}%" for c, p in zip(cls_names, item["probs"]))
        rows_html += (
            f"<tr><td>{html.escape(m_name)}</td>"
            f"<td><strong>{html.escape(item['pred'])}</strong></td>"
            f"<td>{item['conf']:.2f}%</td>"
            f"<td>{html.escape(prob_str)}</td>"
            f"<td>{item['latency']:.1f} ms</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Clinical Diagnostic Summary - {html.escape(image_name)}</title>
<style>
  body {{ font-family: Arial, Helvetica, sans-serif; margin: 32px; color: #1f2937; line-height: 1.5; }}
  h1 {{ font-size: 20px; border-bottom: 2px solid #1e3a8a; padding-bottom: 8px; color: #1e3a8a; }}
  .meta {{ font-size: 13px; color: #4b5563; margin-bottom: 18px; }}
  .banner {{ padding: 14px 18px; border-radius: 6px; background: #f3f4f6; border-left: 5px solid #1e3a8a; margin-bottom: 18px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 13px; }}
  th, td {{ border: 1px solid #d1d5db; padding: 8px 10px; text-align: left; }}
  th {{ background: #f9fafb; }}
  .disclaimer {{ margin-top: 24px; font-size: 12px; color: #6b7280; border-top: 1px solid #e5e7eb; padding-top: 10px; }}
</style>
</head>
<body>
  <h1>Hybrid Quantum-Classical Chest X-Ray Diagnostic Summary</h1>
  <div class="meta">
    <strong>Scan:</strong> {html.escape(image_name)} &nbsp;|&nbsp;
    <strong>Mode:</strong> {html.escape(res['mode'])} &nbsp;|&nbsp;
    <strong>Generated:</strong> {ts}
  </div>
  <div class="banner">
    <div><strong>Consensus Diagnosis:</strong> {html.escape(final_class)} ({final_conf:.2f}% confidence)</div>
    <div><strong>Model Agreement:</strong> {agree_count} / {total_models} models agree</div>
    <div><strong>Uncertainty Gate:</strong> {html.escape(unc['status_label'])} (MC Dropout Std: &plusmn;{unc['max_std']:.2f}%, Entropy: {unc['normalized_entropy']:.3f})</div>
    <p style="margin: 8px 0 0 0;">{html.escape(summary_text)}</p>
  </div>
  <h3>Per-Model Inference Breakdown</h3>
  <table>
    <thead>
      <tr><th>Model</th><th>Prediction</th><th>Confidence</th><th>Class Probabilities</th><th>Latency</th></tr>
    </thead>
    <tbody>{rows_html}</tbody>
  </table>
  <div class="disclaimer">
    Research Decision-Support Notice: This automated report is generated for academic research and clinical decision-support demonstration only. It is not a standalone medical diagnosis and must be reviewed by a qualified radiologist.
  </div>
</body>
</html>"""


# ============================================================================
# SESSION STATE & SIDEBAR CONTROLS
# ============================================================================
for key, default in [
    ("active_image", None),
    ("image_name", ""),
    ("image_meta", None),
    ("live_results", None),
    ("validation_error", None),
    ("active_mode", "Binary"),
    ("xai_cache", {}),
]:
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("Clinical Controls")
    three_cls_available = is_3class_ready()
    mode_options = ["Binary (Normal vs. Pneumonia)"]
    if three_cls_available:
        mode_options.append("3-Class (Normal / Bacterial / Viral)")
    selected_label = st.radio("Diagnostic Mode:", mode_options, index=0)
    selected_mode = "3-Class" if selected_label.startswith("3-Class") else "Binary"
    if not three_cls_available:
        st.caption("3-Class subtyping mode unlocks automatically when 3-class checkpoints are present.")

    heatmap_alpha = st.slider("XAI Heatmap Overlay Opacity:", min_value=0.15, max_value=0.80, value=0.45, step=0.05)
    mc_passes = st.slider("MC Dropout Stochastic Passes:", min_value=5, max_value=25, value=12, step=1)

    # Re-run inference automatically if user switches between Binary and 3-Class while a valid scan is loaded
    if (
        st.session_state.active_image is not None
        and st.session_state.validation_error is None
        and st.session_state.active_mode != selected_mode
    ):
        st.session_state.active_mode = selected_mode
        st.session_state.live_results = execute_full_analysis(
            st.session_state.active_image, selected_mode, mc_passes=mc_passes
        )


def _activate_scan(img: Image.Image, name: str, meta: dict | None = None):
    st.session_state.active_image = img
    st.session_state.image_name = name
    st.session_state.image_meta = meta
    st.session_state.active_mode = selected_mode
    is_valid, err_msg = validate_chest_xray(img)
    if is_valid:
        st.session_state.validation_error = None
        st.session_state.live_results = execute_full_analysis(img, selected_mode, mc_passes=mc_passes)
    else:
        st.session_state.validation_error = err_msg
        st.session_state.live_results = None


# ============================================================================
# HEADER & 4 ACADEMIC TABS
# ============================================================================
st.title("Hybrid Quantum-Classical Pneumonia Detection & XAI Workstation")
st.markdown("#### DenseNet-121 + ViT-B/16 + 8-Qubit PennyLane VQC")

tab1, tab2, tab3, tab4 = st.tabs([
    "Tab 1 — Prediction, DICOM & Uncertainty",
    "Tab 2 — Dual XAI (Grad-CAM & ViT Attention)",
    "Tab 3 — Model & Quantum Circuit Comparator",
    "Tab 4 — Benchmarks, NISQ Noise & Statistics",
])

# ============================================================================
# TAB 1: PREDICTION, NATIVE DICOM & MC DROPOUT UNCERTAINTY
# ============================================================================
with tab1:
    st.subheader("1. Chest Radiograph Ingestion (JPG, PNG, or Native DICOM .dcm)")
    col_upload, col_samples = st.columns([1.8, 1.2])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload Thoracic Radiograph (JPG, JPEG, PNG, DCM):",
            type=["jpg", "jpeg", "png", "dcm"],
            key="xray_uploader",
        )
        if uploaded_file is not None and st.session_state.image_name != uploaded_file.name:
            img, meta = load_medical_image(uploaded_file, uploaded_file.name)
            _activate_scan(img, uploaded_file.name, meta)

    with col_samples:
        st.markdown("**Or load verified clinical test radiographs:**")
        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("Bacterial Sample", use_container_width=True) and SAMPLE_BACT.exists():
                img, meta = load_medical_image(SAMPLE_BACT, SAMPLE_BACT.name)
                _activate_scan(img, "Sample: Bacterial Pneumonia", meta)
        with b2:
            if st.button("Viral Sample", use_container_width=True) and SAMPLE_VIRUS is not None:
                img, meta = load_medical_image(SAMPLE_VIRUS, SAMPLE_VIRUS.name)
                _activate_scan(img, "Sample: Viral Pneumonia", meta)
        with b3:
            if st.button("Normal Sample", use_container_width=True) and SAMPLE_NORM.exists():
                img, meta = load_medical_image(SAMPLE_NORM, SAMPLE_NORM.name)
                _activate_scan(img, "Sample: Normal / No Pneumonia", meta)

    if st.session_state.validation_error is not None:
        st.divider()
        c_img, c_msg = st.columns([1, 1.5])
        with c_img:
            st.image(st.session_state.active_image, caption=f"Rejected Input: {st.session_state.image_name}", width=300)
        with c_msg:
            st.error("## Invalid Radiograph Input")
            st.warning(f"**Radiographic Input Validator:**\n\n{st.session_state.validation_error}")
            st.info(
                "Clinical Safety Gate: Incoming files are screened for radiographic grayscale contrast "
                "and thoracic aspect geometry before deep learning or quantum execution."
            )

    elif st.session_state.active_image is not None and st.session_state.live_results is not None:
        res = st.session_state.live_results
        cls_names = res["class_names"]
        unc = res["uncertainty"]

        st.divider()
        col_img, col_pred = st.columns([1, 1.55])
        with col_img:
            st.image(st.session_state.active_image, caption=f"Active Scan: {st.session_state.image_name}", width=320)
            if st.session_state.image_meta and st.session_state.image_meta.get("is_dicom"):
                m = st.session_state.image_meta
                st.caption(
                    f"DICOM Metadata | Modality: {m['modality']} | Photometric: {m['photometric']} | "
                    f"View: {m['view_position']} | Size: {m['dimensions']}"
                )

        with col_pred:
            st.subheader(f"2. Consensus Diagnosis & Epistemic Uncertainty ({res['mode']} Mode)")
            avg_probs = np.mean(
                [res["dense"]["probs"], res["vit"]["probs"], res["quantum"]["probs"]], axis=0
            )
            win_idx = int(np.argmax(avg_probs))
            final_class = cls_names[win_idx]
            final_conf = float(avg_probs[win_idx])

            if win_idx == 0:
                st.success(f"## Result: **{final_class.upper()}**")
            else:
                st.error(f"## Result: **{final_class.upper()} DETECTED**")

            active_models = [res["dense"], res["vit"], res["quantum"]]
            if res["param_matched"] is not None:
                active_models.append(res["param_matched"])
            agree_count = sum(1 for m in active_models if m["pred_idx"] == win_idx)
            total_models = len(active_models)

            if agree_count == total_models:
                st.success(f"**Model Consensus:** {agree_count} / {total_models} Models Agree (Unanimous)")
                agree_phrase = f"All {total_models} classical and quantum models unanimously agree on this finding."
            else:
                st.warning(f"**Model Consensus:** {agree_count} / {total_models} Models Agree — Review Disagreement in Tab 3")
                agree_phrase = f"{agree_count} of {total_models} models agree on this finding; inspect per-model breakdowns in Tab 3."

            review_phrase = (
                "High epistemic uncertainty was flagged, so radiologist verification is recommended."
                if unc["refer_to_radiologist"]
                else "Epistemic uncertainty is low, indicating a stable model prediction."
            )
            clinical_summary = (
                f"The ensemble classifies this radiograph as {final_class} with {final_conf:.1f}% confidence. "
                f"{agree_phrase} {review_phrase}"
            )
            st.markdown(f"**Clinical Summary:** {clinical_summary}")

            m1, m2, m3 = st.columns(3)
            m1.metric("Ensemble Confidence", f"{final_conf:.2f}%")
            m2.metric("MC Dropout Std (±)", f"±{unc['max_std']:.2f}%")
            m3.metric("Predictive Entropy", f"{unc['normalized_entropy']:.3f}")

            if unc["refer_to_radiologist"]:
                st.warning(f"**Uncertainty Gate:** {unc['status_label']}")
            else:
                st.info(f"**Uncertainty Gate:** {unc['status_label']}")

            report_html = _build_clinical_report_html(
                st.session_state.image_name,
                res,
                final_class,
                final_conf,
                agree_count,
                total_models,
                clinical_summary,
            )
            safe_stem = Path(st.session_state.image_name).stem.replace(" ", "_").replace(":", "")
            st.download_button(
                label="Download Clinical Summary (HTML)",
                data=report_html,
                file_name=f"clinical_summary_{safe_stem}.html",
                mime="text/html",
            )

            bar_colors = ["#10B981"] + ["#EF4444", "#F59E0B"][: len(cls_names) - 1]
            fig_prob = go.Figure(
                data=[
                    go.Bar(
                        x=cls_names,
                        y=avg_probs.tolist(),
                        error_y=dict(type="data", array=[s * 100.0 for s in unc["std_probs"]], visible=True),
                        marker_color=bar_colors,
                        text=[f"{v:.2f}%" for v in avg_probs],
                        textposition="auto",
                    )
                ]
            )
            fig_prob.update_layout(
                title=f"Live Consensus Probability Distribution with MC Dropout Error Bars ({st.session_state.image_name})",
                yaxis=dict(title="Probability (%)", range=[0, 108]),
                height=280,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_prob, use_container_width=True)
    else:
        st.info("Upload a chest X-ray (JPG/PNG/DICOM) or select a sample scan above to run live analysis.")

# ============================================================================
# TAB 2: DUAL VISUAL EXPLAINABILITY (GRAD-CAM + VIT ATTENTION)
# ============================================================================
with tab2:
    st.subheader("Dual Spatial Explainability: CNN Local Grad-CAM vs. ViT Global Self-Attention")
    st.caption(
        "Compares DenseNet-121 convolutional feature attribution (`features.norm5`) against "
        "12-layer Vision Transformer (ViT-B/16) CLS-to-patch attention rollout."
    )

    if st.session_state.live_results is not None and st.session_state.active_image is not None:
        res = st.session_state.live_results
        cache_key = (st.session_state.image_name, res["mode"])
        if cache_key not in st.session_state.xai_cache:
            if st.button("Generate Dual XAI Heatmaps (Grad-CAM & ViT Attention)", type="primary"):
                with st.spinner("Computing DenseNet-121 Grad-CAM and 12-Layer ViT Attention Rollout..."):
                    bundle = load_models(res["mode"])
                    tensor_x = TRANSFORM(st.session_state.active_image.convert("L")).unsqueeze(0).to(bundle["device"])
                    dense_probs = res["dense"]["probs"]
                    pathology_prob = float(max(0.0, min(1.0, 1.0 - dense_probs[0] / 100.0)))
                    pathology_cls = 1 if len(dense_probs) == 2 else 1 + int(np.argmax(dense_probs[1:]))
                    g_grid, _, t_cls = compute_densenet_gradcam(
                        bundle["densenet"],
                        tensor_x,
                        st.session_state.active_image,
                        target_class=pathology_cls,
                        alpha=heatmap_alpha,
                    )
                    v_grid, _ = compute_vit_attention_map(
                        bundle["vit"].vit, tensor_x, st.session_state.active_image, alpha=heatmap_alpha
                    )
                    st.session_state.xai_cache[cache_key] = {
                        "gradcam_grid": g_grid,
                        "vit_attn_grid": v_grid,
                        "target_class": res["class_names"][t_cls],
                        "pathology_prob": pathology_prob,
                    }
                    st.rerun()
            else:
                st.info("Click the button above to compute Grad-CAM and ViT Attention heatmaps on demand (lazy mode keeps Tab 1 uploads fast).")
        else:
            xai = st.session_state.xai_cache[cache_key]
            p_path = xai.get("pathology_prob", 1.0)
            weighted_grid = xai["gradcam_grid"] * p_path
            eff_alpha = heatmap_alpha * min(1.0, p_path * 1.15)
            gradcam_img = blend_heatmap_on_xray(
                st.session_state.active_image, weighted_grid, alpha=eff_alpha, cmap_name="jet"
            )
            vit_attn_img = blend_heatmap_on_xray(
                st.session_state.active_image, xai["vit_attn_grid"], alpha=heatmap_alpha, cmap_name="magma"
            )

            x1, x2, x3 = st.columns(3)
            with x1:
                st.markdown("#### 1. Original Radiograph")
                st.image(st.session_state.active_image, caption=st.session_state.image_name, use_container_width=True)
            with x2:
                st.markdown("#### 2. DenseNet-121 Grad-CAM (Pathology)")
                if p_path < 0.25:
                    g_caption = f"No {xai['target_class']} Opacity Localized (Pathology Prob: {p_path * 100:.1f}% — clear lung fields)"
                else:
                    g_caption = (
                        f"Pathology Target: {xai['target_class']} "
                        f"(Confidence-Weighted, P={p_path * 100:.1f}%, features.norm5)"
                    )
                st.image(
                    gradcam_img,
                    caption=g_caption,
                    use_container_width=True,
                )
            with x3:
                st.markdown("#### 3. ViT-B/16 Attention Rollout")
                st.image(
                    vit_attn_img,
                    caption=f"12-Layer CLS Self-Attention Rollout (14x14 patches, alpha={heatmap_alpha:.2f})",
                    use_container_width=True,
                )

            st.markdown(
                """
                <div style="margin-top: 8px; padding: 10px 14px; border-radius: 6px; border: 1px solid #374151;">
                  <div style="font-size: 13px; font-weight: 600; margin-bottom: 6px;">Heatmap Intensity Legend</div>
                  <div style="display: flex; align-items: center; gap: 10px; font-size: 12px;">
                    <span>Low Focus</span>
                    <div style="flex: 1; height: 12px; border-radius: 4px; background: linear-gradient(90deg, #00008B, #00BFFF, #ADFF2F, #FFD700, #FF0000);"></div>
                    <span>High Diagnostic Focus (Grad-CAM)</span>
                  </div>
                  <div style="display: flex; align-items: center; gap: 10px; font-size: 12px; margin-top: 6px;">
                    <span>Low Attention</span>
                    <div style="flex: 1; height: 12px; border-radius: 4px; background: linear-gradient(90deg, #000004, #51127C, #B63679, #FB8861, #FCFDBF);"></div>
                    <span>High Self-Attention (ViT Rollout)</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(
                "How to read these maps: DenseNet-121 Grad-CAM highlights localized lung opacities or consolidation driving the CNN decision, "
                "while ViT-B/16 Attention Rollout shows global patch relationships across both lung fields and the thoracic silhouette."
            )
    else:
        st.info("Load a valid chest radiograph in Tab 1 to generate live Grad-CAM and ViT attention maps.")

# ============================================================================
# TAB 3: LIVE MODEL & QUANTUM CIRCUIT COMPARATOR
# ============================================================================
with tab3:
    st.subheader("Live Classical vs. Parameter-Matched vs. Quantum Model Comparator")
    if st.session_state.live_results is not None:
        res = st.session_state.live_results
        cls_names = res["class_names"]

        cards = [
            ("DenseNet-121", "1,024-d CNN Baseline", res["dense"]),
            ("DenseNet + ViT-B/16", "1,792-d Fused Backbone", res["vit"]),
        ]
        if res["param_matched"] is not None:
            p_cnt = 99 if len(cls_names) == 3 else 90
            cards.append((f"{p_cnt}-Param Classical", "Parameter-Matched MLP", res["param_matched"]))
        cards.append(("8-Qubit Enhanced VQC", "Data Re-Uploading PennyLane", res["quantum"]))

        cols = st.columns(len(cards))
        for col, (title, sub, item) in zip(cols, cards):
            with col:
                st.markdown(f"#### {title}")
                st.caption(sub)
                if item["pred_idx"] == 0:
                    st.success(f"**{item['pred']}**")
                else:
                    st.error(f"**{item['pred']}**")
                st.metric("Confidence", f"{item['conf']:.2f}%")
                for cname, pval in zip(cls_names, item["probs"]):
                    st.markdown(f"- **{cname}:** `{pval:.2f}%`")
                st.caption(f"Latency: {item['latency']:.1f} ms")

        st.divider()
        fig_grp = go.Figure()
        bar_palette = ["#10B981", "#EF4444", "#F59E0B"]
        model_x = [c[0] for c in cards]
        for c_idx, cname in enumerate(cls_names):
            vals = [c[2]["probs"][c_idx] for c in cards]
            fig_grp.add_trace(
                go.Bar(
                    name=cname,
                    x=model_x,
                    y=vals,
                    marker_color=bar_palette[c_idx % len(bar_palette)],
                    text=[f"{v:.1f}%" for v in vals],
                    textposition="auto",
                )
            )
        fig_grp.update_layout(
            barmode="group",
            yaxis=dict(title="Probability (%)", range=[0, 108]),
            title=f"Live Model Probability Comparison ({st.session_state.image_name})",
            height=340,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_grp, use_container_width=True)

        st.divider()
        st.subheader("Live 8-Qubit Hilbert State & PennyLane Quantum Circuit")
        q_col1, q_col2 = st.columns([1, 1.1])
        angles_deg = [float(v * 180.0) for v in res["z_8d"]]
        expvals = [float(v) for v in res["q_expvals"]]
        qubits = [f"q{i}" for i in range(len(angles_deg))]

        with q_col1:
            fig_ang = go.Figure()
            fig_ang.add_trace(
                go.Bar(
                    name="Rotation Angle Ry (deg)",
                    x=qubits,
                    y=angles_deg,
                    marker_color="#3B82F6",
                    text=[f"{a:.1f}°" for a in angles_deg],
                    textposition="auto",
                )
            )
            fig_ang.update_layout(
                title="8-Dim Compressed Bottleneck Rotation Angles Ry(theta_i)",
                yaxis=dict(title="Angle (degrees)", range=[-195, 195]),
                height=300,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_ang, use_container_width=True)

        with q_col2:
            fig_exp = go.Figure()
            fig_exp.add_trace(
                go.Bar(
                    name="Pauli-Z Expectation <Z_i>",
                    x=qubits[: len(expvals)],
                    y=expvals,
                    marker_color="#8B5CF6",
                    text=[f"{e:.3f}" for e in expvals],
                    textposition="auto",
                )
            )
            fig_exp.update_layout(
                title="Measured Pauli-Z Expectation Values <Z_i> in [-1, 1]",
                yaxis=dict(title="<Z_i>", range=[-1.15, 1.15]),
                height=300,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(fig_exp, use_container_width=True)

        if res.get("q_contrib") is not None:
            q_contrib = [float(v) for v in res["q_contrib"]]
            contrib_colors = ["#10B981" if v >= 0 else "#EF4444" for v in q_contrib]
            fig_contrib = go.Figure(
                data=[
                    go.Bar(
                        name="Signed Qubit Contribution",
                        x=qubits[: len(q_contrib)],
                        y=q_contrib,
                        marker_color=contrib_colors,
                        text=[f"{v:+.3f}" for v in q_contrib],
                        textposition="auto",
                    )
                ]
            )
            fig_contrib.update_layout(
                title=f"Signed Qubit Decision Contribution (w_i * <Z_i>) Toward Predicted Class: {res['quantum']['pred']}",
                yaxis=dict(title="Logit Contribution"),
                height=290,
                margin=dict(l=20, r=20, t=42, b=20),
            )
            st.plotly_chart(fig_contrib, use_container_width=True)
            st.caption(
                "Green bars indicate qubits pushing the quantum classifier toward the predicted class; "
                "red bars indicate qubits pushing against it."
            )

        with st.expander("View Live Parameterized 8-Qubit PennyLane VQC Circuit Diagram", expanded=False):
            if st.button("Render Live 8-Qubit Circuit Diagram"):
                with st.spinner("Rendering PennyLane 8-qubit circuit..."):
                    bundle = load_models(res["mode"])
                    fig_circ = render_vqc_circuit_figure(bundle["vqc"], torch.tensor(res["z_8d"]))
                    st.pyplot(fig_circ, use_container_width=True)
                    plt.close(fig_circ)
    else:
        st.info("Load a valid chest radiograph in Tab 1 to activate the live model and quantum circuit comparator.")

# ============================================================================
# TAB 4: SCIENTIFIC BENCHMARKS, NISQ NOISE & STATISTICS
# ============================================================================
with tab4:
    st_bench, st_quant, st_clin, st_xai = st.tabs([
        "Benchmarks (Binary & 3-Class)",
        "Quantum Theory & NISQ",
        "Clinical Triage & Domain Shift",
        "XAI & Latent Space",
    ])

    with st_bench:
        st.subheader("1. Binary Classification Benchmark")
        p2_bin_csv = TABLES_DIR / "phase2_master_benchmark_table.csv"
        p1_bin_csv = TABLES_DIR / "master_benchmark_table.csv"
        if p2_bin_csv.exists():
            st.dataframe(pd.read_csv(p2_bin_csv), use_container_width=True, hide_index=True)
        elif p1_bin_csv.exists():
            st.dataframe(pd.read_csv(p1_bin_csv), use_container_width=True, hide_index=True)

        p2_bin_fig = FIGURES_DIR / "phase2_master_benchmark_comparison.png"
        p1_bin_fig = FIGURES_DIR / "master_benchmark_comparison.png"
        if p2_bin_fig.exists():
            st.image(str(p2_bin_fig), caption="Binary Classification Benchmark Comparison", use_container_width=True)
        elif p1_bin_fig.exists():
            st.image(str(p1_bin_fig), caption="Master Benchmark Comparison", use_container_width=True)

        st.divider()
        st.subheader("2. 3-Class Clinical Subtyping (Normal vs. Bacterial vs. Viral)")
        p2_3c_csv = TABLES_DIR / "phase2_3class_benchmark_table.csv"
        p2_3c_fig = FIGURES_DIR / "phase2_3class_benchmark_comparison.png"
        if p2_3c_csv.exists():
            st.dataframe(pd.read_csv(p2_3c_csv), use_container_width=True, hide_index=True)
            if p2_3c_fig.exists():
                st.image(str(p2_3c_fig), caption="3-Class Subtyping Performance Across Architectures", use_container_width=True)
        else:
            st.caption("3-Class benchmark artifacts will appear here once `python -m experiments.run_experiment --stage 3class` finishes.")

    with st_quant:
        st.subheader("1. Fourier Frequency Scaling & Entanglement Topology Ablation")
        q_abl_csv = TABLES_DIR / "quantum_entanglement_fourier_ablation.csv"
        q_abl_fig = FIGURES_DIR / "quantum_entanglement_fourier_ablation.png"
        if q_abl_csv.exists():
            st.dataframe(pd.read_csv(q_abl_csv), use_container_width=True, hide_index=True)
        if q_abl_fig.exists():
            st.image(str(q_abl_fig), caption="Effect of Trainable Fourier Frequencies & Entanglement Topology (0-CNOT vs. Ring vs. Multi-Range)", use_container_width=True)

        st.divider()
        st.subheader("2. Quantum Expressibility, Meyer-Wallach Entanglement (Q) & Gradient Variance")
        q_expr_csv = TABLES_DIR / "quantum_expressibility_entanglement.csv"
        q_expr_fig = FIGURES_DIR / "fig_quantum_expressibility_entanglement.png"
        if q_expr_csv.exists():
            st.dataframe(pd.read_csv(q_expr_csv), use_container_width=True, hide_index=True)
        if q_expr_fig.exists():
            st.image(str(q_expr_fig), caption="Fidelity Distribution vs. Haar Measure and Entanglement–Expressibility Trade-off", use_container_width=True)

        st.divider()
        st.subheader("3. NISQ Noise Simulation (ZNE) & Finite-Shot QPU Convergence")
        nisq_fig = FIGURES_DIR / "nisq_noise_zne_dataset_A.png"
        shot_fig = FIGURES_DIR / "quantum_finite_shot_benchmark.png"
        if nisq_fig.exists():
            st.image(str(nisq_fig), caption="8-Qubit VQC Under Depolarizing, Bit-Flip & Amplitude-Damping Noise + ZNE", use_container_width=True)
        if shot_fig.exists():
            st.image(str(shot_fig), caption="Finite-Shot Projective Sampling Convergence (16 to 4,096 Shots vs. Analytic)", use_container_width=True)

    with st_clin:
        st.subheader("1. Clinical Selective Prediction (Uncertainty-Based Radiologist Triage)")
        triage_csv = TABLES_DIR / "clinical_triage_risk_coverage.csv"
        triage_fig = FIGURES_DIR / "fig_clinical_triage_risk_coverage.png"
        if triage_csv.exists():
            st.dataframe(pd.read_csv(triage_csv), use_container_width=True, hide_index=True)
        if triage_fig.exists():
            st.image(str(triage_fig), caption="Risk–Coverage Triage Curves (Dataset B Binary & Dataset A 3-Class)", use_container_width=True)

        st.divider()
        st.subheader("2. Cross-Cohort Domain Shift (Pediatric Kermany vs. Adult RSNA)")
        cc_csv = TABLES_DIR / "cross_cohort_kermany_rsna.csv"
        cc_fig = FIGURES_DIR / "fig_cross_cohort_domain_shift.png"
        if cc_csv.exists():
            st.dataframe(pd.read_csv(cc_csv), use_container_width=True, hide_index=True)
        if cc_fig.exists():
            st.image(str(cc_fig), caption="Mixed-Domain Cohort Breakdown and Zero-Shot Pediatric-to-Adult Transfer", use_container_width=True)

        cal_fig = FIGURES_DIR / "phase2_calibration_reliability.png"
        if cal_fig.exists():
            st.divider()
            st.subheader("3. Probabilistic Calibration & Reliability")
            st.image(str(cal_fig), caption="Probabilistic Calibration & Reliability Diagrams", use_container_width=True)

    with st_xai:
        xai_faith_fig = FIGURES_DIR / "fig_xai_faithfulness_curves.png"
        xai_panel = FIGURES_DIR / "fig_xai_qualitative_panel.png"
        latent_fig = FIGURES_DIR / "fig_latent_space_tsne_pca.png"
        comp_cm_fig = FIGURES_DIR / "fig_composite_confusion_matrices.png"

        if xai_faith_fig.exists():
            st.subheader("1. Quantitative XAI Faithfulness (Deletion & Insertion AUC)")
            st.image(str(xai_faith_fig), caption="Deletion & Insertion Faithfulness Curves (Grad-CAM vs. ViT Attention vs. Random)", use_container_width=True)
        if xai_panel.exists():
            st.divider()
            st.subheader("2. Qualitative Dual XAI Panel (Normal, Bacterial & Viral)")
            st.image(str(xai_panel), caption="DenseNet-121 Grad-CAM vs. ViT-B/16 Attention Rollout Across Clinical Classes", use_container_width=True)
        if latent_fig.exists():
            st.divider()
            st.subheader("3. 8-Dim Latent Space Separability (t-SNE & PCA)")
            st.image(str(latent_fig), caption="8-Dim Compressed Latent Space Separability (t-SNE & PCA)", use_container_width=True)
        if comp_cm_fig.exists():
            st.divider()
            st.subheader("4. Composite Confusion Matrices")
            st.image(str(comp_cm_fig), caption="Composite Confusion Matrices Across Binary and 3-Class Quantum Classifiers", use_container_width=True)
