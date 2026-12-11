"""
Phase 2 - Step 6: Clinical Explainability, Quantum Circuit Visualization,
Monte Carlo Dropout Uncertainty, and Native DICOM (.dcm) Ingestion.

Provides:
  1. DenseNet-121 Grad-CAM (`features.norm5` spatial feature attribution)
  2. ViT-B/16 Self-Attention Rollout (12-layer CLS-to-patch global focus map)
  3. Live PennyLane 8-Qubit Circuit Diagram (`qml.draw_mpl`) & Angle Embedding data
  4. Monte Carlo Dropout epistemic uncertainty quantification
  5. Native DICOM (.dcm) radiological windowing & polarity handling
"""
import io
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
import pydicom
import torch
import torch.nn as nn
import torch.nn.functional as F
import pennylane as qml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm


# ============================================================================
# 1. NATIVE DICOM (.DCM) & STANDARD IMAGE INGESTION
# ============================================================================
def load_medical_image(file_obj, filename: str = "") -> tuple[Image.Image, dict]:
    """
    Loads JPG/PNG or native DICOM (.dcm) into an 8-bit PIL Image (RGB/L compatible)
    with anonymized DICOM metadata when applicable.
    """
    is_dcm = filename.lower().endswith(".dcm")
    raw_bytes = file_obj.read() if hasattr(file_obj, "read") else Path(file_obj).read_bytes()
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)

    # Also detect DICM magic header at byte offset 128
    if not is_dcm and len(raw_bytes) > 132 and raw_bytes[128:132] == b"DICM":
        is_dcm = True

    if not is_dcm:
        img = Image.open(io.BytesIO(raw_bytes))
        meta = {"format": img.format or "IMAGE", "dimensions": f"{img.size[0]}x{img.size[1]}", "is_dicom": False}
        return img, meta

    ds = pydicom.dcmread(io.BytesIO(raw_bytes))
    arr = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    arr = arr * slope + intercept

    # Radiological windowing (use WindowCenter/WindowWidth if present, else 1st-99th percentile)
    wc = getattr(ds, "WindowCenter", None)
    ww = getattr(ds, "WindowWidth", None)
    if wc is not None and ww is not None:
        wc_val = float(wc[0]) if isinstance(wc, pydicom.multival.MultiValue) else float(wc)
        ww_val = float(ww[0]) if isinstance(ww, pydicom.multival.MultiValue) else float(ww)
        lo, hi = wc_val - ww_val / 2.0, wc_val + ww_val / 2.0
        arr = np.clip(arr, lo, hi)
    else:
        lo, hi = float(np.percentile(arr, 1.0)), float(np.percentile(arr, 99.0))
        if hi > lo:
            arr = np.clip(arr, lo, hi)

    denom = float(arr.max() - arr.min())
    norm = (arr - arr.min()) / denom if denom > 1e-6 else np.zeros_like(arr)

    # Invert MONOCHROME1 radiographs where low density (air) has high pixel values
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    if photometric.upper() == "MONOCHROME1":
        norm = 1.0 - norm

    uint8_arr = (norm * 255.0).clip(0, 255).astype(np.uint8)
    if uint8_arr.ndim == 3:
        uint8_arr = uint8_arr[..., 0]
    pil_img = Image.fromarray(uint8_arr, mode="L")

    meta = {
        "format": "DICOM",
        "is_dicom": True,
        "modality": str(getattr(ds, "Modality", "CR/DX")),
        "photometric": photometric,
        "dimensions": f"{pil_img.size[0]}x{pil_img.size[1]}",
        "view_position": str(getattr(ds, "ViewPosition", "PA/AP")),
    }
    return pil_img, meta


# ============================================================================
# 2. HEATMAP BLENDING HELPER
# ============================================================================
def blend_heatmap_on_xray(
    base_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    cmap_name: str = "jet",
) -> Image.Image:
    """Upsamples a 2D heatmap in [0, 1] to base_image size and blends with colormap."""
    gray_rgb = np.asarray(base_image.convert("L").convert("RGB"), dtype=np.float32) / 255.0
    h, w = gray_rgb.shape[:2]

    hm_tensor = torch.from_numpy(heatmap).float().unsqueeze(0).unsqueeze(0)
    hm_up = F.interpolate(hm_tensor, size=(h, w), mode="bicubic", align_corners=False)
    hm_np = hm_up.squeeze().numpy().clip(0.0, 1.0)

    colored = matplotlib.colormaps[cmap_name](hm_np)[..., :3].astype(np.float32)
    blended = ((1.0 - alpha) * gray_rgb + alpha * colored).clip(0.0, 1.0)
    return Image.fromarray((blended * 255.0).astype(np.uint8))


# ============================================================================
# 3. DENSENET-121 GRAD-CAM (features.norm5)
# ============================================================================
def compute_densenet_gradcam(
    densenet_model: nn.Module,
    input_tensor: torch.Tensor,
    base_image: Image.Image,
    target_class: int | None = None,
    alpha: float = 0.45,
) -> tuple[np.ndarray, Image.Image, int]:
    """
    Computes Grad-CAM on `densenet_model.features.norm5` for `(1, 3, 224, 224)` input.
    Returns (heatmap_7x7_norm, blended_pil_image, target_class_used).
    """
    densenet_model.eval()
    activations = []
    gradients = []

    target_layer = densenet_model.features.norm5

    def _fwd_hook(_module, _inp, out):
        activations.append(out)
        out.register_hook(lambda grad: gradients.append(grad))

    handle = target_layer.register_forward_hook(_fwd_hook)
    try:
        x = input_tensor.detach().clone().requires_grad_(True)
        densenet_model.zero_grad()
        logits = densenet_model(x)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())
        score = logits[0, target_class]
        score.backward()

        act = activations[0].detach()[0]   # (1024, 7, 7)
        grad = gradients[0].detach()[0]    # (1024, 7, 7)
        weights = grad.mean(dim=(1, 2), keepdim=True)  # (1024, 1, 1)
        cam = F.relu((weights * act).sum(dim=0))       # (7, 7)
        cam_np = cam.cpu().numpy()
        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max - c_min > 1e-8:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np)
    finally:
        handle.remove()
        densenet_model.zero_grad()

    overlay = blend_heatmap_on_xray(base_image, cam_np, alpha=alpha, cmap_name="jet")
    return cam_np, overlay, target_class


# ============================================================================
# 4. VISION TRANSFORMER (ViT-B/16) SELF-ATTENTION ROLLOUT
# ============================================================================
def compute_vit_attention_map(
    vit_backbone: nn.Module,
    input_tensor: torch.Tensor,
    base_image: Image.Image,
    alpha: float = 0.45,
) -> tuple[np.ndarray, Image.Image]:
    """
    Computes 12-layer Self-Attention Rollout across torchvision ViT-B/16 encoder blocks,
    extracting CLS-to-patch global attention (14 x 14) without modifying model weights.
    """
    vit_backbone.eval()
    attn_matrices = []
    handles = []

    # Monkey-patch forward on each block's self_attention temporarily to request need_weights=True
    orig_forwards = []
    for layer in vit_backbone.encoder.layers:
        mha = layer.self_attention
        orig_fwd = mha.forward
        orig_forwards.append((mha, orig_fwd))

        def _make_patched(orig_fn):
            def _patched(query, key, value, **kwargs):
                kwargs["need_weights"] = True
                kwargs["average_attn_weights"] = True
                out, weights = orig_fn(query, key, value, **kwargs)
                attn_matrices.append(weights.detach().cpu())
                return out, weights
            return _patched

        mha.forward = _make_patched(orig_fwd)

    try:
        with torch.no_grad():
            _ = vit_backbone(input_tensor)
    finally:
        for mha, orig_fwd in orig_forwards:
            mha.forward = orig_fwd
        for h in handles:
            h.remove()

    # Rollout across all 12 layers with residual connection I: R = prod(0.5 * A + 0.5 * I)
    n_tokens = attn_matrices[0].shape[-1]  # 197 (1 CLS + 196 patches)
    eye = torch.eye(n_tokens)
    rollout = eye.clone()
    for attn in attn_matrices:
        a = attn[0]  # (197, 197)
        a_res = 0.5 * a + 0.5 * eye
        a_res = a_res / a_res.sum(dim=-1, keepdim=True)
        rollout = a_res @ rollout

    cls_to_patches = rollout[0, 1:].numpy()  # (196,)
    grid_size = int(math.isqrt(len(cls_to_patches)))
    grid = cls_to_patches.reshape(grid_size, grid_size)
    g_min, g_max = float(grid.min()), float(grid.max())
    if g_max - g_min > 1e-8:
        grid = (grid - g_min) / (g_max - g_min)
    else:
        grid = np.zeros_like(grid)

    overlay = blend_heatmap_on_xray(base_image, grid, alpha=alpha, cmap_name="magma")
    return grid, overlay


# ============================================================================
# 5. PENNYLANE 8-QUBIT CIRCUIT VISUALIZATION
# ============================================================================
def render_vqc_circuit_figure(vqc_model: nn.Module, z_8d: torch.Tensor):
    """Renders the live 8-qubit PennyLane VQC diagram with the scan's encoded angles."""
    inputs_1d = z_8d.detach().cpu().view(-1).float()
    drawer = qml.draw_mpl(vqc_model.vqc_layer.qnode, decimals=2)
    if hasattr(vqc_model.vqc_layer, "freq_scales"):
        fig, _ = drawer(
            inputs_1d,
            vqc_model.vqc_layer.weights.detach().cpu().float(),
            vqc_model.vqc_layer.freq_scales.detach().cpu().float(),
            vqc_model.vqc_layer.final_ry.detach().cpu().float(),
        )
    else:
        weights = vqc_model.vqc_layer.weights.detach().cpu().float()
        fig, _ = drawer(inputs_1d, weights)
    return fig


# ============================================================================
# 6. MONTE CARLO DROPOUT UNCERTAINTY QUANTIFICATION
# ============================================================================
def compute_mc_dropout_uncertainty(
    model: nn.Module,
    input_tensor: torch.Tensor,
    n_passes: int = 15,
) -> dict:
    """
    Runs T stochastic forward passes with Dropout layers active (BatchNorm frozen in eval)
    to estimate predictive mean, standard deviation, and normalized predictive entropy.
    """
    model.eval()
    dropout_layers = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    for d in dropout_layers:
        d.train()

    probs_list = []
    try:
        with torch.no_grad():
            for _ in range(n_passes):
                logits = model(input_tensor)
                probs_list.append(torch.softmax(logits.float(), dim=1)[0].cpu().numpy())
    finally:
        for d in dropout_layers:
            d.eval()

    probs_arr = np.stack(probs_list, axis=0)  # (T, C)
    mean_p = probs_arr.mean(axis=0)
    std_p = probs_arr.std(axis=0)
    num_classes = mean_p.shape[0]

    eps = 1e-8
    entropy = float(-np.sum(mean_p * np.log(mean_p + eps)))
    norm_entropy = float(entropy / math.log(num_classes))
    max_std = float(std_p.max())

    refer = bool(norm_entropy > 0.55 or max_std > 0.12)
    return {
        "mean_probs": mean_p.tolist(),
        "std_probs": std_p.tolist(),
        "max_std": round(max_std * 100.0, 2),
        "normalized_entropy": round(norm_entropy, 4),
        "refer_to_radiologist": refer,
        "status_label": "HIGH UNCERTAINTY — REFER TO RADIOLOGIST" if refer else "LOW UNCERTAINTY — CONFIDENT PREDICTION",
    }
