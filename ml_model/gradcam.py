"""Grad-CAM explainability module for NeuroAssist AI (Member 2).

Visualizes regions that influenced the model's prediction by computing
Gradient-weighted Class Activation Mapping on the final convolutional layer.

IMPORTANT:
- Gradients remain ENABLED during Grad-CAM generation (even though model is in eval mode).
- Grad-CAM highlights model attention only. It must NOT be described as a confirmed
  tumor location, tumor boundary, or medical segmentation.
- Original input MRI images are preserved untouched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ml_model.config import HEATMAPS_DIR
from ml_model.models import get_gradcam_target_layers

GRADCAM_DISCLAIMER = (
    "Model attention visualization (Grad-CAM) — NOT a confirmed tumor boundary, "
    "location, or medical segmentation. Radiologist verification required."
)


def _compute_cam_pytorch_hooks(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    """Pure-PyTorch Grad-CAM fallback using forward/backward hooks."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module: torch.nn.Module, _inp: Any, out: torch.Tensor) -> None:
        activations.append(out.detach())

    def bwd_hook(_module: torch.nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            inp = input_tensor.clone().detach().requires_grad_(True)
            logits = model(inp)
            score = logits[0, target_class]
            score.backward()

        if not activations or not gradients:
            raise RuntimeError("Grad-CAM hooks failed to capture activations/gradients.")

        acts = activations[0][0]      # (C, H', W')
        grads = gradients[0][0]       # (C, H', W')
        weights = grads.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
        cam = (weights * acts).sum(dim=0)
        cam = F.relu(cam)
        cam_np = cam.cpu().numpy().astype(np.float32)
        cam_max = float(cam_np.max())
        if cam_max > 0:
            cam_np = (cam_np - float(cam_np.min())) / max(cam_max - float(cam_np.min()), 1e-8)
        return cam_np
    finally:
        h_fwd.remove()
        h_bwd.remove()


def _compute_cam_array(
    model: torch.nn.Module,
    target_layers: list[torch.nn.Module],
    input_tensor: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    """Compute normalized 2D Grad-CAM map in [0, 1] using pytorch-grad-cam if available."""
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        with torch.enable_grad():
            with GradCAM(model=model, target_layers=target_layers) as cam_engine:
                targets = [ClassifierOutputTarget(target_class)]
                grayscale_cam = cam_engine(input_tensor=input_tensor, targets=targets)[0]
        grayscale_cam = np.clip(np.asarray(grayscale_cam, dtype=np.float32), 0.0, 1.0)
        return grayscale_cam
    except ImportError:
        return _compute_cam_pytorch_hooks(model, target_layers[-1], input_tensor, target_class)


def _resize_cam_to_image(cam: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize CAM heatmap to exact original MRI dimensions (H, W)."""
    cam_uint8 = np.uint8(np.clip(cam, 0.0, 1.0) * 255.0)
    resized = Image.fromarray(cam_uint8, mode="L").resize((width, height), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _apply_jet_colormap(cam_01: np.ndarray) -> np.ndarray:
    """Apply jet colormap returning RGB float array in [0, 1] (no cv2 dependency required)."""
    cmap = plt.get_cmap("jet")
    return cmap(np.clip(cam_01, 0.0, 1.0))[:, :, :3].astype(np.float32)


def _fallback_validate_and_load_image(image_path: Path) -> Image.Image:
    from PIL import ImageOps

    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("L").convert("RGB")


def generate_gradcam(
    image_path: str | Path,
    output_path: str | Path | None = None,
    bundle: dict[str, Any] | None = None,
    weights_path: str | Path | None = None,
    device: str = "auto",
    target_class: int | None = None,
    alpha: float = 0.42,
    model: torch.nn.Module | None = None,
    api_classes: list[str] | None = None,
    transform: Any | None = None,
) -> dict[str, Any]:
    """Generate and save a 3-panel Grad-CAM visualization for a brain MRI image.

    Supports either a pre-loaded ``bundle`` dict or direct ``model`` + ``device``.
    """
    if bundle is None and model is not None:
        exec_device = torch.device(device) if not isinstance(device, torch.device) else device
        classes = api_classes or ["glioma", "meningioma", "notumor", "pituitary"]
        if transform is None:
            mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

            def _default_transform(pil_img: Image.Image) -> torch.Tensor:
                resized = pil_img.convert("RGB").resize((224, 224), resample=Image.Resampling.BILINEAR)
                arr = np.asarray(resized, dtype=np.float32) / 255.0
                arr = (arr - mean) / std
                return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

            transform = _default_transform
        bundle = {
            "model": model,
            "device": exec_device,
            "api_classes": classes,
            "transform": transform,
        }
    elif bundle is None:
        from ml_model.predict import load_model

        bundle = load_model(weights_path=weights_path, device=device)

    model = bundle["model"]
    exec_device = bundle["device"]
    api_classes = bundle["api_classes"]
    transform = bundle["transform"]

    src_path = Path(image_path)
    try:
        from ml_model.predict import validate_and_load_image

        orig_rgb = validate_and_load_image(src_path)
    except ImportError:
        orig_rgb = _fallback_validate_and_load_image(src_path)
    orig_w, orig_h = orig_rgb.size
    orig_np = np.asarray(orig_rgb, dtype=np.float32) / 255.0

    input_tensor = transform(orig_rgb).unsqueeze(0).to(exec_device)

    # First obtain predicted class & score
    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    pred_idx = int(probs.argmax())
    pred_class = api_classes[pred_idx]
    pred_score = float(probs[pred_idx])
    explain_idx = pred_idx if target_class is None else int(target_class)

    if not (0 <= explain_idx < len(api_classes)):
        raise ValueError(f"target_class {explain_idx} out of range [0, {len(api_classes) - 1}]")

    target_layers = get_gradcam_target_layers(model)

    try:
        raw_cam = _compute_cam_array(model, target_layers, input_tensor, explain_idx)
        cam_resized = _resize_cam_to_image(raw_cam, width=orig_w, height=orig_h)
        heatmap_rgb = _apply_jet_colormap(cam_resized)
        overlay = np.clip((1.0 - alpha) * orig_np + alpha * heatmap_rgb, 0.0, 1.0)
    except Exception as exc:
        raise RuntimeError(f"Grad-CAM generation failed for '{src_path}': {exc}") from exc

    if output_path is None:
        HEATMAPS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = HEATMAPS_DIR / f"{src_path.stem}_gradcam.png"
    else:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    axes[0].imshow(orig_np)
    axes[0].set_title(f"Original MRI ({orig_w}x{orig_h})")
    axes[0].axis("off")

    axes[1].imshow(heatmap_rgb)
    axes[1].set_title(f"Grad-CAM Heatmap ({api_classes[explain_idx]})")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title(f"Overlay | Pred: {pred_class} ({pred_score:.3f})")
    axes[2].axis("off")

    fig.suptitle(GRADCAM_DISCLAIMER, fontsize=9, y=0.02, color="#444444")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "image_id": src_path.stem,
        "heatmap_path": str(out_path),
        "predicted_class": pred_class,
        "prediction_score": round(pred_score, 6),
        "target_class_explained": api_classes[explain_idx],
        "original_dimensions": [orig_w, orig_h],
        "disclaimer": GRADCAM_DISCLAIMER,
    }


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM visualization for a brain MRI image.")
    parser.add_argument("--image", required=True, help="Path to MRI image file.")
    parser.add_argument("--output", default=None, help="Output PNG path inside outputs/heatmaps/.")
    parser.add_argument("--weights", default=None, help="Optional path to .pth checkpoint.")
    parser.add_argument("--target-class", type=int, default=None, help="Optional class index (0..3).")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    args = parser.parse_args()

    result = generate_gradcam(
        image_path=args.image,
        output_path=args.output,
        weights_path=args.weights,
        device=args.device,
        target_class=args.target_class,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    _cli()
