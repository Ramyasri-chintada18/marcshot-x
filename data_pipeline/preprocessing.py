"""Image preprocessing and conservative medical-safe augmentation utilities.

Designed for ResNet18 (224x224, 3-channel RGB, ImageNet normalization) while
preserving MRI aspect ratio via symmetric zero-padding (letterboxing).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from data_pipeline.config import load_preprocessing_config


class LetterboxResize:
    """Resize a PIL image to target size while preserving aspect ratio via padding.

    MRI slices typically sit on a black background, so symmetric padding with
    value 0 avoids distorting brain anatomy or tumor aspect ratios.
    """

    def __init__(
        self,
        size: tuple[int, int] = (224, 224),
        fill: int | tuple[int, int, int] = 0,
        interpolation: Image.Resampling = Image.Resampling.BILINEAR,
    ) -> None:
        self.size = (int(size[0]), int(size[1]))  # (height, width)
        self.fill = fill
        self.interpolation = interpolation

    def __call__(self, img: Image.Image) -> Image.Image:
        target_h, target_w = self.size
        src_w, src_h = img.size

        if src_w <= 0 or src_h <= 0:
            raise ValueError(f"Invalid image dimensions: {img.size}")

        # Exact no-op fast path when already resized (e.g., loading processed PNGs).
        if src_w == target_w and src_h == target_h:
            return img

        scale = min(target_w / src_w, target_h / src_h)
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))

        resized = img.resize((new_w, new_h), resample=self.interpolation)
        fill_value = (self.fill, self.fill, self.fill) if isinstance(self.fill, int) and img.mode == "RGB" else self.fill
        canvas = Image.new(img.mode, (target_w, target_h), color=fill_value)
        paste_x = (target_w - new_w) // 2
        paste_y = (target_h - new_h) // 2
        canvas.paste(resized, (paste_x, paste_y))
        return canvas

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(size={self.size}, fill={self.fill}, "
            f"interpolation={self.interpolation.name})"
        )


def _get_interpolation(name: str) -> Image.Resampling:
    mapping = {
        "nearest": Image.Resampling.NEAREST,
        "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC,
        "lanczos": Image.Resampling.LANCZOS,
    }
    key = name.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported interpolation '{name}'. Choose from {list(mapping)}")
    return mapping[key]


def load_mri_image(image_path: str | Path) -> Image.Image:
    """Safely load an MRI image and standardize to 3-channel grayscale-replicated RGB.

    Converting to luminance ('L') first and then to 'RGB' guarantees consistent
    channel intensity across mixed grayscale (L), RGB, RGBA, or palette inputs
    without discarding diagnostic contrast.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img.load()
        grayscale = img.convert("L")
        rgb = grayscale.convert("RGB")
    return rgb


def get_normalization_stats() -> tuple[list[float], list[float]]:
    """Return normalization mean and std from preprocessing_config.json."""
    cfg = load_preprocessing_config()
    norm = cfg["normalization"]
    return list(norm["mean"]), list(norm["std"])


def get_image_size() -> tuple[int, int]:
    """Return target (height, width) from preprocessing_config.json."""
    cfg = load_preprocessing_config()
    h, w = cfg["image_size"]
    return int(h), int(w)


def get_eval_transforms(
    image_size: tuple[int, int] | None = None,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> transforms.Compose:
    """Deterministic preprocessing pipeline for validation, test, and inference."""
    cfg = load_preprocessing_config()
    if image_size is None:
        image_size = get_image_size()
    if mean is None or std is None:
        cfg_mean, cfg_std = get_normalization_stats()
        mean = cfg_mean if mean is None else mean
        std = cfg_std if std is None else std

    interpolation = _get_interpolation(cfg["interpolation"])
    pad_fill = int(cfg["padding_fill_value"])

    return transforms.Compose(
        [
            LetterboxResize(size=image_size, fill=pad_fill, interpolation=interpolation),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def get_train_transforms(
    image_size: tuple[int, int] | None = None,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> transforms.Compose:
    """Conservative augmentation + deterministic preprocessing for training ONLY.

    Applies:
    - Aspect-ratio-preserving resize to 224x224
    - Small rotation (+/- 10 deg) and small translation (+/- 5%)
    - Mild brightness and contrast jitter (+/- 10%)
    - Tensor conversion [0, 1] and ImageNet normalization

    Explicitly avoids flips, shear, and arbitrary crops that may distort
    anatomical laterality or tumor margins.
    """
    cfg = load_preprocessing_config()
    aug = cfg["training_augmentation"]
    if image_size is None:
        image_size = get_image_size()
    if mean is None or std is None:
        cfg_mean, cfg_std = get_normalization_stats()
        mean = cfg_mean if mean is None else mean
        std = cfg_std if std is None else std

    interpolation = _get_interpolation(cfg["interpolation"])
    pad_fill = int(cfg["padding_fill_value"])

    return transforms.Compose(
        [
            LetterboxResize(size=image_size, fill=pad_fill, interpolation=interpolation),
            transforms.RandomAffine(
                degrees=float(aug["rotation_degrees"]),
                translate=(float(aug["translate"][0]), float(aug["translate"][1])),
                fill=pad_fill,
            ),
            transforms.ColorJitter(
                brightness=float(aug["brightness"]),
                contrast=float(aug["contrast"]),
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def preprocess_for_inference(image_path: str | Path) -> torch.Tensor:
    """Load and preprocess a single MRI image into a batched tensor (1, 3, H, W)."""
    img = load_mri_image(image_path)
    tensor = get_eval_transforms()(img)
    return tensor.unsqueeze(0)


def save_letterboxed_image(source_path: str | Path, destination_path: str | Path) -> tuple[int, int]:
    """Save a deterministic grayscale-replicated, letterboxed 224x224 PNG image."""
    cfg = load_preprocessing_config()
    image_size = get_image_size()
    interpolation = _get_interpolation(cfg["interpolation"])
    pad_fill = int(cfg["padding_fill_value"])

    img = load_mri_image(source_path)
    resized = LetterboxResize(size=image_size, fill=pad_fill, interpolation=interpolation)(img)

    dst = Path(destination_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    resized.save(dst, format="PNG", optimize=False)
    return resized.size  # (width, height)


def denormalize_tensor(
    tensor: torch.Tensor,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> np.ndarray:
    """Convert a normalized (C, H, W) tensor back to uint8-ready (H, W, C) float [0, 1]."""
    if mean is None or std is None:
        cfg_mean, cfg_std = get_normalization_stats()
        mean = cfg_mean if mean is None else mean
        std = cfg_std if std is None else std

    mean_t = torch.tensor(list(mean), dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
    std_t = torch.tensor(list(std), dtype=tensor.dtype, device=tensor.device).view(-1, 1, 1)
    restored = tensor.detach().cpu() * std_t + mean_t
    restored = restored.clamp(0.0, 1.0)
    return restored.permute(1, 2, 0).numpy()
