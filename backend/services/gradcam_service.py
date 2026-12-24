"""Grad-CAM visualization integration service.

Dynamically integrates Member 2's ``ml_model.gradcam`` module when present.
Saves heatmaps inside ``outputs/heatmaps/`` and clearly labels them as model
attention visualizations rather than confirmed tumor boundaries.
"""

from __future__ import annotations

import importlib
import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
from PIL import Image

from backend.config import PROJECT_ROOT, Settings, get_settings
from backend.services.model_service import ModelService
from backend.utils.exceptions import ResourceNotFoundError
from backend.utils.validators import resolve_safe_path, validate_identifier

logger = logging.getLogger(__name__)


class GradCAMService:
    """Generates and resolves Grad-CAM attention heatmaps linked to analyses."""

    def __init__(
        self,
        settings: Settings | None = None,
        model_service: ModelService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_service = model_service
        self._gradcam_fn: Optional[Callable[..., Any]] = self._try_import_gradcam()

    @staticmethod
    def _try_import_gradcam() -> Optional[Callable[..., Any]]:
        try:
            module = importlib.import_module("ml_model.gradcam")
        except Exception:
            return None
        for attr in ("generate_gradcam", "create_gradcam_heatmap", "compute_gradcam"):
            fn = getattr(module, attr, None)
            if callable(fn):
                return fn
        return None

    def get_status(self) -> Dict[str, Any]:
        if self._gradcam_fn is not None and (
            self.model_service is not None and self.model_service.model_loaded
        ):
            return {"available": True, "detail": "Member 2 Grad-CAM module ready."}
        if self.settings.mock_mode:
            return {
                "available": False,
                "detail": "Real Grad-CAM unavailable; development MOCK_MODE enabled.",
            }
        return {
            "available": False,
            "detail": "ml_model/gradcam.py or loaded model weights not yet available.",
        }

    def _heatmap_output_path(self, analysis_id: str) -> Path:
        safe_id = validate_identifier(analysis_id, "analysis_id")
        self.settings.heatmaps_dir.mkdir(parents=True, exist_ok=True)
        return resolve_safe_path(self.settings.heatmaps_dir, f"{safe_id}.png")

    def _to_relative_path(self, absolute_path: Path) -> str:
        try:
            return absolute_path.resolve().relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return str(absolute_path.resolve())

    def _save_mock_heatmap(
        self, analysis_id: str, image_path: Optional[Path]
    ) -> Path:
        """Create a clearly marked synthetic attention overlay for MOCK_MODE UI testing."""
        import cv2

        out_path = self._heatmap_output_path(analysis_id)
        size = 224
        if image_path and image_path.is_file():
            with Image.open(image_path) as img:
                base = np.asarray(img.convert("RGB").resize((size, size)), dtype=np.uint8)
        else:
            base = np.full((size, size, 3), 24, dtype=np.uint8)

        yy, xx = np.mgrid[0:size, 0:size]
        center_y, center_x = size // 2, size // 2
        gaussian = np.exp(-((xx - center_x) ** 2 + (yy - center_y) ** 2) / (2.0 * (38.0 ** 2)))
        heatmap_u8 = np.uint8(255 * gaussian)
        colored = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        blended = cv2.addWeighted(base, 0.55, colored_rgb, 0.45, 0)
        cv2.putText(
            blended,
            "MOCK ATTENTION",
            (18, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        Image.fromarray(blended).save(out_path, format="PNG")
        return out_path

    def generate_heatmap(
        self,
        *,
        analysis_id: str,
        image_path: Optional[Path],
        predicted_class: str,
        is_mock: bool = False,
    ) -> Optional[str]:
        """Generate a Grad-CAM PNG heatmap and return its relative path (or None).

        Fails gracefully without aborting the parent analysis pipeline.
        """
        out_path = self._heatmap_output_path(analysis_id)

        if is_mock or self.settings.mock_mode:
            try:
                saved = self._save_mock_heatmap(analysis_id, image_path)
                return self._to_relative_path(saved)
            except Exception as exc:
                logger.warning("Failed to generate mock heatmap for %s: %s", analysis_id, exc)
                return None

        if self._gradcam_fn is None:
            logger.info("Grad-CAM module not implemented yet; skipping heatmap generation.")
            return None

        if (
            self.model_service is None
            or not self.model_service.model_loaded
            or self.model_service.model is None
        ):
            logger.info("Model not loaded; skipping Grad-CAM generation.")
            return None

        if image_path is None or not image_path.is_file():
            logger.warning("Source image missing for Grad-CAM (%s).", analysis_id)
            return None

        try:
            # Resolve target class index from shared class mapping
            target_idx = None
            for idx_str, label in self.model_service.class_mapping.items():
                if label.lower() == predicted_class.lower():
                    target_idx = int(idx_str)
                    break

            ordered_classes = [
                self.model_service.class_mapping[str(i)]
                for i in sorted(int(k) for k in self.model_service.class_mapping.keys())
            ]
            result = self._gradcam_fn(
                model=self.model_service.model,
                image_path=str(image_path),
                output_path=str(out_path),
                target_class=target_idx,
                device=self.model_service.device,
                api_classes=ordered_classes,
            )

            # Support functions that return a numpy array or PIL image instead of writing file
            if isinstance(result, Image.Image) and not out_path.is_file():
                result.save(out_path, format="PNG")
            elif isinstance(result, np.ndarray) and not out_path.is_file():
                arr = result
                if arr.dtype != np.uint8:
                    arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(out_path, format="PNG")

            if out_path.is_file():
                return self._to_relative_path(out_path)
            return None
        except Exception as exc:
            logger.warning(
                "Grad-CAM generation failed for analysis_id=%s: %s", analysis_id, exc
            )
            return None

    def get_heatmap_file_path(self, analysis_id: str, stored_path: Optional[str]) -> Path:
        """Resolve an existing heatmap file safely inside ``outputs/heatmaps/``."""
        safe_id = validate_identifier(analysis_id, "analysis_id")
        heatmaps_dir = self.settings.heatmaps_dir.resolve()

        candidates = []
        if stored_path:
            p = Path(stored_path)
            candidates.append(p if p.is_absolute() else PROJECT_ROOT / p)
        candidates.append(heatmaps_dir / f"{safe_id}.png")

        for candidate in candidates:
            try:
                resolved = resolve_safe_path(heatmaps_dir, candidate)
            except Exception:
                continue
            if resolved.is_file():
                return resolved

        raise ResourceNotFoundError(
            f"Grad-CAM heatmap for analysis '{safe_id}' is not available."
        )
