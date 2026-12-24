"""Deep learning model loading, preprocessing, and inference service.

Dynamically integrates Member 2's ``ml_model`` modules and Member 1's
``data_pipeline.preprocessing`` module when present. Never silently falls
back to mock mode when ``MOCK_MODE=false``.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
from PIL import Image

from backend.config import Settings, get_settings
from backend.utils.exceptions import ModelUnavailableError

logger = logging.getLogger(__name__)


@dataclass
class InferenceOutput:
    """Structured prediction output from model inference."""

    predicted_class: str
    prediction_score: float
    tumor_score: float
    flagged: bool
    class_scores: Dict[str, float]
    flagging_threshold: float
    model_version: str
    inference_time_ms: float
    is_mock: bool


class ModelService:
    """Manages lifecycle and inference for the brain MRI classification model."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.model: Any = None
        self.device: Any = None
        self.model_loaded: bool = False
        self.load_error: Optional[str] = None
        self._preprocess_fn: Optional[Callable[[Image.Image], Any]] = None
        self._flag_fn: Optional[Callable[..., Any]] = None
        self.class_mapping: Dict[str, str] = self.settings.get_class_mapping()
        self.preprocessing_config: Dict[str, Any] = (
            self.settings.get_preprocessing_config()
        )
        self.flagging_threshold: float = (
            self.settings.get_effective_flagging_threshold()
        )
        self.model_version: str = self.settings.get_effective_model_version()

    def _has_valid_weights_file(self) -> bool:
        path = self.settings.model_file
        return path.is_file() and path.stat().st_size > 0

    def _try_import_member1_preprocessing(self) -> Optional[Callable]:
        try:
            module = importlib.import_module("data_pipeline.preprocessing")
        except Exception:
            return None
        for attr in ("preprocess_image", "get_inference_transform", "apply_preprocessing"):
            fn = getattr(module, attr, None)
            if callable(fn):
                return fn
        return None

    def _try_import_member2_flagging(self) -> Optional[Callable]:
        try:
            module = importlib.import_module("ml_model.flagging")
        except Exception:
            return None
        for attr in ("flag_prediction", "apply_flagging", "should_flag"):
            fn = getattr(module, attr, None)
            if callable(fn):
                return fn
        return None

    def _build_torch_input(self, image_path: Path) -> Any:
        """Apply Member 1 preprocessing if available, else use shared config."""
        import torch

        with Image.open(image_path) as img:
            cfg = self.preprocessing_config
            channels = int(cfg.get("channels", 3))
            converted_img = img.convert("L" if channels == 1 else "RGB")

            if self._preprocess_fn is not None:
                try:
                    transformed = self._preprocess_fn(converted_img)
                    if isinstance(transformed, torch.Tensor):
                        return transformed.unsqueeze(0) if transformed.ndim == 3 else transformed
                except Exception as exc:
                    logger.warning(
                        "Member 1 preprocessing failed (%s); falling back to shared config transform.",
                        exc,
                    )

            size = cfg.get("image_size", [224, 224])
            if isinstance(size, int):
                target_h, target_w = size, size
            else:
                target_h, target_w = int(size[0]), int(size[1])

            resized = converted_img.resize((target_w, target_h))
            arr = np.asarray(resized, dtype=np.float32) / 255.0

            if channels == 1:
                if arr.ndim == 2:
                    arr = arr[:, :, np.newaxis]
                mean_raw = cfg.get("normalize_mean", [0.5])
                std_raw = cfg.get("normalize_std", [0.5])
                mean = np.asarray([mean_raw[0]] if isinstance(mean_raw, list) else [mean_raw], dtype=np.float32)
                std = np.asarray([std_raw[0]] if isinstance(std_raw, list) else [std_raw], dtype=np.float32)
            else:
                mean = np.asarray(cfg.get("normalize_mean", [0.485, 0.456, 0.406]), dtype=np.float32)
                std = np.asarray(cfg.get("normalize_std", [0.229, 0.224, 0.225]), dtype=np.float32)

            arr = (arr - mean) / np.where(std == 0, 1.0, std)
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()
            return tensor

    def _instantiate_model_from_member2(self, num_classes: int) -> Any:
        """Instantiate the actual model architecture provided by Member 2."""
        model_cfg = self.settings.get_model_config()
        arch = str(model_cfg.get("architecture", "resnet")).lower()

        candidates = (
            [("ml_model.models.cnn", ["BaselineCNN", "build_cnn", "create_model", "BrainMRICNN"])]
            if "cnn" in arch
            else [("ml_model.models.resnet", ["BrainMRIResNet18", "build_resnet", "create_model", "BrainMRIResNet"])]
        )
        # Also try the alternate module if the primary has no factory yet
        candidates.append(
            ("ml_model.models.cnn", ["BaselineCNN", "build_cnn", "create_model", "BrainMRICNN"])
            if "cnn" not in arch
            else ("ml_model.models.resnet", ["BrainMRIResNet18", "build_resnet", "create_model", "BrainMRIResNet"])
        )

        for module_name, attr_names in candidates:
            try:
                module = importlib.import_module(module_name)
            except Exception:
                continue
            for attr in attr_names:
                factory = getattr(module, attr, None)
                if callable(factory):
                    try:
                        return factory(num_classes=num_classes)
                    except TypeError:
                        try:
                            return factory(num_classes)
                        except TypeError:
                            return factory()
        return None

    def load_model(self) -> bool:
        """Load the trained PyTorch model once during application startup.

        Returns ``True`` if real weights loaded successfully, ``False`` otherwise.
        Never crashes the server if Member 2's module or weights are missing.
        """
        self.class_mapping = self.settings.get_class_mapping()
        self.preprocessing_config = self.settings.get_preprocessing_config()
        self.flagging_threshold = self.settings.get_effective_flagging_threshold()
        self.model_version = self.settings.get_effective_model_version()
        self._preprocess_fn = self._try_import_member1_preprocessing()
        self._flag_fn = self._try_import_member2_flagging()

        if not self._has_valid_weights_file():
            self.model_loaded = False
            self.load_error = (
                f"Trained model weights not found or empty at '{self.settings.model_file}'."
            )
            logger.info("Model load skipped: %s", self.load_error)
            return False

        try:
            import torch
        except ImportError as exc:
            self.model_loaded = False
            self.load_error = f"PyTorch is not installed: {exc}"
            logger.error(self.load_error)
            return False

        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            num_classes = len(self.class_mapping)

            checkpoint = torch.load(
                str(self.settings.model_file),
                map_location=self.device,
                weights_only=False,
            )

            # Support full serialized nn.Module or standard state_dict checkpoint
            if isinstance(checkpoint, torch.nn.Module):
                model = checkpoint
            else:
                model = self._instantiate_model_from_member2(num_classes=num_classes)
                if model is None:
                    self.model_loaded = False
                    self.load_error = (
                        "Member 2 model architecture factory not found in "
                        "'ml_model/models/resnet.py' or 'ml_model/models/cnn.py'."
                    )
                    logger.warning(self.load_error)
                    return False

                state_dict = checkpoint
                if isinstance(checkpoint, dict):
                    for key in ("model_state_dict", "state_dict", "model"):
                        if key in checkpoint and isinstance(checkpoint[key], dict):
                            state_dict = checkpoint[key]
                            break
                model.load_state_dict(state_dict)

            model.to(self.device)
            model.eval()
            self.model = model
            self.model_loaded = True
            self.load_error = None
            logger.info(
                "Loaded brain MRI model from %s on device=%s",
                self.settings.model_file,
                self.device,
            )
            return True
        except Exception as exc:
            self.model = None
            self.model_loaded = False
            self.load_error = f"Failed to load model weights: {exc}"
            logger.exception("Model loading error.")
            return False

    def get_status(self) -> Dict[str, Any]:
        """Return health status descriptor for the model service."""
        if self.model_loaded:
            return {
                "available": True,
                "detail": f"Loaded on {self.device} (version={self.model_version})",
            }
        if self.settings.mock_mode:
            return {
                "available": False,
                "detail": (
                    f"Real model unavailable ({self.load_error or 'weights not loaded'}). "
                    "Development MOCK_MODE is enabled."
                ),
            }
        return {
            "available": False,
            "detail": self.load_error or "Model weights unavailable.",
        }

    def _compute_flagging(self, tumor_score: float, class_scores: Dict[str, float]) -> bool:
        """Apply Member 2's flagging helper if available, else validation-selected threshold."""
        if self._flag_fn is not None:
            try:
                result = self._flag_fn(
                    tumor_score=tumor_score,
                    class_scores=class_scores,
                    threshold=self.flagging_threshold,
                )
                if isinstance(result, bool):
                    return result
                if isinstance(result, dict) and "flagged" in result:
                    return bool(result["flagged"])
            except Exception as exc:
                logger.warning("Member 2 flagging helper failed (%s); using threshold.", exc)
        return tumor_score >= self.flagging_threshold

    def _compute_tumor_score(self, class_scores: Dict[str, float]) -> float:
        """Compute combined probability across all tumor classes (non-'notumor')."""
        tumor_prob = sum(
            prob for cls, prob in class_scores.items() if cls.lower() != "notumor"
        )
        return round(min(max(tumor_prob, 0.0), 1.0), 4)

    def _mock_predict(self, image_id: str) -> InferenceOutput:
        """Deterministic clearly labeled development mock prediction.

        Never called when ``MOCK_MODE=false``.
        """
        start = time.perf_counter()
        digest = hashlib.sha256(image_id.encode("utf-8")).digest()
        labels = [self.class_mapping[str(i)] for i in sorted(map(int, self.class_mapping.keys()))]
        raw = [float(digest[i % len(digest)]) + 15.0 for i in range(len(labels))]
        # Emphasize a deterministic class based on hash so UI states are varied
        peak = digest[0] % len(labels)
        raw[peak] += 220.0
        exp_vals = [math.exp(v / 100.0) for v in raw]
        total = sum(exp_vals)
        probs = [v / total for v in exp_vals]

        class_scores = {
            label: round(prob, 4) for label, prob in zip(labels, probs)
        }
        predicted_class = max(class_scores, key=class_scores.get)
        prediction_score = class_scores[predicted_class]
        tumor_score = self._compute_tumor_score(class_scores)
        flagged = self._compute_flagging(tumor_score, class_scores)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return InferenceOutput(
            predicted_class=predicted_class,
            prediction_score=prediction_score,
            tumor_score=tumor_score,
            flagged=flagged,
            class_scores=class_scores,
            flagging_threshold=self.flagging_threshold,
            model_version="MOCK-DEV-ONLY",
            inference_time_ms=elapsed_ms,
            is_mock=True,
        )

    def predict_image(self, image_id: str, image_path: Optional[Path]) -> InferenceOutput:
        """Run inference on an MRI image.

        When ``MOCK_MODE=false``, missing weights or unloaded architecture
        strictly raises ``ModelUnavailableError`` (HTTP 503).
        """
        if self.settings.mock_mode:
            logger.warning(
                "Returning MOCK prediction for image_id=%s (MOCK_MODE=true).", image_id
            )
            return self._mock_predict(image_id)

        if not self.model_loaded or self.model is None:
            raise ModelUnavailableError(
                self.load_error
                or "Trained brain MRI model is not loaded. Cannot run inference with MOCK_MODE=false.",
                details={"model_path": str(self.settings.model_file)},
            )

        if image_path is None or not image_path.is_file():
            raise ModelUnavailableError(
                f"Image file is unavailable for inference (image_id={image_id})."
            )

        import torch

        start = time.perf_counter()
        input_tensor = self._build_torch_input(image_path).to(self.device)
        with torch.no_grad():
            logits = self.model(input_tensor)
            probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

        ordered_indices = sorted(int(k) for k in self.class_mapping.keys())
        if len(probabilities) != len(ordered_indices):
            logger.warning(
                "Model output dimension (%d) does not match class_mapping size (%d).",
                len(probabilities),
                len(ordered_indices),
            )
        class_scores: Dict[str, float] = {}
        for idx in ordered_indices:
            label = self.class_mapping[str(idx)]
            raw_prob = float(probabilities[idx]) if idx < len(probabilities) else 0.0
            prob = raw_prob if math.isfinite(raw_prob) else 0.0
            class_scores[label] = round(min(max(prob, 0.0), 1.0), 4)

        predicted_class = max(class_scores, key=class_scores.get)
        prediction_score = class_scores[predicted_class]
        tumor_score = self._compute_tumor_score(class_scores)
        flagged = self._compute_flagging(tumor_score, class_scores)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return InferenceOutput(
            predicted_class=predicted_class,
            prediction_score=prediction_score,
            tumor_score=tumor_score,
            flagged=flagged,
            class_scores=class_scores,
            flagging_threshold=self.flagging_threshold,
            model_version=self.model_version,
            inference_time_ms=elapsed_ms,
            is_mock=False,
        )
