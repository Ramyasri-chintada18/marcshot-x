"""Reusable PyTorch Dataset and DataLoader factory for NeuroAssist AI.

Windows-compatible (defaults to `num_workers=0`) and returns image tensors,
four-class labels, binary flagging labels, and stable image identifiers.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from data_pipeline.config import (
    PROJECT_ROOT,
    TEST_CSV,
    TRAIN_CSV,
    VAL_CSV,
    load_preprocessing_config,
)
from data_pipeline.preprocessing import (
    get_eval_transforms,
    get_train_transforms,
    load_mri_image,
)


def seed_worker(worker_id: int) -> None:
    """Deterministic worker seeding helper if num_workers > 0."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class BrainMRIDataset(Dataset):
    """PyTorch Dataset backed by a NeuroAssist AI split CSV manifest.

    Each sample returned by ``__getitem__`` is a dictionary with keys:
      - ``image``: FloatTensor of shape ``(3, 224, 224)`` (normalized)
      - ``label``: LongTensor scalar in ``{0, 1, 2, 3}``
          (0=Glioma, 1=Meningioma, 2=No Tumor, 3=Pituitary)
      - ``binary_label``: LongTensor scalar in ``{0, 1}``
          (0=No Tumor, 1=Tumor / Potentially Abnormal)
      - ``image_id``: str unique identifier from the manifest
    """

    def __init__(
        self,
        manifest_csv: str | Path,
        transform: Callable | None = None,
        root_dir: str | Path = PROJECT_ROOT,
        use_processed: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_csv)
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Split manifest CSV not found: {self.manifest_path}")

        self.root_dir = Path(root_dir)
        self.transform = transform
        self.use_processed = use_processed
        self.df = pd.read_csv(self.manifest_path)

        required_cols = {"image_id", "class_label", "binary_label", "raw_path"}
        missing = required_cols - set(self.df.columns)
        if missing:
            raise ValueError(
                f"Manifest {self.manifest_path} is missing required columns: {sorted(missing)}"
            )

        self.has_processed_col = "processed_path" in self.df.columns

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image_path(self, row: pd.Series) -> Path:
        if self.use_processed and self.has_processed_col:
            proc_rel = row["processed_path"]
            if isinstance(proc_rel, str) and proc_rel.strip():
                candidate = self.root_dir / proc_rel
                if candidate.is_file():
                    return candidate
        return self.root_dir / str(row["raw_path"])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        image_path = self._resolve_image_path(row)
        image = load_mri_image(image_path)

        if self.transform is not None:
            image_tensor = self.transform(image)
        else:
            image_tensor = get_eval_transforms()(image)

        return {
            "image": image_tensor,
            "label": torch.tensor(int(row["class_label"]), dtype=torch.long),
            "binary_label": torch.tensor(int(row["binary_label"]), dtype=torch.long),
            "image_id": str(row["image_id"]),
        }


def create_dataloaders(
    train_csv: str | Path = TRAIN_CSV,
    val_csv: str | Path = VAL_CSV,
    test_csv: str | Path = TEST_CSV,
    batch_size: int | None = None,
    num_workers: int | None = None,
    pin_memory: bool | None = None,
    use_processed: bool = True,
    seed: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create reproducible, Windows-compatible train, validation, and test DataLoaders."""
    cfg = load_preprocessing_config()
    dl_cfg = cfg["dataloader"]

    if batch_size is None:
        batch_size = int(dl_cfg["default_batch_size"])
    if num_workers is None:
        num_workers = int(dl_cfg["default_num_workers"])
    if pin_memory is None:
        pin_memory = bool(dl_cfg["pin_memory"])
    if seed is None:
        seed = int(cfg["splitting"]["random_seed"])

    train_dataset = BrainMRIDataset(
        manifest_csv=train_csv,
        transform=get_train_transforms(),
        use_processed=use_processed,
    )
    val_dataset = BrainMRIDataset(
        manifest_csv=val_csv,
        transform=get_eval_transforms(),
        use_processed=use_processed,
    )
    test_dataset = BrainMRIDataset(
        manifest_csv=test_csv,
        transform=get_eval_transforms(),
        use_processed=use_processed,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        drop_last=False,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_dl, val_dl, test_dl = create_dataloaders()
    print(f"Train samples     : {len(train_dl.dataset)} ({len(train_dl)} batches)")
    print(f"Validation samples: {len(val_dl.dataset)} ({len(val_dl)} batches)")
    print(f"Test samples      : {len(test_dl.dataset)} ({len(test_dl)} batches)")
    batch = next(iter(train_dl))
    print(f"Batch image shape : {tuple(batch['image'].shape)} dtype={batch['image'].dtype}")
    print(f"Batch label shape : {tuple(batch['label'].shape)} values={batch['label'][:8].tolist()}")
    print(f"Batch binary shape: {tuple(batch['binary_label'].shape)} values={batch['binary_label'][:8].tolist()}")
    print(f"Sample image IDs  : {batch['image_id'][:4]}")
