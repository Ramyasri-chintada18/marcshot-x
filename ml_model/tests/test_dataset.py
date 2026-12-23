"""Pytest suite for dataset readiness verification and class mapping consistency."""

from __future__ import annotations

import pandas as pd
import pytest

from ml_model.config import (
    CLASS_MAPPING_PATH,
    EXPECTED_BINARY_BY_IDX,
    EXPECTED_IDX_TO_API_KEY,
    PREPROCESSING_CONFIG_PATH,
    TEST_CSV,
    TRAIN_CSV,
    VAL_CSV,
    get_api_class_names,
    get_normal_api_key,
    get_tumor_api_keys,
    load_class_mapping,
    load_preprocessing_config,
)


def test_config_files_exist() -> None:
    assert CLASS_MAPPING_PATH.is_file()
    assert PREPROCESSING_CONFIG_PATH.is_file()


def test_class_mapping_agreement() -> None:
    mapping = load_class_mapping()
    assert mapping["idx_to_api_key"] == EXPECTED_IDX_TO_API_KEY
    assert get_api_class_names(mapping) == ["glioma", "meningioma", "notumor", "pituitary"]
    assert get_normal_api_key(mapping) == "notumor"
    assert set(get_tumor_api_keys(mapping)) == {"glioma", "meningioma", "pituitary"}
    for idx_str, canonical in mapping["idx_to_class"].items():
        assert mapping["binary_mapping"][canonical] == EXPECTED_BINARY_BY_IDX[int(idx_str)]


def test_preprocessing_config_fields() -> None:
    cfg = load_preprocessing_config()
    assert cfg["image_size"] == [224, 224]
    assert cfg["input_channels"] == 3
    assert len(cfg["normalization"]["mean"]) == 3
    assert len(cfg["normalization"]["std"]) == 3


def test_split_manifests_no_overlap_and_valid_labels() -> None:
    for path in (TRAIN_CSV, VAL_CSV, TEST_CSV):
        assert path.is_file(), f"Missing split CSV: {path}"
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)

    total = len(train_df) + len(val_df) + len(test_df)
    assert total > 0
    assert abs(len(train_df) / total - 0.70) <= 0.03
    assert abs(len(val_df) / total - 0.15) <= 0.03
    assert abs(len(test_df) / total - 0.15) <= 0.03

    # Cross-split leakage checks
    assert set(train_df["sha256"]).isdisjoint(val_df["sha256"])
    assert set(train_df["sha256"]).isdisjoint(test_df["sha256"])
    assert set(val_df["sha256"]).isdisjoint(test_df["sha256"])
    assert set(train_df["near_dup_group_id"]).isdisjoint(val_df["near_dup_group_id"])
    assert set(train_df["near_dup_group_id"]).isdisjoint(test_df["near_dup_group_id"])
    assert set(val_df["near_dup_group_id"]).isdisjoint(test_df["near_dup_group_id"])

    for df in (train_df, val_df, test_df):
        assert set(df["class_label"].unique()).issubset({0, 1, 2, 3})
        assert set(df["binary_label"].unique()).issubset({0, 1})


def test_dataloader_tensor_contract() -> None:
    torch = pytest.importorskip("torch")
    from data_pipeline.data_loader import create_dataloaders

    train_loader, val_loader, _ = create_dataloaders(batch_size=4, num_workers=0)
    batch = next(iter(train_loader))
    assert batch["image"].shape == (4, 3, 224, 224)
    assert batch["image"].dtype == torch.float32
    assert torch.isfinite(batch["image"]).all()
    assert batch["label"].dtype == torch.int64
    assert batch["binary_label"].dtype == torch.int64
    assert len(val_loader.dataset) > 0
