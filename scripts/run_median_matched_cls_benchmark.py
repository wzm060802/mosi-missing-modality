"""Run the first group's seven models unchanged on the median-matched split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mosi_mvp.data import load_prepared  # noqa: E402
from mosi_mvp.train import ExperimentConfig, run_experiment  # noqa: E402


DATA = ROOT / "data/processed/gated_new/cls_text_group_median"
SOURCE = ROOT / "data/processed/gated_new/cls_text_original"
OUTPUT = ROOT / "results/group_stratified/cls_full_median_matched_7x7"
MODELS = ["text", "audio", "vision", "concat_drop", "concat", "gated", "gated_with_no_drop"]


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def verify_data() -> None:
    data, source = load_prepared(DATA), load_prepared(SOURCE)
    metadata = json.loads((DATA / "metadata.json").read_text(encoding="utf-8"))
    expected = {"train": 1285, "valid": 231, "test": 683}
    for split, count in expected.items():
        assert len(data[f"{split}_y"]) == count
        assert metadata["splits"][split]["n_samples"] == count
        assert data[f"{split}_text"].shape == (count, 768)
        assert data[f"{split}_audio"].shape == (count, 5)
        assert data[f"{split}_vision"].shape == (count, 20)
        assert float(np.median(data[f"{split}_y"])) == 0.0
        for modality in ("text", "audio", "vision"):
            assert np.isfinite(data[f"{split}_{modality}"]).all()
    source_ids = np.concatenate([source[f"{split}_id"] for split in ("train", "valid", "test")])
    new_ids = np.concatenate([data[f"{split}_id"] for split in ("train", "valid", "test")])
    assert len(new_ids) == len(set(new_ids.tolist())) == 2199
    np.testing.assert_array_equal(np.sort(source_ids), np.sort(new_ids))
    groups = [set(metadata["splits"][split]["videos"]) for split in ("train", "valid", "test")]
    assert all(not (groups[i] & groups[j]) for i in range(3) for j in range(i + 1, 3))
    print("Verified full video-disjoint split: 1285/231/683; all medians 0.0; 768/5/20 features", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "xpu", "cpu"), default="auto")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    verify_data()
    device = choose_device(args.device)
    print(f"Training on {device}", flush=True)
    config = ExperimentConfig(
        models=MODELS,
        seeds=[11, 22, 33],
        hidden_dim=64,
        dropout=0.5,
        learning_rate=0.001,
        weight_decay=0.001,
        batch_size=64,
        max_epochs=120,
        patience=18,
        min_delta=0.0001,
        validation_mask_seed=2025,
        test_mask_seed=2026,
        missing_rates=[0.1, 0.3, 0.5],
        modality_dropout_max=0.7,
        complete_training_fraction=0.5,
        device=device,
        threads=2,
        complete_only_eval=False,
        selection_condition="complete",
        cosine_epochs=None,
    )
    run_experiment(DATA, args.output, config)


if __name__ == "__main__":
    main()
