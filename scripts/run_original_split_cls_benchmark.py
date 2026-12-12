"""Train the seven original-split models on CLS text and pooled audio/vision."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mosi_mvp.data import load_prepared  # noqa: E402
from mosi_mvp.train import ExperimentConfig, run_experiment  # noqa: E402
from build_first_group_excel import build_workbook  # noqa: E402


DATA = ROOT / "data/processed/gated_new/cls_text_original"
REFERENCE = ROOT / "data/processed/gated_new/control"
OUTPUT = ROOT / "results/original_split_no_bert/cls_mean_7x7"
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
    prepared, reference = load_prepared(DATA), load_prepared(REFERENCE)
    for split, count in (("train", 1284), ("valid", 229), ("test", 686)):
        assert len(prepared[f"{split}_y"]) == count
        assert prepared[f"{split}_text"].shape == (count, 768)
        assert prepared[f"{split}_audio"].shape == (count, 5)
        assert prepared[f"{split}_vision"].shape == (count, 20)
        for key in ("id", "y", "audio", "vision"):
            np.testing.assert_array_equal(prepared[f"{split}_{key}"], reference[f"{split}_{key}"])
    print("Verified full original split and shared audio/vision features: 1284/229/686", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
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
    build_workbook(args.output)


if __name__ == "__main__":
    main()
