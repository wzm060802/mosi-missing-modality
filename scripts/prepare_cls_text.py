"""Use the [CLS] row of MMSA's frozen 50x768 text features on the original split."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mosi_mvp.data import MMSA_ALIGNED_SHA256, SPLITS, load_prepared, sha256_file


RAW = Path("data/raw/aligned_50.pkl")
REFERENCE = Path("data/processed/gated_new/control")
OUTPUT = Path("data/processed/gated_new/cls_text_original")


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Output already exists: {OUTPUT}")
    digest = sha256_file(RAW)
    if digest != MMSA_ALIGNED_SHA256:
        raise ValueError("Raw file does not match MMSA's published checksum")
    with RAW.open("rb") as stream:
        raw = pickle.load(stream)
    reference = load_prepared(REFERENCE)
    arrays = {}
    for split in SPLITS:
        tokens = np.asarray(raw[split]["text_bert"])
        features = np.asarray(raw[split]["text"], dtype=np.float32)
        if features.shape != (len(reference[f"{split}_y"]), 50, 768) or tokens.shape != (len(features), 3, 50):
            raise ValueError(f"Unexpected MMSA text shape in {split}")
        if not np.all(tokens[:, 0, 0] == 101):
            raise ValueError(f"Position zero is not [CLS] in every {split} sample")
        cls = features[:, 0, :]
        if not np.isfinite(cls).all() or np.any(np.linalg.norm(cls, axis=1) == 0):
            raise ValueError(f"Invalid [CLS] feature in {split}")
        raw_y = np.asarray(raw[split]["regression_labels"], dtype=np.float32).reshape(-1)
        np.testing.assert_array_equal(raw_y, reference[f"{split}_y"])
        arrays[f"{split}_text"] = cls
        for key in ("y", "id", "raw_text", "audio", "vision"):
            arrays[f"{split}_{key}"] = reference[f"{split}_{key}"]
    mean = arrays["train_text"].mean(axis=0, dtype=np.float64).astype(np.float32)
    std = arrays["train_text"].std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    arrays["norm_text_mean"] = mean
    arrays["norm_text_std"] = std
    for split in SPLITS:
        arrays[f"{split}_text"] = ((arrays[f"{split}_text"] - mean) / std).astype(np.float32)
    for modality in ("audio", "vision"):
        arrays[f"norm_{modality}_mean"] = reference[f"norm_{modality}_mean"]
        arrays[f"norm_{modality}_std"] = reference[f"norm_{modality}_std"]
    OUTPUT.mkdir(parents=True)
    np.savez_compressed(OUTPUT / "pooled_features.npz", **arrays)
    metadata = {
        "source": str(RAW), "source_sha256": digest,
        "reference": str(REFERENCE),
        "text_representation": "MMSA frozen BERT text feature at token position 0; token ID 101 ([CLS]) checked for every sample",
        "text_normalization": "per-feature mean and population std fitted on the original training split only",
        "audio_vision": "copied from original full-split control; masked means of nonzero valid frames; used by multimodal models",
        "splits": {split: len(arrays[f"{split}_y"]) for split in SPLITS},
        "input_dims": {"text": 768, "audio": 5, "vision": 20},
    }
    (OUTPUT / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "splits": metadata["splits"], "input_dims": metadata["input_dims"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
