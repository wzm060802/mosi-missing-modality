"""Match MMSA's BERT token inputs to the original full split by sample ID."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mosi_mvp.data import MMSA_ALIGNED_SHA256, _canonical_id, load_prepared, sha256_file


RAW = Path("data/raw/aligned_50.pkl")
PREPARED = Path("data/processed/gated_new/cls_text_original")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    args = parser.parse_args()
    prepared_path = args.prepared
    output = prepared_path / "bert_tokens.npz"
    digest = sha256_file(RAW)
    if digest != MMSA_ALIGNED_SHA256:
        raise ValueError("Raw file does not match MMSA's published checksum")
    prepared = load_prepared(prepared_path)
    with RAW.open("rb") as stream:
        source = pickle.load(stream)
    lookup = {}
    for split in ("train", "valid", "test"):
        for index, sample_id in enumerate(source[split]["id"]):
            key = _canonical_id(sample_id)
            if key in lookup:
                raise ValueError(f"Duplicate MMSA sample ID: {key}")
            lookup[key] = (split, index)
    arrays = {}
    for split in ("train", "valid", "test"):
        ids = prepared[f"{split}_id"].tolist()
        tokens = []
        labels = []
        for sample_id in ids:
            old_split, old_index = lookup[sample_id]
            tokens.append(source[old_split]["text_bert"][old_index])
            labels.append(source[old_split]["regression_labels"][old_index])
        stacked = np.asarray(tokens, dtype=np.int64)
        if stacked.shape != (len(ids), 3, 50):
            raise ValueError(f"Unexpected token shape in {split}: {stacked.shape}")
        np.testing.assert_allclose(np.asarray(labels, dtype=np.float32).reshape(-1), prepared[f"{split}_y"], rtol=0, atol=0)
        if not np.isin(stacked[:, 1, :], (0, 1)).all():
            raise ValueError("Attention mask must contain only zero and one")
        if np.any((stacked[:, 1, 1:] > stacked[:, 1, :-1])):
            raise ValueError("Attention masks must be contiguous prefixes")
        arrays[f"{split}_input_ids"] = stacked[:, 0, :]
        arrays[f"{split}_attention_mask"] = stacked[:, 1, :]
        arrays[f"{split}_token_type_ids"] = stacked[:, 2, :]
        arrays[f"{split}_id"] = prepared[f"{split}_id"]
    np.savez_compressed(output, **arrays)
    output.with_suffix(".json").write_text(json.dumps({
        "source_sha256": digest,
        "source_key": "text_bert: [input_ids, attention_mask, token_type_ids]",
        "split": str(prepared_path),
        "labels_and_ids_checked": True,
        "shapes": {split: list(arrays[f"{split}_input_ids"].shape) for split in ("train", "valid", "test")},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved token inputs to {output}")


if __name__ == "__main__":
    main()
