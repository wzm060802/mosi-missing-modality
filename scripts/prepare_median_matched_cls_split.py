"""Create a full-sample, video-disjoint MOSI split with zero label medians."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mosi_mvp.data import load_prepared  # noqa: E402


SOURCE = ROOT / "data/processed/gated_new/cls_text_original"
OUTPUT = ROOT / "data/processed/gated_new/cls_text_group_median"
SPLITS = ("train", "valid", "test")
MODALITIES = ("text", "audio", "vision")
TARGET_SIZES = np.array([1284, 229, 686], dtype=np.int64)
SEED = 20261212


def video_id(sample_id: object) -> str:
    return str(sample_id).split("$_$", 1)[0]


def search_assignment(group_index: np.ndarray, labels: np.ndarray, names: np.ndarray) -> tuple[np.ndarray, float]:
    group_counts = np.bincount(group_index, minlength=len(names))
    class_index = np.where(labels < 0, 0, np.where(labels == 0, 1, 2))
    group_classes = np.zeros((len(names), 3), dtype=np.int64)
    np.add.at(group_classes, (group_index, class_index), 1)
    global_ratio = np.bincount(class_index, minlength=3) / len(labels)

    def score(assignment: np.ndarray) -> tuple[float, bool]:
        sizes = np.bincount(assignment, weights=group_counts, minlength=3).astype(np.int64)
        if (sizes == 0).any():
            return float("inf"), False
        classes = np.zeros((3, 3), dtype=np.int64)
        np.add.at(classes, assignment, group_classes)
        size_error = np.square((sizes - TARGET_SIZES) / TARGET_SIZES).sum()
        balance_error = np.square(classes / sizes[:, None] - global_ratio).sum()
        median_deficit = 0.0
        for n, (negative, zero, _) in zip(sizes, classes, strict=True):
            lower = (n - 1) // 2
            upper = n // 2
            # Both central order statistics must be zero, including for even n.
            deficit = max(0, negative - lower) + max(0, upper - (negative + zero - 1))
            median_deficit += (deficit / n) ** 2
        feasible = median_deficit == 0.0
        return float(size_error + 8.0 * balance_error + 1000.0 * median_deficit), feasible

    rng = np.random.default_rng(SEED)
    best = None
    best_score = float("inf")
    ratios = TARGET_SIZES / TARGET_SIZES.sum()
    for _ in range(40):
        assignment = rng.choice(3, size=len(names), p=ratios)
        current, feasible = score(assignment)
        if feasible and current < best_score:
            best, best_score = assignment.copy(), current
        for step in range(2500):
            trial = assignment.copy()
            left = int(rng.integers(len(names)))
            if rng.random() < 0.5:
                right = int(rng.integers(len(names)))
                trial[left], trial[right] = trial[right], trial[left]
            else:
                trial[left] = int(rng.integers(3))
            candidate, candidate_feasible = score(trial)
            temperature = 0.025 * (1.0 - step / 2500) + 0.0001
            if candidate < current or rng.random() < np.exp((current - candidate) / temperature):
                assignment, current = trial, candidate
            if candidate_feasible and candidate < best_score:
                best, best_score = trial.copy(), candidate
    if best is None:
        raise RuntimeError("Could not find a video-disjoint split with all three label medians equal to zero")
    return best, best_score


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Preserving existing prepared split: {OUTPUT}")
    source = load_prepared(SOURCE)
    combined = {key: np.concatenate([source[f"{split}_{key}"] for split in SPLITS])
                for key in (*MODALITIES, "y", "id", "raw_text")}
    originals = np.concatenate([np.full(len(source[f"{split}_y"]), split) for split in SPLITS])
    assert len(combined["y"]) == len(combined["id"]) == 2199
    assert len(set(combined["id"].tolist())) == 2199
    groups = np.array([video_id(sample_id) for sample_id in combined["id"]])
    names, group_index = np.unique(groups, return_inverse=True)
    assignment, score = search_assignment(group_index, combined["y"], names)
    split_index = assignment[group_index]
    indices = {split: np.flatnonzero(split_index == i) for i, split in enumerate(SPLITS)}
    assert sum(len(rows) for rows in indices.values()) == 2199

    arrays = {}
    for split in SPLITS:
        rows = indices[split]
        for key in ("y", "id", "raw_text"):
            arrays[f"{split}_{key}"] = combined[key][rows]
        arrays[f"{split}_original_split"] = originals[rows]
    for modality in MODALITIES:
        old_mean = source[f"norm_{modality}_mean"].astype(np.float64)
        old_std = source[f"norm_{modality}_std"].astype(np.float64)
        raw = combined[modality].astype(np.float64) * old_std + old_mean
        train = raw[indices["train"]]
        mean = train.mean(axis=0).astype(np.float32)
        std = train.std(axis=0).astype(np.float32)
        std[std < 1e-6] = 1.0
        arrays[f"norm_{modality}_mean"] = mean
        arrays[f"norm_{modality}_std"] = std
        for split in SPLITS:
            arrays[f"{split}_{modality}"] = ((raw[indices[split]] - mean) / std).astype(np.float32)
    assert {key: arrays[f"train_{key}"].shape[1] for key in MODALITIES} == {
        "text": 768, "audio": 5, "vision": 20
    }

    metadata = {
        "source": str(SOURCE), "source_samples": 2199,
        "strategy": "deterministic label-only search; video-disjoint; zero train/valid/test medians; size and sign-ratio balance",
        "seed": SEED, "target_sizes": dict(zip(SPLITS, TARGET_SIZES.tolist(), strict=True)),
        "score": score, "selection_used_model_metrics": False,
        "normalization": "reverse old train-only scaling, then refit mean/std on the new training subset only",
        "input_dims": {"text": 768, "audio": 5, "vision": 20},
        "splits": {}, "video_overlap_check": "passed", "id_overlap_check": "passed",
    }
    for i, split in enumerate(SPLITS):
        rows = indices[split]
        y = combined["y"][rows]
        videos = names[assignment == i].tolist()
        assert float(np.median(y)) == 0.0
        metadata["splits"][split] = {
            "n_samples": len(rows), "n_videos": len(videos),
            "median": float(np.median(y)), "mean": float(np.mean(y)),
            "positive": int((y > 0).sum()), "negative": int((y < 0).sum()),
            "zero": int((y == 0).sum()), "videos": videos,
        }
    video_sets = [set(metadata["splits"][split]["videos"]) for split in SPLITS]
    assert all(not (video_sets[i] & video_sets[j]) for i in range(3) for j in range(i + 1, 3))

    OUTPUT.mkdir(parents=True)
    np.savez_compressed(OUTPUT / "pooled_features.npz", **arrays)
    (OUTPUT / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUTPUT / "assignments.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_id", "original_split", "new_split", "video_id", "sentiment"))
        for index, sample_id in enumerate(combined["id"]):
            writer.writerow((str(sample_id), str(originals[index]), SPLITS[split_index[index]],
                             groups[index], float(combined["y"][index])))
    print(json.dumps({split: {k: v for k, v in info.items() if k != "videos"}
                      for split, info in metadata["splits"].items()}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
