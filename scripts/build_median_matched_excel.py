"""Add the median-matched 7x7 ensemble table and all sample assignments."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mosi_mvp.evaluation import make_conditions, metrics  # noqa: E402


DATA = ROOT / "data/processed/gated_new/cls_text_group_median"
RUN = ROOT / "results/group_stratified/cls_full_median_matched_7x7"
FIRST = ROOT / "results/original_split_no_bert/cls_mean_7x7"
BOOK = ROOT / "results/实验结果总表.xlsx"
MODELS = ("text", "audio", "vision", "concat_drop", "concat", "gated", "gated_with_no_drop")
CONDITIONS = ("complete", "missing_text", "missing_audio", "missing_vision",
              "random_0.1", "random_0.3", "random_0.5")
NO_INPUT = {("text", "missing_text"), ("audio", "missing_audio"), ("vision", "missing_vision")}


def clear_sheet(sheet) -> None:
    for merged in list(sheet.merged_cells.ranges):
        sheet.unmerge_cells(str(merged))
    sheet.delete_rows(1, sheet.max_row)


def update_resplit_sheet(run: Path = RUN, output: Path = BOOK) -> dict:
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    original = json.loads((FIRST / "config.json").read_text(encoding="utf-8"))
    shared = ("models", "seeds", "hidden_dim", "dropout", "learning_rate", "weight_decay",
              "batch_size", "max_epochs", "patience", "min_delta", "validation_mask_seed",
              "test_mask_seed", "missing_rates", "modality_dropout_max", "complete_training_fraction",
              "complete_only_eval", "selection_condition", "cosine_epochs", "min_learning_rate", "input_dims")
    for key in shared:
        assert config[key] == original[key], f"Third-group training setting changed: {key}"
    assert config["models"] == list(MODELS)
    assert config["seeds"] == [11, 22, 33]
    assert config["input_dims"] == {"text": 768, "audio": 5, "vision": 20}
    training = json.loads((run / "training.json").read_text(encoding="utf-8"))
    assert len(training) == len(MODELS) * 3
    metadata = json.loads((DATA / "metadata.json").read_text(encoding="utf-8"))
    sizes = {split: metadata["splits"][split]["n_samples"] for split in ("train", "valid", "test")}
    assert sizes == {"train": 1285, "valid": 231, "test": 683}
    assert sum(sizes.values()) == 2199
    assert all(metadata["splits"][split]["median"] == 0.0 for split in sizes)
    videos = [set(metadata["splits"][split]["videos"]) for split in sizes]
    assert all(not (videos[i] & videos[j]) for i in range(3) for j in range(i + 1, 3))
    with np.load(DATA / "pooled_features.npz", allow_pickle=False) as prepared:
        train_median = float(np.median(prepared["train_y"]))
        test_ids = prepared["test_id"]
        test_y = prepared["test_y"]
    with np.load(run / "test_masks.npz", allow_pickle=False) as masks:
        expected = make_conditions(sizes["test"], 2026, (0.1, 0.3, 0.5))
        assert set(masks.files) == {"id", *CONDITIONS}
        np.testing.assert_array_equal(masks["id"], test_ids)
        for condition in CONDITIONS:
            np.testing.assert_array_equal(masks[condition], expected[condition])

    results = {}
    arrays = {}
    with np.load(run / "test_predictions.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["id"], test_ids)
        np.testing.assert_array_equal(archive["y"], test_y)
        arrays.update(id=test_ids, y=test_y)
        baseline_pred = np.full(sizes["test"], train_median, dtype=np.float32)
        baseline = metrics(test_y, baseline_pred)
        assert baseline["pearson"] is None
        arrays["train_median"] = baseline_pred
        for model in MODELS:
            results[model] = {}
            for condition in CONDITIONS:
                names = [f"{model}__{seed}__{condition}" for seed in config["seeds"]]
                prediction = np.stack([archive[name] for name in names]).mean(axis=0)
                assert prediction.shape == (sizes["test"],)
                score = metrics(test_y, prediction)
                arrays[f"{model}__{condition}"] = prediction
                if (model, condition) in NO_INPUT:
                    assert score["pearson"] is None
                    assert abs(score["mae"] - baseline["mae"]) < 1e-5
                    results[model][condition] = {"mae": None, "pearson": None,
                                                 "reason": "only input modality absent; see train-median baseline"}
                else:
                    results[model][condition] = {"mae": score["mae"], "pearson": score["pearson"]}

    book = load_workbook(output)
    first = book["原划分·无BERT"]
    sheet = book["重新调整"]
    clear_sheet(sheet)
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "B2"
    sheet.column_dimensions["A"].width = 27
    for col in range(1, 9):
        sheet.cell(1, col, first.cell(1, col).value)
        if col > 1:
            sheet.column_dimensions[chr(ord("A") + col - 1)].width = 21
    for row, model in enumerate(MODELS, 2):
        sheet.cell(row, 1, first.cell(row, 1).value)
        for col, condition in enumerate(CONDITIONS, 2):
            score = results[model][condition]
            if (model, condition) in NO_INPUT:
                value = "—"
            else:
                pearson = "—" if score["pearson"] is None else f"{score['pearson']:.4f}"
                value = f"{score['mae']:.4f} / {pearson}"
            sheet.cell(row, col, value)
    sheet.cell(10, 1, "训练中位数基准")
    for col in range(2, 9):
        sheet.cell(10, col, f"{baseline['mae']:.4f} / —")
    summary = "；".join(f"{label}{sizes[split]}条、{metadata['splits'][split]['n_videos']}个视频、中位数{metadata['splits'][split]['median']:.1f}"
                       for split, label in (("train", "训练"), ("valid", "验证"), ("test", "测试")))
    sheet.cell(12, 1, f"新划分：{summary}。共 2199 条，视频不跨集合。")
    sheet.cell(13, 1, "逐条样本的原集合、新集合、视频 ID 和情感分数见“重划分明细”工作表。")
    sheet.cell(14, 1, "七模型的架构与优化配置和原划分·无BERT组完全相同；新训练集重新拟合三模态标准化。")
    sheet.cell(15, 1, "每格先平均三个种子的逐样本预测，再计算 MAE / Pearson；仅自身输入缺失的单模态格画“—”。")
    sheet.cell(16, 1, f"中位数基准：用新训练集标签中位数 {train_median:.1f} 恒定预测新测试集；Pearson 无定义。")
    sheet.cell(17, 1, "划分仅依据标签分布、视频分组和样本数确定，未使用任何模型测试成绩选择划分。")
    for row in range(12, 18):
        sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=8)
        sheet.cell(row, 1).alignment = Alignment(vertical="center", wrap_text=True)
        sheet.row_dimensions[row].height = 27
    for row in range(1, 11):
        sheet.row_dimensions[row].height = 29
    for row in sheet.iter_rows(min_row=1, max_row=10, max_col=8):
        for cell in row:
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            if cell.row in {1, 10} or cell.column == 1:
                cell.fill = PatternFill("solid", fgColor="E3F2DC" if cell.row == 10 else "DCEAF6")
                cell.font = Font(bold=True, color="1A365D")

    detail = book["重划分明细"] if "重划分明细" in book.sheetnames else book.create_sheet("重划分明细")
    clear_sheet(detail)
    detail.sheet_view.showGridLines = False
    detail.freeze_panes = "A2"
    detail.append(("样本 ID", "原集合", "新集合", "原视频 ID", "情感分数"))
    counts = {split: 0 for split in sizes}
    seen_ids = set()
    by_video = {}
    with (DATA / "assignments.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            sample_id = row["sample_id"]
            original_split, new_split = row["original_split"], row["new_split"]
            video = row["video_id"]
            assert sample_id not in seen_ids
            assert original_split in sizes and new_split in sizes
            assert video not in by_video or by_video[video] == new_split
            seen_ids.add(sample_id)
            by_video[video] = new_split
            counts[new_split] += 1
            detail.append((sample_id, original_split, new_split, video, float(row["sentiment"])))
    assert len(seen_ids) == 2199 and counts == sizes
    assert len(by_video) == sum(metadata["splits"][split]["n_videos"] for split in sizes)
    detail.auto_filter.ref = f"A1:E{detail.max_row}"
    for column, width in (("A", 36), ("B", 14), ("C", 14), ("D", 22), ("E", 16)):
        detail.column_dimensions[column].width = width
    for cell in detail[1]:
        cell.fill = PatternFill("solid", fgColor="DCEAF6")
        cell.font = Font(bold=True, color="1A365D")
        cell.alignment = Alignment(horizontal="center")
    for row in detail.iter_rows(min_row=2, min_col=5, max_col=5):
        row[0].number_format = "0.0000"

    book.save(output)
    np.savez_compressed(run / "ensemble_predictions.npz", **arrays)
    (run / "ensemble_metrics.json").write_text(json.dumps({
        "method": "MAE and Pearson on mean prediction across seeds 11, 22, 33",
        "n_test": sizes["test"], "split_sizes": sizes,
        "baseline": {"method": "constant new-training-label median", "prediction": train_median,
                     "mae": baseline["mae"], "pearson": baseline["pearson"]},
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated {output} with median-matched 7x7 results and 2199 assignment rows", flush=True)
    return results


if __name__ == "__main__":
    update_resplit_sheet()
